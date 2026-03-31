"""Authentication pipeline: face + gesture decision with optional voice display stage."""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from biometric_settings import (
    CAMERA_INDEX,
    FACE_AUTH_EMBEDDING_JITTERS,
    FACE_AUTH_EMBEDDING_MODEL,
    FACE_COSINE_THRESHOLD,
    FACE_DETECTION_STRIDE,
    FACE_EMBEDDING_BACKEND,
    FACE_ENABLE_LOW_LIGHT_ENHANCEMENT,
    FACE_FRAME_HEIGHT,
    FACE_FRAME_WIDTH,
    FACE_MIN_AVG_MATCH_SCORE,
    FACE_MIN_BOX_SIZE_PX,
    FACE_MIN_CONSECUTIVE_MATCHES,
    FACE_MIN_IMPOSTOR_MARGIN,
    FACE_MIN_SHARPNESS_VAR,
    FACE_PROCESS_SCALE,
    GESTURE_FIXED_LENGTH,
    GESTURE_MAX_DURATION_SEC,
    GESTURE_MIN_DURATION_SEC,
    GESTURE_MIN_PATTERN_DOTS,
    GESTURE_REQUIRE_EXACT_PATTERN,
    GESTURE_PATTERN_SIMILARITY_THRESHOLD,
    GESTURE_SIMILARITY_THRESHOLD,
)
from face_module.face_detection import FaceDetector
from face_module.face_embedding import FaceEmbedder
from face_module.image_enhancement import enhance_low_light
from face_module.face_matcher import FaceMatcher, FaceMatchResult
from gesture_module.gesture_matcher import GestureMatcher
from gesture_module.gesture_normalizer import process_path
from gesture_module.pattern_lock import sequence_similarity, sequence_to_text
from gesture_module.path_recorder import GesturePathRecorder
from utils.preprocessing import (
    load_gesture_samples,
    load_gesture_sequence_samples,
    load_gesture_sequence_template,
    load_gesture_template,
    sanitize_username,
)


def _face_patch_quality(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[float, int]:
    x1, y1, x2, y2 = bbox
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_size = int(min(patch.shape[0], patch.shape[1]))
    return sharpness, min_size


def _show_result_panel(
    face_user: str,
    face_score: float,
    gesture_score: float,
    voice_score: float,
    voice_status: str,
    granted: bool,
) -> None:
    panel = np.zeros((340, 880, 3), dtype=np.uint8)
    panel[:] = (35, 35, 35)

    cv2.putText(
        panel,
        f"Face recognized: {face_user}",
        (30, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Face similarity score: {face_score:.4f}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Gesture similarity score: {gesture_score:.4f}",
        (30, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Voice score (display only): {voice_score:.4f}",
        (30, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Voice status: {voice_status}",
        (30, 265),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (200, 220, 255),
        2,
    )
    cv2.putText(
        panel,
        "ACCESS GRANTED" if granted else "ACCESS DENIED",
        (30, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 220, 0) if granted else (0, 0, 255),
        3,
    )

    cv2.imshow("Authentication Result", panel)
    cv2.waitKey(2500)
    cv2.destroyWindow("Authentication Result")


def _show_voice_prompt_panel(message: str = "Speak now for voice authentication") -> None:
    panel = np.zeros((140, 620, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)
    cv2.putText(
        panel,
        "Voice Step",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        message,
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.imshow("Authentication - Voice", panel)
    cv2.waitKey(950)
    cv2.destroyWindow("Authentication - Voice")


def _voice_authentication_stage(username: str, sample_count: int = 2) -> Dict[str, Any]:
    """Run voice stage for display/logging only; never used for final access decision."""
    try:
        from voice.voice_authenticate import authenticate_voice_user_with_details
    except Exception as exc:
        return {
            "available": False,
            "matched": False,
            "final_score": 0.0,
            "threshold": 0.0,
            "reason": f"voice_module_unavailable: {exc}",
        }

    sample_count = 3 if int(sample_count) >= 3 else 2

    def _voice_status_callback(attempt: int, total: int) -> None:
        _show_voice_prompt_panel(f"Speak now ({attempt}/{total})")
        print(f"[VOICE_PROMPT] Please speak now for voice sample {attempt}/{total}.", flush=True)

    print(f"[VOICE_PROMPT] Voice stage started. Collecting {sample_count} sample(s).", flush=True)
    _show_voice_prompt_panel(f"Voice check starting ({sample_count} samples)")
    try:
        details = authenticate_voice_user_with_details(
            username,
            stop_on_threshold=True,
            max_attempts=sample_count,
            record_retries=1,
            status_callback=_voice_status_callback,
        )
    except Exception as exc:
        return {
            "available": False,
            "matched": False,
            "final_score": 0.0,
            "threshold": 0.0,
            "reason": f"voice_stage_error: {exc}",
        }

    details = dict(details)
    details["samples_requested"] = int(sample_count)
    details.setdefault("reason", "ok")
    print("[VOICE_PROMPT] Voice stage completed.", flush=True)
    return details


def _face_authentication_stage(
    face_matcher: FaceMatcher,
    camera_index: int,
    expected_user: Optional[str],
    timeout_sec: float,
) -> Dict[str, Any]:
    detector = FaceDetector(min_detection_confidence=0.6, process_scale=FACE_PROCESS_SCALE)
    embedder = FaceEmbedder(
        backend=FACE_EMBEDDING_BACKEND,
        model=FACE_AUTH_EMBEDDING_MODEL,
        num_jitters=FACE_AUTH_EMBEDDING_JITTERS,
    )

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam for face authentication.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FACE_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FACE_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    verified_user: Optional[str] = None
    verified_score = 0.0
    verified_margin = 0.0
    best_identification = FaceMatchResult(user=None, similarity=0.0, passed=False)
    started_at = time.time()
    frame_id = 0
    largest = None
    consecutive_passes = 0
    pass_scores: List[float] = []
    window_name = "Authentication - Face"

    try:
        while (time.time() - started_at) <= timeout_sec:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            proc_frame = enhance_low_light(frame) if FACE_ENABLE_LOW_LIGHT_ENHANCEMENT else frame
            if (frame_id % FACE_DETECTION_STRIDE == 0) or (largest is None):
                faces = detector.detect_faces(proc_frame)
                largest = detector.largest_face(faces)

            display_user = "Unknown"
            display_score = 0.0
            display_margin = 0.0

            if largest is not None:
                x1, y1, x2, y2, _ = largest
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                sharpness, min_size = _face_patch_quality(proc_frame, (x1, y1, x2, y2))
                quality_ok = sharpness >= FACE_MIN_SHARPNESS_VAR and min_size >= FACE_MIN_BOX_SIZE_PX

                if frame_id % 2 == 0:
                    embedding = embedder.extract_embedding(proc_frame, bbox=(x1, y1, x2, y2)) if quality_ok else None
                    if embedding is not None:
                        identification = face_matcher.identify(embedding)
                        if identification.similarity > best_identification.similarity:
                            best_identification = identification

                        if expected_user:
                            verification = face_matcher.verify_identity(expected_user, embedding)
                            display_user = expected_user
                            display_score = verification.similarity
                            display_margin = verification.margin
                            passed = verification.passed
                            candidate_user = expected_user if passed else None
                        else:
                            display_user = identification.user or "Unknown"
                            display_score = identification.similarity
                            display_margin = identification.margin
                            passed = identification.passed
                            candidate_user = identification.user

                        if passed and candidate_user:
                            consecutive_passes += 1
                            pass_scores.append(display_score)
                            if len(pass_scores) > FACE_MIN_CONSECUTIVE_MATCHES:
                                pass_scores.pop(0)
                        else:
                            consecutive_passes = 0
                            pass_scores = []

                        mean_score = float(np.mean(pass_scores)) if pass_scores else 0.0
                        if (
                            consecutive_passes >= FACE_MIN_CONSECUTIVE_MATCHES
                            and mean_score >= FACE_MIN_AVG_MATCH_SCORE
                            and candidate_user
                        ):
                            verified_user = candidate_user
                            verified_score = float(mean_score)
                            verified_margin = float(display_margin)
                            break
                else:
                    display_user = best_identification.user or "Unknown"
                    display_score = best_identification.similarity
                    display_margin = best_identification.margin

            elapsed = time.time() - started_at
            cv2.putText(
                frame,
                f"Recognized: {display_user}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Face similarity: {display_score:.3f}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Impostor margin: {display_margin:.3f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Stable frames: {consecutive_passes}/{FACE_MIN_CONSECUTIVE_MATCHES}",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Time left: {max(0.0, timeout_sec - elapsed):.1f}s | Q to cancel",
                (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Res: {FACE_FRAME_WIDTH}x{FACE_FRAME_HEIGHT} | Proc scale: {FACE_PROCESS_SCALE:.2f}",
                (10, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2,
            )
            cv2.imshow(window_name, frame)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            frame_id += 1
    finally:
        cap.release()
        cv2.destroyWindow(window_name)

    return {
        "passed": verified_user is not None,
        "user": verified_user,
        "similarity": float(verified_score),
        "margin": float(verified_margin),
        "best_user": best_identification.user,
        "best_similarity": float(best_identification.similarity),
        "best_margin": float(best_identification.margin),
    }


def _gesture_authentication_stage(
    username: str,
    camera_index: int,
    gesture_threshold: float,
) -> Dict[str, Any]:
    template = load_gesture_template(username)
    gallery_samples = load_gesture_samples(username)
    gallery: List[np.ndarray] = [process_path(template, fixed_length=GESTURE_FIXED_LENGTH)]
    gallery.extend(process_path(sample, fixed_length=GESTURE_FIXED_LENGTH) for sample in gallery_samples)
    sequence_template = load_gesture_sequence_template(username)
    sequence_samples = load_gesture_sequence_samples(username)

    recorder = GesturePathRecorder(camera_index=camera_index)
    matcher = GestureMatcher(metric="dtw", similarity_threshold=gesture_threshold)
    recording = recorder.record(prompt=f"{username}: draw your gesture password")

    if recording.reason == "cancelled":
        return {
            "passed": False,
            "similarity": 0.0,
            "pattern_similarity": 0.0,
            "distance": float("inf"),
            "duration": float(recording.duration),
            "reason": "cancelled",
        }
    if not recording.success:
        return {
            "passed": False,
            "similarity": 0.0,
            "pattern_similarity": 0.0,
            "distance": float("inf"),
            "duration": float(recording.duration),
            "reason": "invalid_capture",
        }

    time_ok = matcher.check_time_constraint(
        recording.duration,
        min_sec=GESTURE_MIN_DURATION_SEC,
        max_sec=GESTURE_MAX_DURATION_SEC,
    )
    if not time_ok:
        return {
            "passed": False,
            "similarity": 0.0,
            "pattern_similarity": 0.0,
            "distance": float("inf"),
            "duration": float(recording.duration),
            "reason": "time_constraint_failed",
        }

    if len(recording.dot_sequence) < GESTURE_MIN_PATTERN_DOTS:
        return {
            "passed": False,
            "similarity": 0.0,
            "pattern_similarity": 0.0,
            "distance": float("inf"),
            "duration": float(recording.duration),
            "reason": "pattern_too_short",
            "query_pattern": recording.dot_sequence,
        }

    query = process_path(recording.path, fixed_length=GESTURE_FIXED_LENGTH)
    result = matcher.compare_against_gallery(query, gallery)
    pattern_candidates: List[np.ndarray] = []
    if len(sequence_template) > 0:
        pattern_candidates.append(sequence_template)
    pattern_candidates.extend(sequence_samples)

    pattern_similarity = 1.0
    if pattern_candidates:
        pattern_similarity = max(
            sequence_similarity(recording.dot_sequence, candidate.tolist())
            for candidate in pattern_candidates
        )
    exact_pattern_pass = (
        any(recording.dot_sequence == candidate.tolist() for candidate in pattern_candidates)
        if pattern_candidates
        else False
    )
    if GESTURE_REQUIRE_EXACT_PATTERN and pattern_candidates:
        pattern_pass = exact_pattern_pass
    else:
        pattern_pass = pattern_similarity >= GESTURE_PATTERN_SIMILARITY_THRESHOLD

    return {
        "passed": bool(result.passed and time_ok and pattern_pass),
        "similarity": float(result.similarity),
        "pattern_similarity": float(pattern_similarity),
        "pattern_exact_match": bool(exact_pattern_pass),
        "distance": float(result.distance),
        "duration": float(recording.duration),
        "reason": (
            "ok"
            if (result.passed and pattern_pass)
            else "pattern_mismatch"
            if not pattern_pass
            else "similarity_below_threshold"
        ),
        "query_pattern": recording.dot_sequence,
        "query_pattern_text": sequence_to_text(recording.dot_sequence),
    }


def run_authentication(
    camera_index: int = CAMERA_INDEX,
    expected_user: Optional[str] = None,
    face_threshold: float = FACE_COSINE_THRESHOLD,
    gesture_threshold: float = GESTURE_SIMILARITY_THRESHOLD,
    face_timeout_sec: float = 20.0,
    run_voice_display: bool = True,
    voice_only: bool = False,
    voice_display_samples: int = 2,
) -> bool:
    """Run authentication.

    Final decision is always based on face + gesture only.
    Voice is optional display/demo stage and does not affect grant/deny.
    """
    if not expected_user:
        raise RuntimeError(
            "For secure authentication, provide a claimed identity with "
            "--expected-user <username>."
        )

    claimed_user = sanitize_username(expected_user) if expected_user else None
    face_matcher = FaceMatcher(threshold=face_threshold, min_margin=FACE_MIN_IMPOSTOR_MARGIN)
    if not face_matcher.embeddings:
        raise RuntimeError("No enrolled users found in user_database.")
    if claimed_user not in face_matcher.embeddings:
        raise RuntimeError(
            f"User '{claimed_user}' is not enrolled. Enroll first, then authenticate."
        )

    if voice_only:
        print(f"Starting voice demo stage for user: {claimed_user}")
        voice_result = _voice_authentication_stage(
            claimed_user,
            sample_count=voice_display_samples,
        )
        print(f"Voice available: {voice_result.get('available', False)}")
        print(f"Voice matched: {voice_result.get('matched', False)}")
        print(f"Voice final score: {voice_result.get('final_score', 0.0):.4f}")
        print(f"Voice samples requested: {voice_result.get('samples_requested', voice_display_samples)}")
        print(f"Voice threshold: {voice_result.get('threshold', 0.0):.4f}")
        print(f"Voice reason: {voice_result.get('reason', 'ok')}")
        print("Voice demo complete. This stage is display-only.")
        return bool(voice_result.get("matched", False))

    face_result = _face_authentication_stage(
        face_matcher=face_matcher,
        camera_index=camera_index,
        expected_user=claimed_user,
        timeout_sec=face_timeout_sec,
    )
    face_user = face_result["user"] or face_result["best_user"] or "Unknown"
    face_similarity = face_result["similarity"] if face_result["passed"] else face_result["best_similarity"]
    face_margin = face_result["margin"] if face_result["passed"] else face_result["best_margin"]

    print(f"Face recognized: {face_user}")
    print(f"Face similarity score: {face_similarity:.4f}")
    print(f"Face impostor margin: {face_margin:.4f}")
    voice_result: Dict[str, Any] = {
        "available": False,
        "matched": False,
        "final_score": 0.0,
        "threshold": 0.0,
        "reason": "skipped",
    }

    if not face_result["passed"] or (claimed_user and face_user != claimed_user):
        print("Gesture similarity score: 0.0000")
        print("ACCESS DENIED")
        _show_result_panel(
            face_user=face_user,
            face_score=float(face_similarity),
            gesture_score=0.0,
            voice_score=0.0,
            voice_status="skipped_face_failed",
            granted=False,
        )
        return False

    gesture_result = _gesture_authentication_stage(
        username=face_user,
        camera_index=camera_index,
        gesture_threshold=gesture_threshold,
    )
    print(f"Gesture similarity score: {gesture_result['similarity']:.4f}")
    print(f"Pattern similarity score: {gesture_result.get('pattern_similarity', 0.0):.4f}")
    print(f"Pattern exact match: {gesture_result.get('pattern_exact_match', False)}")
    if gesture_result.get("query_pattern_text"):
        print(f"Detected pattern: {gesture_result['query_pattern_text']}")
    print(f"Gesture duration: {gesture_result['duration']:.2f}s")
    if run_voice_display:
        voice_result = _voice_authentication_stage(
            face_user,
            sample_count=voice_display_samples,
        )
        print(f"Voice available: {voice_result.get('available', False)}")
        print(f"Voice matched: {voice_result.get('matched', False)}")
        print(f"Voice final score: {voice_result.get('final_score', 0.0):.4f}")
        print(f"Voice samples requested: {voice_result.get('samples_requested', voice_display_samples)}")
        print(f"Voice threshold: {voice_result.get('threshold', 0.0):.4f}")
        print(f"Voice reason: {voice_result.get('reason', 'ok')}")

    granted = bool(face_result["passed"] and gesture_result["passed"])
    if granted:
        print("ACCESS GRANTED")
    else:
        print(f"Denied reason: {gesture_result.get('reason', 'verification_failed')}")
        print("ACCESS DENIED")
    _show_result_panel(
        face_user=face_user,
        face_score=float(face_similarity),
        gesture_score=float(gesture_result["similarity"]),
        voice_score=float(voice_result.get("final_score", 0.0)),
        voice_status=str(voice_result.get("reason", "skipped")),
        granted=granted,
    )
    return granted


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Authenticate with face + air gesture (voice is display-only)."
    )
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX, help="Webcam index.")
    parser.add_argument(
        "--expected-user",
        type=str,
        required=True,
        help="Claimed identity to verify.",
    )
    parser.add_argument(
        "--face-threshold",
        type=float,
        default=FACE_COSINE_THRESHOLD,
        help="Cosine similarity threshold for face acceptance.",
    )
    parser.add_argument(
        "--gesture-threshold",
        type=float,
        default=GESTURE_SIMILARITY_THRESHOLD,
        help="Similarity threshold for gesture acceptance.",
    )
    parser.add_argument(
        "--face-timeout-sec",
        type=float,
        default=20.0,
        help="Timeout for face verification stage.",
    )
    parser.add_argument(
        "--skip-voice-display",
        action="store_true",
        help="Skip optional voice display/demo stage.",
    )
    parser.add_argument(
        "--voice-only",
        action="store_true",
        help="Run only the voice stage for demo/testing.",
    )
    parser.add_argument(
        "--voice-display-samples",
        type=int,
        choices=[2, 3],
        default=2,
        help="Number of voice samples to capture in voice display stage.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_authentication(
        camera_index=args.camera_index,
        expected_user=args.expected_user,
        face_threshold=args.face_threshold,
        gesture_threshold=args.gesture_threshold,
        face_timeout_sec=args.face_timeout_sec,
        run_voice_display=not args.skip_voice_display,
        voice_only=args.voice_only,
        voice_display_samples=args.voice_display_samples,
    )


if __name__ == "__main__":
    main()
