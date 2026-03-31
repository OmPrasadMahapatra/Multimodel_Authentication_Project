"""Enrollment pipeline for multimodal biometric authentication."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from biometric_settings import (
    CAMERA_INDEX,
    FACE_CAPTURE_SAMPLES,
    FACE_CAPTURE_TIMEOUT_SEC,
    FACE_DETECTION_STRIDE,
    FACE_EMBEDDING_BACKEND,
    FACE_EMBED_CAPTURE_STRIDE,
    FACE_ENABLE_LOW_LIGHT_ENHANCEMENT,
    FACE_ENROLL_EMBEDDING_JITTERS,
    FACE_ENROLL_EMBEDDING_MODEL,
    FACE_FRAME_HEIGHT,
    FACE_FRAME_WIDTH,
    FACE_MIN_BOX_SIZE_PX,
    FACE_MIN_SHARPNESS_VAR,
    FACE_PROCESS_SCALE,
    GESTURE_FIXED_LENGTH,
    GESTURE_MAX_ATTEMPTS_PER_SAMPLE,
    GESTURE_MAX_DURATION_SEC,
    GESTURE_MIN_DURATION_SEC,
    GESTURE_MIN_PATTERN_DOTS,
    GESTURE_SAMPLE_COUNT,
)
from face_module.face_detection import FaceDetector
from face_module.face_embedding import FaceEmbedder
from face_module.image_enhancement import enhance_low_light
from gesture_module.gesture_normalizer import process_path
from gesture_module.pattern_lock import sequence_to_text
from gesture_module.path_recorder import GesturePathRecorder
from utils.preprocessing import (
    ensure_user_dirs,
    l2_normalize,
    sanitize_username,
    save_user_enrollment,
)
from utils.visualization import save_gesture_plot


def _face_patch_quality(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> tuple[float, int]:
    """Return (sharpness_var, min_size_px) for a detected face patch."""
    x1, y1, x2, y2 = bbox
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_size = int(min(patch.shape[0], patch.shape[1]))
    return sharpness, min_size


def _filter_face_embedding_outliers(embeddings: np.ndarray, keep_ratio: float = 0.8) -> np.ndarray:
    """Remove noisy face embeddings before creating the enrollment template."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 5:
        return embeddings.astype(np.float32)

    normalized = np.stack([l2_normalize(row) for row in embeddings]).astype(np.float32)
    centroid = l2_normalize(np.mean(normalized, axis=0))
    sims = normalized @ centroid
    keep_n = max(5, int(len(normalized) * keep_ratio))
    keep_idx = np.argsort(sims)[-keep_n:]
    filtered = normalized[np.sort(keep_idx)]
    return filtered.astype(np.float32)


def _capture_face_embeddings(
    camera_index: int,
    target_samples: int,
    timeout_sec: float,
) -> np.ndarray:
    detector = FaceDetector(min_detection_confidence=0.55, process_scale=FACE_PROCESS_SCALE)
    embedder = FaceEmbedder(
        backend=FACE_EMBEDDING_BACKEND,
        model=FACE_ENROLL_EMBEDDING_MODEL,
        num_jitters=FACE_ENROLL_EMBEDDING_JITTERS,
    )
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam for face enrollment.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FACE_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FACE_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    embeddings: List[np.ndarray] = []
    started_at = time.time()
    frame_count = 0
    largest = None
    window_name = "Enrollment - Face"

    try:
        while len(embeddings) < target_samples and (time.time() - started_at) <= timeout_sec:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            proc_frame = enhance_low_light(frame) if FACE_ENABLE_LOW_LIGHT_ENHANCEMENT else frame
            frame_count += 1

            if (frame_count % FACE_DETECTION_STRIDE == 0) or (largest is None):
                faces = detector.detect_faces(proc_frame)
                largest = detector.largest_face(faces)

            if largest is not None:
                x1, y1, x2, y2, score = largest
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                sharpness, min_size = _face_patch_quality(proc_frame, (x1, y1, x2, y2))
                cv2.putText(
                    frame,
                    f"Face conf: {score:.2f}",
                    (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                quality_ok = sharpness >= FACE_MIN_SHARPNESS_VAR and min_size >= FACE_MIN_BOX_SIZE_PX
                if quality_ok and frame_count % FACE_EMBED_CAPTURE_STRIDE == 0:
                    embedding = embedder.extract_embedding(proc_frame, bbox=(x1, y1, x2, y2))
                    if embedding is not None:
                        embeddings.append(embedding)

            elapsed = time.time() - started_at
            cv2.putText(
                frame,
                "Keep face centered and still (quality gate ON).",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Samples: {len(embeddings)}/{target_samples}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Time: {elapsed:.1f}s",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Resolution: {FACE_FRAME_WIDTH}x{FACE_FRAME_HEIGHT} | Quality gate ON",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 255),
                2,
            )
            cv2.putText(
                frame,
                "Q to cancel",
                (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 255),
                2,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyWindow(window_name)

    if len(embeddings) < max(5, target_samples // 2):
        raise RuntimeError(
            "Face enrollment failed: insufficient face samples captured. "
            "Try better lighting and keep your face centered."
        )
    stacked = np.stack(embeddings).astype(np.float32)
    return _filter_face_embedding_outliers(stacked)


def _capture_gesture_samples(
    username: str,
    dataset_user_dir: Path,
    camera_index: int,
    sample_count: int,
) -> Tuple[np.ndarray, List[float], np.ndarray]:
    recorder = GesturePathRecorder(camera_index=camera_index)
    normalized_samples: List[np.ndarray] = []
    sample_durations: List[float] = []
    sequence_samples: List[np.ndarray] = []

    for sample_id in range(1, sample_count + 1):
        accepted = False
        best_recording = None

        for attempt in range(1, GESTURE_MAX_ATTEMPTS_PER_SAMPLE + 1):
            print(
                f"[Gesture Enrollment] User={username} Sample {sample_id}/{sample_count} "
                f"(Attempt {attempt}/{GESTURE_MAX_ATTEMPTS_PER_SAMPLE}) "
                f"(Focus camera window. Press S to START, S again or E to STOP, Q to cancel)"
            )
            recording = recorder.record(
                prompt=f"{username}: draw gesture sample {sample_id}/{sample_count}",
            )
            if recording.reason == "cancelled":
                raise RuntimeError("Gesture enrollment cancelled by user.")

            if best_recording is None or len(recording.path) > len(best_recording.path):
                best_recording = recording

            if not recording.success:
                if recording.reason == "too_few_points":
                    print(
                        f"Sample rejected: only {len(recording.path)} points captured. "
                        "Draw a little larger/slower and keep hand visible."
                    )
                elif recording.reason in {"hand_not_detected", "low_hand_visibility"}:
                    print(
                        f"Sample warning: hand detection was unstable "
                        f"(ratio={recording.hand_detection_ratio:.2f}). "
                        "Improve lighting and keep your full hand inside the frame. Retrying..."
                    )
                else:
                    print(
                        f"Sample rejected: capture reason='{recording.reason}'. "
                        "Retrying..."
                    )
                continue

            if len(recording.dot_sequence) < GESTURE_MIN_PATTERN_DOTS:
                print(
                    f"Sample rejected: detected pattern has only {len(recording.dot_sequence)} dots. "
                    "Connect at least 3 dots in the 3x3 grid."
                )
                continue

            if not (GESTURE_MIN_DURATION_SEC <= recording.duration <= GESTURE_MAX_DURATION_SEC):
                print(
                    f"Sample rejected: duration {recording.duration:.2f}s is outside allowed "
                    f"range [{GESTURE_MIN_DURATION_SEC:.2f}, {GESTURE_MAX_DURATION_SEC:.2f}]s."
                )
                continue

            normalized = process_path(recording.path, fixed_length=GESTURE_FIXED_LENGTH)
            normalized_samples.append(normalized)
            sample_durations.append(recording.duration)
            sequence_samples.append(np.asarray(recording.dot_sequence, dtype=np.int32))

            sample_file = dataset_user_dir / f"gesture_sample_{sample_id}.npy"
            np.save(sample_file, normalized.astype(np.float32))
            np.save(
                dataset_user_dir / f"gesture_sample_{sample_id}_sequence.npy",
                np.asarray(recording.dot_sequence, dtype=np.int32),
            )
            save_gesture_plot(
                normalized,
                dataset_user_dir / f"gesture_sample_{sample_id}.png",
                title=f"{username} - Gesture Sample {sample_id}",
            )
            print(
                f"Sample accepted: {sample_id}/{sample_count} "
                f"(points={len(recording.path)}, duration={recording.duration:.2f}s, "
                f"pattern={sequence_to_text(recording.dot_sequence)})"
            )
            accepted = True
            break

        if not accepted:
            if best_recording is None or len(best_recording.path) < 2:
                raise RuntimeError(
                    f"Could not capture a usable gesture for sample {sample_id}. "
                    "Please retry enrollment with better lighting."
                )
            print(
                f"Auto-accepting best attempt for sample {sample_id} "
                f"(points={len(best_recording.path)}, duration={best_recording.duration:.2f}s)."
            )
            normalized = process_path(best_recording.path, fixed_length=GESTURE_FIXED_LENGTH)
            normalized_samples.append(normalized)
            sample_durations.append(best_recording.duration)
            sequence_samples.append(np.asarray(best_recording.dot_sequence, dtype=np.int32))

            sample_file = dataset_user_dir / f"gesture_sample_{sample_id}.npy"
            np.save(sample_file, normalized.astype(np.float32))
            np.save(
                dataset_user_dir / f"gesture_sample_{sample_id}_sequence.npy",
                np.asarray(best_recording.dot_sequence, dtype=np.int32),
            )
            save_gesture_plot(
                normalized,
                dataset_user_dir / f"gesture_sample_{sample_id}.png",
                title=f"{username} - Gesture Sample {sample_id}",
            )

    max_len = max(len(seq) for seq in sequence_samples) if sequence_samples else 0
    padded = np.full((len(sequence_samples), max_len), -1, dtype=np.int32)
    for i, seq in enumerate(sequence_samples):
        padded[i, : len(seq)] = seq

    return np.stack(normalized_samples).astype(np.float32), sample_durations, padded


def _select_sequence_template(padded_sequences: np.ndarray) -> np.ndarray:
    """Choose a robust template sequence from captured samples."""
    if padded_sequences.size == 0:
        return np.asarray([], dtype=np.int32)

    sequence_map: dict[tuple[int, ...], int] = {}
    for row in padded_sequences:
        sequence = tuple(int(v) for v in row if v >= 0)
        sequence_map[sequence] = sequence_map.get(sequence, 0) + 1

    if not sequence_map:
        return np.asarray([], dtype=np.int32)

    best_sequence = max(sequence_map.items(), key=lambda item: (item[1], len(item[0])))[0]
    return np.asarray(best_sequence, dtype=np.int32)


def _capture_voice_profile(username: str, force_overwrite: bool = True) -> tuple[bool, str]:
    """Capture and save user voice profile using the existing voice module."""
    try:
        from voice.voice_register import register_voice_user
    except Exception as exc:
        return False, f"voice_module_unavailable: {exc}"

    try:
        ok = bool(register_voice_user(username=username, force_overwrite=force_overwrite))
    except Exception as exc:
        return False, f"voice_enrollment_error: {exc}"

    if ok:
        return True, "ok"
    return False, "voice_enrollment_failed"


def run_enrollment(
    username: str,
    camera_index: int = CAMERA_INDEX,
    face_samples: int = FACE_CAPTURE_SAMPLES,
    gesture_samples: int = GESTURE_SAMPLE_COUNT,
    run_voice_enroll: bool = True,
    require_voice_enroll: bool = False,
) -> bool:
    """Run complete enrollment: face + gesture + optional voice profile."""
    safe_username = sanitize_username(username)
    user_db_dir, dataset_user_dir = ensure_user_dirs(safe_username)
    print(f"Starting enrollment for user: {safe_username}")

    print("[1/3] Capturing face embeddings...")
    face_embeddings = _capture_face_embeddings(
        camera_index=camera_index,
        target_samples=face_samples,
        timeout_sec=FACE_CAPTURE_TIMEOUT_SEC,
    )
    face_template = l2_normalize(np.mean(face_embeddings, axis=0))
    face_self_scores = np.dot(face_embeddings, face_template)
    adaptive_face_threshold = float(np.clip(np.percentile(face_self_scores, 5) - 0.06, 0.72, 0.90))

    print("[2/3] Capturing air-gesture password samples...")
    gesture_sample_array, gesture_durations, gesture_sequence_samples = _capture_gesture_samples(
        username=safe_username,
        dataset_user_dir=dataset_user_dir,
        camera_index=camera_index,
        sample_count=gesture_samples,
    )
    gesture_template = process_path(
        np.mean(gesture_sample_array, axis=0),
        fixed_length=GESTURE_FIXED_LENGTH,
    )
    gesture_sequence_template = _select_sequence_template(gesture_sequence_samples)

    voice_enrolled = False
    voice_reason = "skipped"
    if run_voice_enroll:
        print("[3/3] Capturing voice profile samples...")
        voice_enrolled, voice_reason = _capture_voice_profile(
            username=safe_username,
            force_overwrite=True,
        )
        if voice_enrolled:
            print("Voice enrollment completed.")
        else:
            message = (
                "Voice enrollment could not be completed. "
                f"Reason: {voice_reason}"
            )
            if require_voice_enroll:
                raise RuntimeError(message)
            print(f"Warning: {message}")

    save_user_enrollment(
        username=safe_username,
        face_embedding=face_template,
        face_samples=face_embeddings,
        gesture_template=gesture_template,
        gesture_samples=gesture_sample_array,
        gesture_sequence_template=gesture_sequence_template,
        gesture_sequence_samples=gesture_sequence_samples,
        metadata={
            "gesture_durations_sec": [round(v, 4) for v in gesture_durations],
            "gesture_duration_range_sec": [GESTURE_MIN_DURATION_SEC, GESTURE_MAX_DURATION_SEC],
            "gesture_pattern_template": sequence_to_text(gesture_sequence_template.tolist()),
            "face_adaptive_threshold": round(adaptive_face_threshold, 4),
            "face_capture_resolution": [FACE_FRAME_WIDTH, FACE_FRAME_HEIGHT],
            "voice_enrolled": bool(voice_enrolled),
            "voice_enrollment_reason": voice_reason,
        },
    )

    print(f"Enrollment complete for '{safe_username}'.")
    print(f"Saved: {user_db_dir / 'face_embedding.npy'}")
    print(f"Saved: {user_db_dir / 'gesture_pattern.npy'}")
    print(f"Voice profile enrolled: {voice_enrolled} ({voice_reason})")
    print(f"Saved gesture samples in: {dataset_user_dir}")
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enroll user for multimodal biometric auth.")
    parser.add_argument("--username", required=True, help="User identity label.")
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX, help="Webcam index.")
    parser.add_argument(
        "--face-samples",
        type=int,
        default=FACE_CAPTURE_SAMPLES,
        help="Number of face embeddings to collect.",
    )
    parser.add_argument(
        "--gesture-samples",
        type=int,
        default=GESTURE_SAMPLE_COUNT,
        help="Number of gesture password samples.",
    )
    parser.add_argument(
        "--skip-voice-enroll",
        action="store_true",
        help="Skip voice profile enrollment stage.",
    )
    parser.add_argument(
        "--require-voice-enroll",
        action="store_true",
        help="Fail enrollment if voice profile stage fails.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_enrollment(
        username=args.username,
        camera_index=args.camera_index,
        face_samples=args.face_samples,
        gesture_samples=args.gesture_samples,
        run_voice_enroll=not args.skip_voice_enroll,
        require_voice_enroll=args.require_voice_enroll,
    )


if __name__ == "__main__":
    main()
