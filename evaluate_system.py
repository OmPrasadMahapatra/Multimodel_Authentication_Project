"""Offline evaluation script: accuracy, FAR/FRR, and confusion matrix."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from biometric_settings import (
    EVALUATION_DIR,
    FACE_COSINE_THRESHOLD,
    GESTURE_FIXED_LENGTH,
    GESTURE_SIMILARITY_THRESHOLD,
    ensure_project_dirs,
)
from gesture_module.gesture_matcher import GestureMatcher
from gesture_module.gesture_normalizer import process_path
from utils.preprocessing import (
    cosine_similarity,
    list_enrolled_users,
    load_face_embedding,
    load_face_samples,
    load_gesture_samples,
    load_gesture_template,
    l2_normalize,
    write_json,
)


@dataclass
class UserArtifacts:
    face_template: np.ndarray
    face_samples: List[np.ndarray]
    gesture_template: np.ndarray
    gesture_samples: List[np.ndarray]


def _prepare_user_artifacts(users: List[str]) -> Dict[str, UserArtifacts]:
    artifacts: Dict[str, UserArtifacts] = {}
    for user in users:
        face_template = l2_normalize(load_face_embedding(user))
        face_samples = [l2_normalize(v) for v in load_face_samples(user)]
        if not face_samples:
            face_samples = [face_template]

        gesture_template = process_path(load_gesture_template(user), fixed_length=GESTURE_FIXED_LENGTH)
        gesture_samples = [
            process_path(sample, fixed_length=GESTURE_FIXED_LENGTH)
            for sample in load_gesture_samples(user)
        ]
        if not gesture_samples:
            gesture_samples = [gesture_template]

        artifacts[user] = UserArtifacts(
            face_template=face_template,
            face_samples=face_samples,
            gesture_template=gesture_template,
            gesture_samples=gesture_samples,
        )
    return artifacts


def _decision(
    claimed_user: str,
    query_face: np.ndarray,
    query_gesture: np.ndarray,
    artifacts: Dict[str, UserArtifacts],
    face_threshold: float,
    gesture_matcher: GestureMatcher,
) -> Tuple[bool, float, float]:
    enrolled = artifacts[claimed_user]
    face_score = cosine_similarity(l2_normalize(query_face), enrolled.face_template)
    face_pass = face_score >= face_threshold

    gallery = [enrolled.gesture_template] + enrolled.gesture_samples
    gesture_result = gesture_matcher.compare_against_gallery(query_gesture, gallery)
    gesture_pass = gesture_result.passed

    return bool(face_pass and gesture_pass), float(face_score), float(gesture_result.similarity)


def run_evaluation(
    face_threshold: float = FACE_COSINE_THRESHOLD,
    gesture_threshold: float = GESTURE_SIMILARITY_THRESHOLD,
    output_dir: Path = EVALUATION_DIR,
) -> Dict[str, float]:
    """Run offline multimodal evaluation and save confusion matrix + metrics."""
    ensure_project_dirs()
    users = list_enrolled_users()
    if len(users) < 2:
        raise RuntimeError("At least 2 enrolled users are required for confusion-matrix evaluation.")

    artifacts = _prepare_user_artifacts(users)
    matcher = GestureMatcher(metric="dtw", similarity_threshold=gesture_threshold)

    y_true: List[int] = []
    y_pred: List[int] = []

    for claimed_user in users:
        genuine_face = artifacts[claimed_user].face_samples
        genuine_gesture = artifacts[claimed_user].gesture_samples
        positive_trials = min(len(genuine_face), len(genuine_gesture))
        if positive_trials == 0:
            continue

        # Genuine attempts (class 1)
        for i in range(positive_trials):
            decision, _, _ = _decision(
                claimed_user=claimed_user,
                query_face=genuine_face[i],
                query_gesture=genuine_gesture[i],
                artifacts=artifacts,
                face_threshold=face_threshold,
                gesture_matcher=matcher,
            )
            y_true.append(1)
            y_pred.append(int(decision))

        # Impostor attempts (class 0)
        for impostor_user in users:
            if impostor_user == claimed_user:
                continue

            impostor_face = artifacts[impostor_user].face_samples
            impostor_gesture = artifacts[impostor_user].gesture_samples
            negative_trials = min(positive_trials, len(impostor_face), len(impostor_gesture))
            for i in range(negative_trials):
                # Impostor face + genuine gesture
                decision_a, _, _ = _decision(
                    claimed_user=claimed_user,
                    query_face=impostor_face[i],
                    query_gesture=genuine_gesture[i % len(genuine_gesture)],
                    artifacts=artifacts,
                    face_threshold=face_threshold,
                    gesture_matcher=matcher,
                )
                y_true.append(0)
                y_pred.append(int(decision_a))

                # Genuine face + impostor gesture
                decision_b, _, _ = _decision(
                    claimed_user=claimed_user,
                    query_face=genuine_face[i % len(genuine_face)],
                    query_gesture=impostor_gesture[i],
                    artifacts=artifacts,
                    face_threshold=face_threshold,
                    gesture_matcher=matcher,
                )
                y_true.append(0)
                y_pred.append(int(decision_b))

                # Impostor face + impostor gesture
                decision_c, _, _ = _decision(
                    claimed_user=claimed_user,
                    query_face=impostor_face[i],
                    query_gesture=impostor_gesture[i],
                    artifacts=artifacts,
                    face_threshold=face_threshold,
                    gesture_matcher=matcher,
                )
                y_true.append(0)
                y_pred.append(int(decision_c))

    if not y_true:
        raise RuntimeError("No evaluation trials generated. Collect more enrollment/dataset samples.")

    y_true_arr = np.array(y_true, dtype=np.int32)
    y_pred_arr = np.array(y_pred, dtype=np.int32)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true_arr, y_pred_arr)
    precision = precision_score(y_true_arr, y_pred_arr, zero_division=0)
    recall = recall_score(y_true_arr, y_pred_arr, zero_division=0)
    f1 = f1_score(y_true_arr, y_pred_arr, zero_division=0)
    far = float(fp / (fp + tn + 1e-8))
    frr = float(fn / (fn + tp + 1e-8))

    output_dir.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Impostor", "Genuine"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Multimodal Authentication Confusion Matrix")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    metrics = {
        "users_evaluated": len(users),
        "total_trials": int(len(y_true_arr)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "false_accept_rate_far": far,
        "false_reject_rate_frr": frr,
        "face_threshold": float(face_threshold),
        "gesture_threshold": float(gesture_threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    write_json(output_dir / "metrics.json", metrics)

    print("Evaluation complete.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"FAR: {far:.4f}")
    print(f"FRR: {frr:.4f}")
    print(f"Confusion matrix plot: {cm_path}")
    print(f"Metrics JSON: {output_dir / 'metrics.json'}")
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate multimodal system performance.")
    parser.add_argument(
        "--face-threshold",
        type=float,
        default=FACE_COSINE_THRESHOLD,
        help="Face cosine similarity threshold.",
    )
    parser.add_argument(
        "--gesture-threshold",
        type=float,
        default=GESTURE_SIMILARITY_THRESHOLD,
        help="Gesture similarity threshold.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVALUATION_DIR,
        help="Directory for evaluation outputs.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_evaluation(
        face_threshold=args.face_threshold,
        gesture_threshold=args.gesture_threshold,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

