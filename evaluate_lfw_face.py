"""Evaluate face verification on LFW pairs with FaceNet embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_pairs
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, auc, confusion_matrix, roc_curve

from biometric_settings import (
    EVALUATION_DIR,
    FACE_AUTH_EMBEDDING_JITTERS,
    FACE_AUTH_EMBEDDING_MODEL,
    FACE_COSINE_THRESHOLD,
    FACE_EMBEDDING_BACKEND,
    ensure_project_dirs,
)
from face_module.face_detection import FaceDetector
from face_module.face_embedding import FaceEmbedder
from utils.preprocessing import write_json


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        if float(np.max(image)) <= 1.5:
            image = image * 255.0
        clipped = np.clip(image, 0.0, 255.0)
        return clipped.astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def _extract_embedding(
    detector: FaceDetector,
    embedder: FaceEmbedder,
    image_rgb: np.ndarray,
) -> Optional[np.ndarray]:
    img_u8 = _to_uint8(image_rgb)
    bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    faces = detector.detect_faces(bgr)
    largest = detector.largest_face(faces)
    if largest is not None:
        x1, y1, x2, y2, _ = largest
        bbox = (x1, y1, x2, y2)
    else:
        # Fallback: use central crop when detector misses.
        pad = int(min(h, w) * 0.06)
        bbox = (pad, pad, max(pad + 1, w - 1 - pad), max(pad + 1, h - 1 - pad))

    embedding = embedder.extract_embedding(bgr, bbox=bbox)
    if embedding is not None:
        return embedding
    return embedder.extract_embedding(bgr, bbox=(0, 0, w - 1, h - 1))


def _eer_from_roc(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[float, float]:
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) * 0.5)
    eer_threshold = float(thresholds[idx])
    return eer, eer_threshold


def _balanced_subset_indices(targets: np.ndarray, max_pairs: int, seed: int = 42) -> np.ndarray:
    """Return roughly balanced indices for positive and negative classes."""
    total = int(len(targets))
    if max_pairs <= 0 or max_pairs >= total:
        return np.arange(total, dtype=np.int32)

    pos_idx = np.flatnonzero(targets == 1)
    neg_idx = np.flatnonzero(targets == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return np.arange(min(total, max_pairs), dtype=np.int32)

    rng = np.random.default_rng(seed)
    half = max_pairs // 2
    pos_take = min(len(pos_idx), max(1, half))
    neg_take = min(len(neg_idx), max(1, max_pairs - pos_take))

    picked_pos = rng.choice(pos_idx, size=pos_take, replace=False)
    picked_neg = rng.choice(neg_idx, size=neg_take, replace=False)
    picked = np.concatenate([picked_pos, picked_neg]).astype(np.int32)

    # Fill remainder if one side had fewer samples.
    remainder = max_pairs - len(picked)
    if remainder > 0:
        all_idx = np.arange(total, dtype=np.int32)
        remaining_pool = np.setdiff1d(all_idx, picked, assume_unique=False)
        if len(remaining_pool) > 0:
            extra_take = min(remainder, len(remaining_pool))
            extra = rng.choice(remaining_pool, size=extra_take, replace=False)
            picked = np.concatenate([picked, extra.astype(np.int32)])

    rng.shuffle(picked)
    return picked[:max_pairs]


def run_lfw_evaluation(
    subset: str = "test",
    face_threshold: float = FACE_COSINE_THRESHOLD,
    max_pairs: int = 2000,
    resize: float = 1.0,
    output_dir: Path = EVALUATION_DIR / "lfw",
    lfw_home: Optional[Path] = None,
    download_if_missing: bool = True,
) -> Dict[str, float]:
    """
    Evaluate face verification on LFW using current embedding backend/model.

    Notes:
    - Model remains pretrained on VGGFace2 via facenet-pytorch.
    - LFW is used only for verification benchmarking.
    """
    ensure_project_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)

    bunch = fetch_lfw_pairs(
        subset=subset,
        color=True,
        resize=resize,
        funneled=True,
        download_if_missing=download_if_missing,
        data_home=str(lfw_home) if lfw_home is not None else None,
    )
    pairs = bunch.pairs
    targets = bunch.target.astype(np.int32)

    selected_idx = _balanced_subset_indices(targets, max_pairs=max_pairs)
    pairs = pairs[selected_idx]
    targets = targets[selected_idx]

    detector = FaceDetector(min_detection_confidence=0.45, process_scale=1.0)
    embedder = FaceEmbedder(
        backend=FACE_EMBEDDING_BACKEND,
        model=FACE_AUTH_EMBEDDING_MODEL,
        num_jitters=FACE_AUTH_EMBEDDING_JITTERS,
    )

    scores = []
    labels = []
    skipped = 0
    total = int(len(pairs))

    print(f"Running LFW evaluation on {total} pairs...")
    for idx, pair in enumerate(pairs, start=1):
        emb_a = _extract_embedding(detector, embedder, pair[0])
        emb_b = _extract_embedding(detector, embedder, pair[1])
        if emb_a is None or emb_b is None:
            skipped += 1
            continue

        score = float(np.dot(emb_a, emb_b))
        scores.append(score)
        labels.append(int(targets[idx - 1]))

        if idx % 200 == 0 or idx == total:
            print(f"Processed {idx}/{total} pairs (valid={len(scores)}, skipped={skipped})")

    if not scores:
        raise RuntimeError("No valid LFW pairs were embedded. Check dependencies and image preprocessing.")

    y_true = np.asarray(labels, dtype=np.int32)
    y_score = np.asarray(scores, dtype=np.float32)
    if np.unique(y_true).shape[0] < 2:
        raise RuntimeError(
            "LFW evaluation produced a single class after filtering. "
            "Increase --max-pairs to include both genuine and impostor pairs."
        )

    fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))
    eer, eer_threshold = _eer_from_roc(fpr, tpr, roc_thresholds)

    default_pred = (y_score >= float(face_threshold)).astype(np.int32)
    default_acc = float(accuracy_score(y_true, default_pred))

    best_acc = -1.0
    best_threshold = float(face_threshold)
    if float(np.max(y_score) - np.min(y_score)) > 1e-8:
        for threshold in np.linspace(float(np.min(y_score)), float(np.max(y_score)), num=400):
            pred = (y_score >= float(threshold)).astype(np.int32)
            acc = float(accuracy_score(y_true, pred))
            if acc > best_acc:
                best_acc = acc
                best_threshold = float(threshold)
    else:
        best_acc = default_acc

    cm_default = confusion_matrix(y_true, default_pred, labels=[0, 1])
    tn, fp, fn, tp = cm_default.ravel()

    # Save ROC figure.
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.4f}", linewidth=2.0)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LFW Face Verification ROC")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    roc_path = output_dir / "lfw_roc_curve.png"
    plt.savefig(roc_path, dpi=220)
    plt.close()

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_default, display_labels=["Different", "Same"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"LFW Confusion Matrix @ threshold={face_threshold:.3f}")
    plt.tight_layout()
    cm_path = output_dir / "lfw_confusion_matrix.png"
    plt.savefig(cm_path, dpi=220)
    plt.close()

    metrics = {
        "dataset": "LFW",
        "subset": subset,
        "pairs_total": int(total),
        "pairs_valid": int(len(y_true)),
        "pairs_skipped": int(skipped),
        "face_backend": FACE_EMBEDDING_BACKEND,
        "face_model": FACE_AUTH_EMBEDDING_MODEL,
        "roc_auc": roc_auc,
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "default_threshold": float(face_threshold),
        "default_accuracy": default_acc,
        "best_accuracy": float(best_acc),
        "best_threshold": float(best_threshold),
        "confusion_matrix_default_threshold": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    write_json(output_dir / "lfw_metrics.json", metrics)

    print("LFW evaluation complete.")
    print(f"Valid pairs: {len(y_true)}  |  Skipped: {skipped}")
    print(f"Default threshold: {face_threshold:.4f}  -> Accuracy: {default_acc:.4f}")
    print(f"Best threshold: {best_threshold:.4f}  -> Accuracy: {best_acc:.4f}")
    print(f"EER: {eer:.4f} at threshold {eer_threshold:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {output_dir / 'lfw_metrics.json'}")
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate face verification on LFW pairs.")
    parser.add_argument(
        "--subset",
        type=str,
        default="test",
        choices=["train", "test", "10_folds"],
        help="LFW subset to evaluate.",
    )
    parser.add_argument(
        "--face-threshold",
        type=float,
        default=FACE_COSINE_THRESHOLD,
        help="Decision threshold for same/different prediction.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=2000,
        help="Max number of pairs to evaluate (<=0 means all).",
    )
    parser.add_argument(
        "--resize",
        type=float,
        default=1.0,
        help="LFW image resize factor for loading.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVALUATION_DIR / "lfw",
        help="Directory for metrics and plots.",
    )
    parser.add_argument(
        "--lfw-home",
        type=Path,
        default=None,
        help="Optional custom directory for LFW cache/download.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable downloading if LFW is not available locally.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_lfw_evaluation(
        subset=args.subset,
        face_threshold=args.face_threshold,
        max_pairs=args.max_pairs,
        resize=args.resize,
        output_dir=args.output_dir,
        lfw_home=args.lfw_home,
        download_if_missing=not args.no_download,
    )


if __name__ == "__main__":
    main()
