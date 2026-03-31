"""Custom dataset collection utility for air gesture trajectories."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import numpy as np

from biometric_settings import (
    CAMERA_INDEX,
    GESTURE_FIXED_LENGTH,
    GESTURE_MAX_DURATION_SEC,
    GESTURE_MIN_DURATION_SEC,
    GESTURE_MIN_PATTERN_DOTS,
)
from gesture_module.gesture_normalizer import process_path
from gesture_module.pattern_lock import sequence_to_text
from gesture_module.path_recorder import GesturePathRecorder
from utils.preprocessing import ensure_user_dirs, sanitize_username, utc_now_iso
from utils.visualization import save_gesture_plot


def _safe_label(label: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"_", "-"}) else "_" for ch in label.strip()) or "gesture"


def _existing_indices(user_dir: Path, prefix: str) -> List[int]:
    indices: List[int] = []
    for file_path in user_dir.glob(f"{prefix}_sample_*.npy"):
        suffix = file_path.stem.replace(f"{prefix}_sample_", "")
        if suffix.isdigit():
            indices.append(int(suffix))
    return indices


def run_collection(
    username: str,
    gesture_label: str = "gesture",
    samples: int = 10,
    camera_index: int = CAMERA_INDEX,
    overwrite: bool = False,
) -> None:
    """Collect and save gesture samples for research/evaluation datasets."""
    safe_user = sanitize_username(username)
    safe_label = _safe_label(gesture_label)
    _, dataset_user_dir = ensure_user_dirs(safe_user)

    prefix = "gesture" if safe_label in {"custom", "password", "gesture"} else safe_label
    next_index = 1
    if not overwrite:
        existing = _existing_indices(dataset_user_dir, prefix)
        next_index = (max(existing) + 1) if existing else 1

    recorder = GesturePathRecorder(camera_index=camera_index)
    manifest_path = dataset_user_dir / "manifest.csv"
    manifest_exists = manifest_path.exists()

    with manifest_path.open("a", encoding="utf-8", newline="") as manifest_file:
        writer = csv.writer(manifest_file)
        if not manifest_exists:
            writer.writerow(["timestamp_utc", "username", "gesture_label", "filename", "duration_sec"])

        for offset in range(samples):
            sample_id = next_index + offset
            while True:
                print(
                    f"[Dataset Collection] {safe_user} | {prefix} sample {sample_id} "
                    "(Focus camera window. S=start, S again/E=end, Q=cancel)"
                )
                recording = recorder.record(
                    prompt=f"{safe_user}: draw {prefix} sample {sample_id}",
                )
                if recording.reason == "cancelled":
                    raise RuntimeError("Dataset collection cancelled by user.")
                if not recording.success:
                    if recording.reason == "too_few_points":
                        print(
                            f"Rejected: only {len(recording.path)} points captured. "
                            "Draw a little slower/larger."
                        )
                    elif recording.reason == "hand_not_detected":
                        print(
                            f"Rejected: hand detection unstable "
                            f"(ratio={recording.hand_detection_ratio:.2f})."
                        )
                    else:
                        print(f"Rejected: reason='{recording.reason}'.")
                    continue
                if len(recording.dot_sequence) < GESTURE_MIN_PATTERN_DOTS:
                    print(
                        f"Rejected: pattern too short ({len(recording.dot_sequence)} dots). "
                        "Connect at least 3 dots."
                    )
                    continue
                if not (GESTURE_MIN_DURATION_SEC <= recording.duration <= GESTURE_MAX_DURATION_SEC):
                    print(
                        f"Rejected: duration {recording.duration:.2f}s out of range "
                        f"[{GESTURE_MIN_DURATION_SEC:.2f}, {GESTURE_MAX_DURATION_SEC:.2f}]s."
                    )
                    continue

                normalized = process_path(recording.path, fixed_length=GESTURE_FIXED_LENGTH)
                filename = f"{prefix}_sample_{sample_id}.npy"
                np.save(dataset_user_dir / filename, normalized.astype(np.float32))
                np.save(
                    dataset_user_dir / f"{prefix}_sample_{sample_id}_sequence.npy",
                    np.asarray(recording.dot_sequence, dtype=np.int32),
                )
                save_gesture_plot(
                    normalized,
                    dataset_user_dir / f"{prefix}_sample_{sample_id}.png",
                    title=f"{safe_user} - {prefix} sample {sample_id}",
                )
                writer.writerow(
                    [
                        utc_now_iso(),
                        safe_user,
                        prefix,
                        filename,
                        f"{recording.duration:.4f}",
                    ]
                )
                print(
                    f"Saved {filename} | pattern={sequence_to_text(recording.dot_sequence)}"
                )
                break

    print(f"Dataset collection complete for {safe_user}.")
    print(f"Samples stored in: {dataset_user_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect custom air-gesture dataset samples.")
    parser.add_argument("--username", required=True, help="User identity label.")
    parser.add_argument("--gesture-label", default="gesture", help="Gesture class/label.")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to collect.")
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX, help="Webcam index.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite sequence from sample 1 instead of appending.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_collection(
        username=args.username,
        gesture_label=args.gesture_label,
        samples=args.samples,
        camera_index=args.camera_index,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
