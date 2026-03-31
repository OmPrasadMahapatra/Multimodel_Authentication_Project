"""Main launcher for multimodal biometric authentication prototype."""

from __future__ import annotations

import argparse
from typing import Optional

from authenticate import run_authentication
from biometric_settings import (
    CAMERA_INDEX,
    FACE_CAPTURE_SAMPLES,
    FACE_COSINE_THRESHOLD,
    GESTURE_SAMPLE_COUNT,
    GESTURE_SIMILARITY_THRESHOLD,
    ensure_project_dirs,
)
from collect_gesture_dataset import run_collection
from evaluate_lfw_face import run_lfw_evaluation
from enroll import run_enrollment
from evaluate_system import run_evaluation


def _interactive_menu() -> None:
    while True:
        print("\n=== Multimodal Biometric Authentication ===")
        print("1. Enroll user (Face + Gesture)")
        print("2. Authenticate user")
        print("3. Collect gesture dataset")
        print("4. Evaluate system (accuracy + confusion matrix)")
        print("5. Evaluate face on LFW benchmark")
        print("6. Launch web dashboard")
        print("7. Exit")
        choice = input("Select option: ").strip()

        if choice == "1":
            username = input("Username: ").strip()
            if username:
                run_enrollment(username=username, camera_index=CAMERA_INDEX)
            else:
                print("Username cannot be empty.")
        elif choice == "2":
            claimed = input("Claimed username (required): ").strip()
            if not claimed:
                print("Claimed username is required for secure authentication.")
                continue
            run_authentication(
                camera_index=CAMERA_INDEX,
                expected_user=claimed,
                face_threshold=FACE_COSINE_THRESHOLD,
                gesture_threshold=GESTURE_SIMILARITY_THRESHOLD,
            )
        elif choice == "3":
            username = input("Username: ").strip()
            gesture_label = input("Gesture label (default: gesture): ").strip() or "gesture"
            run_collection(
                username=username,
                gesture_label=gesture_label,
                samples=10,
                camera_index=CAMERA_INDEX,
            )
        elif choice == "4":
            run_evaluation(
                face_threshold=FACE_COSINE_THRESHOLD,
                gesture_threshold=GESTURE_SIMILARITY_THRESHOLD,
            )
        elif choice == "5":
            run_lfw_evaluation(face_threshold=FACE_COSINE_THRESHOLD)
        elif choice == "6":
            from web_app import run_web_app

            run_web_app(host="127.0.0.1", port=5050, debug=False)
        elif choice == "7":
            print("Exiting.")
            return
        else:
            print("Invalid option.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multimodal Biometric Authentication (Face + Air Gesture)."
    )
    subparsers = parser.add_subparsers(dest="command")

    enroll_parser = subparsers.add_parser("enroll", help="Enroll a new user")
    enroll_parser.add_argument("--username", required=True)
    enroll_parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    enroll_parser.add_argument("--face-samples", type=int, default=FACE_CAPTURE_SAMPLES)
    enroll_parser.add_argument("--gesture-samples", type=int, default=GESTURE_SAMPLE_COUNT)

    auth_parser = subparsers.add_parser("authenticate", help="Authenticate user")
    auth_parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    auth_parser.add_argument("--expected-user", type=str, required=True)
    auth_parser.add_argument("--face-threshold", type=float, default=FACE_COSINE_THRESHOLD)
    auth_parser.add_argument("--gesture-threshold", type=float, default=GESTURE_SIMILARITY_THRESHOLD)

    collect_parser = subparsers.add_parser("collect", help="Collect gesture dataset samples")
    collect_parser.add_argument("--username", required=True)
    collect_parser.add_argument("--gesture-label", default="gesture")
    collect_parser.add_argument("--samples", type=int, default=10)
    collect_parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    collect_parser.add_argument("--overwrite", action="store_true")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate system performance")
    eval_parser.add_argument("--face-threshold", type=float, default=FACE_COSINE_THRESHOLD)
    eval_parser.add_argument("--gesture-threshold", type=float, default=GESTURE_SIMILARITY_THRESHOLD)

    lfw_parser = subparsers.add_parser("evaluate-lfw", help="Evaluate face verification on LFW")
    lfw_parser.add_argument("--face-threshold", type=float, default=FACE_COSINE_THRESHOLD)
    lfw_parser.add_argument("--subset", type=str, default="test")
    lfw_parser.add_argument("--max-pairs", type=int, default=2000)
    lfw_parser.add_argument("--resize", type=float, default=1.0)

    web_parser = subparsers.add_parser("web", help="Launch web dashboard")
    web_parser.add_argument("--host", type=str, default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=5050)
    web_parser.add_argument("--debug", action="store_true")

    return parser


def _run_command(args: argparse.Namespace) -> None:
    command: Optional[str] = args.command
    if command == "enroll":
        run_enrollment(
            username=args.username,
            camera_index=args.camera_index,
            face_samples=args.face_samples,
            gesture_samples=args.gesture_samples,
        )
    elif command == "authenticate":
        run_authentication(
            camera_index=args.camera_index,
            expected_user=args.expected_user,
            face_threshold=args.face_threshold,
            gesture_threshold=args.gesture_threshold,
        )
    elif command == "collect":
        run_collection(
            username=args.username,
            gesture_label=args.gesture_label,
            samples=args.samples,
            camera_index=args.camera_index,
            overwrite=args.overwrite,
        )
    elif command == "evaluate":
        run_evaluation(
            face_threshold=args.face_threshold,
            gesture_threshold=args.gesture_threshold,
        )
    elif command == "evaluate-lfw":
        run_lfw_evaluation(
            subset=args.subset,
            face_threshold=args.face_threshold,
            max_pairs=args.max_pairs,
            resize=args.resize,
        )
    elif command == "web":
        from web_app import run_web_app

        run_web_app(host=args.host, port=args.port, debug=args.debug)
    else:
        _interactive_menu()


def main() -> None:
    ensure_project_dirs()
    parser = _build_parser()
    args = parser.parse_args()
    _run_command(args)


if __name__ == "__main__":
    main()
