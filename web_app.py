"""Web dashboard for multimodal biometric authentication workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from flask import Flask, jsonify, render_template, request

from utils.preprocessing import list_enrolled_users, sanitize_username

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class JobState:
    job_id: str
    action: str
    command: List[str]
    status: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    return_code: int | None = None
    output: str = ""
    error: str = ""


def _to_int(value: object, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _append_output(job: JobState, chunk: str, max_chars: int = 200000) -> None:
    job.output += chunk
    if len(job.output) > max_chars:
        job.output = job.output[-max_chars:]


def create_app() -> Flask:
    app = Flask(__name__)
    jobs: Dict[str, JobState] = {}
    jobs_lock = threading.Lock()

    def build_command(payload: dict) -> Tuple[str, List[str] | None, str]:
        action = str(payload.get("action", "")).strip().lower()
        python_exe = sys.executable

        if action == "enroll":
            raw_username = str(payload.get("username", "")).strip()
            if not raw_username:
                return action, None, "Username is required for enrollment."
            username = sanitize_username(raw_username)
            face_samples = _to_int(payload.get("face_samples"), default=20, minimum=5, maximum=80)
            gesture_samples = _to_int(payload.get("gesture_samples"), default=10, minimum=3, maximum=30)
            camera_index = _to_int(payload.get("camera_index"), default=0, minimum=0, maximum=8)
            command = [
                python_exe,
                "-u",
                "enroll.py",
                "--username",
                username,
                "--face-samples",
                str(face_samples),
                "--gesture-samples",
                str(gesture_samples),
                "--camera-index",
                str(camera_index),
                "--require-voice-enroll",
            ]
            return action, command, ""

        if action == "authenticate":
            raw_username = str(payload.get("username", "")).strip()
            if not raw_username:
                return action, None, "Username is required for authentication."
            username = sanitize_username(raw_username)
            camera_index = _to_int(payload.get("camera_index"), default=0, minimum=0, maximum=8)
            timeout = _to_int(payload.get("face_timeout_sec"), default=20, minimum=5, maximum=120)
            voice_samples = _to_int(payload.get("voice_display_samples"), default=2, minimum=2, maximum=3)
            command = [
                python_exe,
                "-u",
                "authenticate.py",
                "--expected-user",
                username,
                "--camera-index",
                str(camera_index),
                "--face-timeout-sec",
                str(timeout),
                "--voice-display-samples",
                str(voice_samples),
            ]
            return action, command, ""

        if action == "collect_gesture":
            raw_username = str(payload.get("username", "")).strip()
            if not raw_username:
                return action, None, "Username is required for gesture collection."
            username = sanitize_username(raw_username)
            gesture_label = str(payload.get("gesture_label", "gesture")).strip() or "gesture"
            samples = _to_int(payload.get("samples"), default=10, minimum=1, maximum=50)
            camera_index = _to_int(payload.get("camera_index"), default=0, minimum=0, maximum=8)
            command = [
                python_exe,
                "-u",
                "collect_gesture_dataset.py",
                "--username",
                username,
                "--gesture-label",
                gesture_label,
                "--samples",
                str(samples),
                "--camera-index",
                str(camera_index),
            ]
            return action, command, ""

        if action == "evaluate_lfw":
            subset = str(payload.get("subset", "test")).strip() or "test"
            if subset not in {"train", "test", "10_folds"}:
                subset = "test"
            max_pairs = _to_int(payload.get("max_pairs"), default=1000, minimum=20, maximum=12000)
            command = [
                python_exe,
                "-u",
                "evaluate_lfw_face.py",
                "--subset",
                subset,
                "--max-pairs",
                str(max_pairs),
            ]
            return action, command, ""

        if action == "voice_authenticate":
            raw_username = str(payload.get("username", "")).strip()
            if not raw_username:
                return action, None, "Username is required for voice authentication."
            username = sanitize_username(raw_username)
            command = [
                python_exe,
                "-u",
                "authenticate.py",
                "--expected-user",
                username,
                "--voice-only",
            ]
            return action, command, ""

        return action, None, "Unknown action requested."

    def run_job(job_id: str) -> None:
        with jobs_lock:
            job = jobs[job_id]
            job.status = "running"
            job.started_at = time.time()
            command = list(job.command)

        try:
            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            with jobs_lock:
                job = jobs[job_id]
                job.status = "error"
                job.error = f"Failed to start process: {exc}"
                job.finished_at = time.time()
            return

        if process.stdout is not None:
            for line in process.stdout:
                with jobs_lock:
                    _append_output(jobs[job_id], line)

        return_code = process.wait()
        with jobs_lock:
            job = jobs[job_id]
            job.return_code = int(return_code)
            job.finished_at = time.time()
            if return_code == 0:
                job.status = "success"
            else:
                job.status = "error"
                job.error = f"Process exited with code {return_code}"

    @app.get("/")
    def index():
        try:
            users = list_enrolled_users()
        except Exception:
            users = []
        return render_template("index.html", users=users)

    @app.get("/api/users")
    def api_users():
        try:
            users = list_enrolled_users()
        except Exception:
            users = []
        return jsonify({"users": users})

    @app.post("/api/run")
    def api_run():
        payload = request.get_json(silent=True) or {}
        action, command, message = build_command(payload)

        if command is None:
            return jsonify({"ok": False, "message": message}), 400

        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            action=action,
            command=command,
            status="queued",
            created_at=time.time(),
        )
        with jobs_lock:
            jobs[job_id] = job

        threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
        return jsonify(
            {
                "ok": True,
                "job_id": job_id,
                "action": action,
                "command": " ".join(command),
            }
        )

    @app.get("/api/job/<job_id>")
    def api_job(job_id: str):
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify({"ok": False, "message": "Job not found."}), 404
            payload = asdict(job)
            payload["command"] = " ".join(job.command)
        return jsonify({"ok": True, "job": payload})

    return app


def run_web_app(host: str = "127.0.0.1", port: int = 5050, debug: bool = False) -> None:
    app = create_app()
    app.run(host=host, port=port, debug=debug)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run web dashboard for multimodal auth.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=5050, help="Port number.")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_web_app(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
