"""Single-command web launcher for the multimodal authentication dashboard."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from web_app import run_web_app


def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url, new=2)
    except Exception:
        # Browser opening is best-effort only.
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch multimodal auth web app.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=5050, help="Port number.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open browser.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    local_url = f"http://127.0.0.1:{args.port}/"

    if not args.no_browser:
        threading.Timer(1.0, _open_browser, args=(local_url,)).start()
        print(f"Opening browser: {local_url}")

    print(f"Starting web app on http://{args.host}:{args.port}/")
    run_web_app(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
