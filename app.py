"""Entry point (also the file Hugging Face Spaces runs).   python app.py [--share] [--port 7860]"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.application.interface import build_app  # noqa: E402
from src.application.service import MindCareService  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link (useful in Colab)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default=None, help="127.0.0.1 (default, local only) or 0.0.0.0 (Docker/servers)")
    ap.add_argument("--region", default=None, help="IN, US or OTHER (support-line region)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    svc = MindCareService(region=args.region)
    cfg = svc.app_cfg["app"]
    demo = build_app(svc)
    import os
    host = args.host or ("0.0.0.0" if os.environ.get("SPACE_ID") else cfg["server_name"])   # Hugging Face Spaces needs 0.0.0.0
    print(f"\n>>> Open in your browser:  http://localhost:{args.port or cfg['server_port']}\n")
    demo.queue().launch(server_name=host, server_port=args.port or cfg["server_port"], share=args.share or cfg["share"])


if __name__ == "__main__":
    main()
