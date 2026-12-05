"""Start the backend and open the dashboard.

    python serve.py                                          # generated stories, fresh model
    python serve.py --data book.txt --preset medium
    python serve.py --data path/to/folder --glob "*.py"      # train on a folder of files
    python serve.py --load checkpoints/model.pt              # explore a trained model
    python serve.py --load checkpoints/model.pt --data ...   # ...and keep training it
    python serve.py --demo --load models/stories.pt          # public demo: explore only

Training autosaves to checkpoints/latest.pt whenever it pauses or finishes.
Demo mode never trains, resets or writes files; it only serves the loaded model.
"""

import argparse
import os
import sys

from gpt.data import load_text
from gpt.server import App, serve
from gpt.trainer import PRESETS


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="a UTF-8 text file or a folder (default: generated stories)")
    ap.add_argument("--glob", default="*.txt", help="which files to read when --data is a folder")
    ap.add_argument("--max-chars", type=int, help="cap on how much text to load")
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--vocab", type=int, default=512, help="BPE vocabulary size")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--load", help="start from a saved checkpoint")
    ap.add_argument("--save-to", default="checkpoints/latest.pt")
    ap.add_argument("--demo", action="store_true", help="public demo: explore and generate only, no training")
    ap.add_argument("--repo-url", default=os.environ.get("TINYGPT_REPO_URL", ""),
                    help="link shown on the demo badge (e.g. your GitHub repo)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside Docker")
    # Hosting platforms (Render, Hugging Face Spaces, ...) tell the app which port to use via $PORT.
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()

    if args.demo and not args.load:
        ap.error("--demo needs a trained model, e.g. --load models/stories.pt")
    if args.load and (args.demo or not args.data):
        text, source = "", None  # generation and inspection only
    else:
        text, source = load_text(args.data, args.glob, args.max_chars)
    app = App(text, source, args.preset, args.vocab, args.steps, args.load, args.save_to,
              demo=args.demo, repo_url=args.repo_url)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
