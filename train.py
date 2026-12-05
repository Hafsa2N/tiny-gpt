"""Train from the command line, no browser needed.

    python train.py                                        # generated stories, small model
    python train.py --data book.txt --preset medium --steps 5000
    python train.py --data path/to/folder --glob "*.py"    # every .py file in a folder
    python train.py --resume checkpoints/model.pt --steps 4000   # continue where it stopped
"""

import argparse
import sys
import threading

from gpt.data import load_text
from gpt.trainer import PRESETS, TrainConfig, Trainer


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="a UTF-8 text file or a folder (default: generated stories)")
    ap.add_argument("--glob", default="*.txt", help="which files to read when --data is a folder")
    ap.add_argument("--max-chars", type=int, help="cap on how much text to load")
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--vocab", type=int, default=512, help="BPE vocabulary size")
    ap.add_argument("--steps", type=int, default=2000, help="train until this step")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="checkpoints/model.pt")
    ap.add_argument("--resume", help="checkpoint to continue training from")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--slim", action="store_true", help="save weights only (smaller; for deploying a demo)")
    args = ap.parse_args()

    text, source = load_text(args.data, args.glob, args.max_chars)
    trainer: Trainer

    def emit(event: str, d: dict) -> None:
        if event == "step" and d["step"] % 10 == 0:
            print(f"step {d['step']:5d} | loss {d['loss']:.3f} | {d['ms']:.0f} ms | {d['tokens_per_sec']:,} tok/s")
        elif event == "eval":
            print(f"  eval  | train {d['train']:.3f} | val {d['val']:.3f}")
            if d["step"] and d["step"] % args.save_every == 0:
                trainer.save(args.out, slim=args.slim)
                print(f"  saved {args.out}")
        elif event == "sample":
            print(f"  sample @ {d['step']}: {d['text']!r}")

    if args.resume:
        trainer = Trainer.load(args.resume, text, emit, source)
        trainer.tc.max_steps = args.steps
        print(f"resumed {args.resume} at step {trainer.step}")
    else:
        tc = TrainConfig(max_steps=args.steps, batch_size=args.batch, lr=args.lr, min_lr=args.lr / 10)
        trainer = Trainer(text, args.preset, args.vocab, tc, emit, source=source)

    info = trainer.info()
    print(f"data: {source}, {info['chars']:,} chars -> {sum(info['tokens'].values()):,} tokens "
          f"({info['chars_per_token']} chars/token, BPE {trainer.tok.vocab_size} in {info['tokenizer_seconds']}s)")
    print(f"model: {trainer.preset}, {info['params']['total']:,} parameters, {info['threads']} CPU threads")

    try:
        trainer.run(threading.Event())
    except KeyboardInterrupt:
        print("stopped")
    trainer.save(args.out, slim=args.slim)
    print(f"saved {args.out} (step {trainer.step})")


if __name__ == "__main__":
    main()
