"""Generate text from a trained checkpoint, streamed token by token.

    python generate.py --prompt "Once upon a time"
    python generate.py --ckpt checkpoints/model.pt --prompt "def " --tokens 300 --temp 0.7
"""

import argparse
import sys

import torch

from gpt.trainer import Trainer


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    trainer = Trainer.load(args.ckpt)  # no training text needed just to generate
    print(f"[{args.ckpt}: step {trainer.step}, {trainer.model.num_params():,} params]", file=sys.stderr)

    sys.stdout.write(args.prompt)
    for token in trainer.stream(args.prompt, args.tokens, args.temp, args.top_k):
        sys.stdout.write(token["text"])
        sys.stdout.flush()
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
