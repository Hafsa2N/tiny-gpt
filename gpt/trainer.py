"""Training loop, evaluation, sampling and model inspection.

The trainer publishes what it does as events (step, eval, sample, status)
through a callback. The command-line script prints them. The server streams
them to the browser.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer

PRESETS = {
    "tiny": dict(n_layer=2, n_head=2, n_embd=64, block_size=64),
    "small": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),
    "medium": dict(n_layer=6, n_head=6, n_embd=192, block_size=128),
}


@dataclass
class TrainConfig:
    batch_size: int = 16
    max_steps: int = 2000
    lr: float = 2e-3
    min_lr: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 8
    sample_every: int = 100
    seed: int = 1337


class Trainer:
    def __init__(
        self,
        text: str,
        preset: str = "small",
        vocab_size: int = 512,
        train_cfg: TrainConfig | None = None,
        emit: Callable[[str, dict], None] | None = None,
        tokenizer: BPETokenizer | None = None,
        model_cfg: GPTConfig | None = None,
        source: str = "",
        bpe_sample_chars: int = 1_000_000,
    ) -> None:
        """`text` may be empty when loading a checkpoint just to generate."""
        self.emit = emit or (lambda event, data: None)
        self.tc = train_cfg or TrainConfig()
        self.preset = preset
        self.source = source
        torch.manual_seed(self.tc.seed)
        self.gen = torch.Generator().manual_seed(self.tc.seed)

        t0 = time.perf_counter()
        if tokenizer is None:
            # Like production tokenizers, learn merges from a sample, then encode everything.
            self.emit("status", {"message": "training tokenizer"})
            tokenizer = BPETokenizer()
            tokenizer.train(text[:bpe_sample_chars], vocab_size)
        self.tok = tokenizer
        ids = torch.tensor(self.tok.encode(text), dtype=torch.long)
        self.tokenizer_seconds = time.perf_counter() - t0
        self.chars = len(text)

        split = int(0.9 * len(ids))
        self.train_ids, self.val_ids = ids[:split], ids[split:]

        self.cfg = model_cfg or GPTConfig(vocab_size=self.tok.vocab_size, **PRESETS[preset])
        # Enough tokens for a training batch on both splits?
        self.can_train = len(self.val_ids) > self.cfg.block_size + 1
        self.model = GPT(self.cfg)
        self.opt = self.model.configure_optimizer(self.tc.lr, self.tc.weight_decay)

        self.step = 0
        self.history: dict[str, list] = {"loss": [], "eval": [], "samples": []}
        self.lock = threading.RLock()  # training and inspection take turns with the model

    # ------------------------------------------------------------------ data

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train_ids if split == "train" else self.val_ids
        T = self.cfg.block_size
        ix = torch.randint(len(data) - T - 1, (self.tc.batch_size,), generator=self.gen)
        x = torch.stack([data[i : i + T] for i in ix])
        y = torch.stack([data[i + 1 : i + T + 1] for i in ix])  # the target is always the next token
        return x, y

    # ------------------------------------------------------------------ training

    def lr_at(self, step: int) -> float:
        """Linear warmup, then cosine decay to min_lr."""
        tc = self.tc
        if step < tc.warmup_steps:
            return tc.lr * (step + 1) / tc.warmup_steps
        progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
        return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)

    def train_step(self) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            self.model.train()
            lr = self.lr_at(self.step)
            for group in self.opt.param_groups:
                group["lr"] = lr
            x, y = self.get_batch("train")
            _, loss = self.model(x, y)                # forward
            self.opt.zero_grad(set_to_none=True)
            loss.backward()                            # backprop (autograd)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.grad_clip)
            self.opt.step()                            # AdamW update
            self.step += 1
            dt = time.perf_counter() - t0
        info = {
            "step": self.step,
            "loss": round(loss.item(), 4),
            "lr": lr,
            "grad_norm": round(float(norm), 3),
            "ms": round(dt * 1000, 1),
            "tokens_per_sec": round(x.numel() / dt),
        }
        self.history["loss"].append([self.step, info["loss"]])
        return info

    @torch.no_grad()
    def evaluate(self) -> dict:
        with self.lock:
            self.model.eval()
            out = {"step": self.step}
            for split in ("train", "val"):
                losses = [self.model(*self.get_batch(split))[1].item() for _ in range(self.tc.eval_batches)]
                out[split] = round(sum(losses) / len(losses), 4)
        self.history["eval"].append(out)
        return out

    def sample(self, prompt: str = "", length: int = 80, temperature: float = 0.8) -> str:
        with self.lock:
            self.model.eval()
            ids = self.tok.encode(prompt) or self.tok.encode("\n")
            idx = torch.tensor([ids], dtype=torch.long)
            out = list(self.model.generate(idx, length, temperature, top_k=40))
        return self.tok.decode(out)

    def run(self, stop: threading.Event) -> None:
        """Train until `stop` is set or max_steps is reached, emitting events."""
        if not self.can_train:
            self.emit("status", {"message": "no training text loaded (generation only)"})
            return
        if self.step == 0:
            self._eval_and_sample()
        while not stop.is_set() and self.step < self.tc.max_steps:
            self.emit("step", self.train_step())
            if self.step % self.tc.eval_every == 0:
                self.emit("eval", self.evaluate())
            if self.step % self.tc.sample_every == 0:
                self._sample_event()
        if self.step >= self.tc.max_steps:
            self.emit("status", {"message": "finished", "step": self.step})

    def _eval_and_sample(self) -> None:
        self.emit("eval", self.evaluate())
        self._sample_event()

    def _sample_event(self) -> None:
        s = {"step": self.step, "text": self.sample()}
        self.history["samples"].append(s)
        self.emit("sample", s)

    # ------------------------------------------------------------------ inspection

    @torch.no_grad()
    def inspect(self, prompt: str, temperature: float = 1.0, max_tokens: int = 48) -> dict:
        """What the model sees and thinks for `prompt`:
        tokens, next-token probabilities, attention for every head, and the
        "logit lens": the prediction read off the residual stream after each layer."""
        ids = self.tok.encode(prompt)[-max_tokens:]
        if not ids:
            return {"tokens": []}
        with self.lock:
            self.model.eval()
            capture: dict = {}
            logits, _ = self.model(torch.tensor([ids]), capture=capture)
            probs = F.softmax(logits[0, -1] / max(temperature, 1e-5), dim=-1)
            top = torch.topk(probs, 10)

            lens = []
            for layer, resid in enumerate(capture["residual"]):
                p = F.softmax(self.model.lm_head(self.model.ln_f(resid[0])), dim=-1)
                best_p, best_i = p.max(dim=-1)
                lens.append([
                    {"token": self.tok.token_text(int(i)), "p": round(float(q), 3)}
                    for i, q in zip(best_i, best_p)
                ])

            attention = [
                [[[round(v, 3) for v in row] for row in head.tolist()] for head in layer[0]]
                for layer in capture["attention"]
            ]
        return {
            "tokens": [{"id": i, "text": self.tok.token_text(i)} for i in ids],
            "next": [{"token": self.tok.token_text(int(i)), "p": round(float(p), 4)} for p, i in zip(top.values, top.indices)],
            "attention": attention,  # [layer][head][query][key]
            "lens": lens,            # [embedding + each layer][position] -> best guess
        }

    def stream(self, prompt: str, length: int, temperature: float, top_k: int = 40):
        """Yields generated text one token at a time."""
        ids = self.tok.encode(prompt) or self.tok.encode("\n")
        idx = torch.tensor([ids], dtype=torch.long)
        gen = self.model.generate(idx, length, temperature, top_k)
        while True:
            with self.lock:  # one token at a time, so training can interleave
                self.model.eval()
                try:
                    token = next(gen)
                except StopIteration:
                    return
            yield {"id": token, "text": self.tok.token_text(token)}

    def tokenize(self, text: str, max_merges: int | None = None) -> dict:
        ids = self.tok.encode(text, max_merges)
        return {"tokens": [{"id": i, "text": self.tok.token_text(i)} for i in ids], "chars": len(text)}

    # ------------------------------------------------------------------ info + checkpoints

    def info(self) -> dict:
        return {
            "preset": self.preset,
            "config": self.cfg.to_dict(),
            "train": asdict(self.tc),
            "params": self.model.param_breakdown(),
            "tokens": {"train": len(self.train_ids), "val": len(self.val_ids)},
            "chars": self.chars,
            "chars_per_token": round(self.chars / max(1, len(self.train_ids) + len(self.val_ids)), 2),
            "tokenizer_seconds": round(self.tokenizer_seconds, 2),
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "step": self.step,
            "source": self.source,
            "can_train": self.can_train,
        }

    def save(self, path: str | Path, slim: bool = False) -> Path:
        """Everything needed to generate text or resume training exactly where it stopped:
        weights, optimizer state (AdamW moments), tokenizer merges, configs, history.

        slim=True leaves out the optimizer state (2/3 of the file). The result can
        generate and be inspected but not resume training: right for shipping a demo."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            ckpt = {
                "format": "tiny-gpt/1",
                "model": self.model.state_dict(),
                "optimizer": None if slim else self.opt.state_dict(),
                "config": self.cfg.to_dict(),
                "train": asdict(self.tc),
                "preset": self.preset,
                "step": self.step,
                "merges": [list(p) for p in self.tok.merges],
                "history": self.history,
                "source": self.source,
            }
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(ckpt, tmp)
            tmp.replace(path)  # atomic: a crash mid-save never leaves a broken checkpoint
        return path

    @classmethod
    def load(
        cls,
        path: str | Path,
        text: str = "",
        emit: Callable[[str, dict], None] | None = None,
        source: str | None = None,
    ) -> "Trainer":
        """Rebuild a trainer from a checkpoint. Pass `text` to keep training,
        or leave it empty to only generate and inspect."""
        # weights_only=True: never execute pickled code from a checkpoint file.
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        tok = BPETokenizer.from_merges(ckpt["merges"])
        trainer = cls(
            text,
            ckpt["preset"],
            tok.vocab_size,
            TrainConfig(**ckpt["train"]),
            emit,
            tokenizer=tok,
            model_cfg=GPTConfig(**ckpt["config"]),
            source=source if source is not None else ckpt.get("source", ""),
        )
        trainer.model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer"):
            trainer.opt.load_state_dict(ckpt["optimizer"])
        elif text:
            raise ValueError(f"{path} is a slim (generation-only) checkpoint and can't resume training")
        trainer.step = ckpt["step"]
        trainer.history = ckpt["history"]
        return trainer
