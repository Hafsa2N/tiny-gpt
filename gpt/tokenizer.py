"""Byte-level BPE tokenizer, written from scratch.

This is the same family of algorithm as GPT-2's tokenizer and OpenAI's tiktoken:

1. Split text into chunks (words, numbers, punctuation, whitespace) with a regex,
   so merges never cross a word boundary.
2. Start with the 256 possible bytes as the base vocabulary. Any text in any
   language can be represented, so there is never an "unknown" token.
3. Repeatedly find the most frequent adjacent pair of tokens and merge it into
   a new token. Each merge is remembered, in order.

Encoding new text replays the merges in the order they were learned.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# A close cousin of GPT-2's split pattern, using Python's built-in `re`:
# contractions | optional space + letters | optional space + up to 3 digits |
# optional space + punctuation | underscores | whitespace
SPLIT_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|_+|\s+(?!\S)|\s+"""
)


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new token id, in learning order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def train(self, text: str, vocab_size: int) -> None:
        """Learn `vocab_size - 256` merges from `text`."""
        assert vocab_size >= 256
        # Work on unique chunks with their counts. Far fewer than the raw text.
        chunk_counts = Counter(SPLIT_PATTERN.findall(text))
        words = [(list(chunk.encode("utf-8")), n) for chunk, n in chunk_counts.items()]

        for i in range(vocab_size - 256):
            stats: Counter[tuple[int, int]] = Counter()
            for ids, n in words:
                for pair in zip(ids, ids[1:]):
                    stats[pair] += n
            if not stats:
                break  # every chunk is already a single token
            pair = max(stats, key=stats.get)
            new_id = 256 + i
            words = [(merge(ids, pair, new_id), n) for ids, n in words]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        self._cache.clear()

    def _encode_chunk(self, chunk: bytes, max_merges: int | None) -> list[int]:
        ids = list(chunk)
        limit = 256 + (len(self.merges) if max_merges is None else max_merges)
        while len(ids) >= 2:
            # The pair that was learned earliest gets merged first.
            pair = min(set(zip(ids, ids[1:])), key=lambda p: self.merges.get(p, float("inf")))
            new_id = self.merges.get(pair)
            if new_id is None or new_id >= limit:
                break
            ids = merge(ids, pair, new_id)
        return ids

    def encode(self, text: str, max_merges: int | None = None) -> list[int]:
        """Text -> token ids. `max_merges` replays only the first N merges."""
        ids: list[int] = []
        for chunk in SPLIT_PATTERN.findall(text):
            if max_merges is None:
                cached = self._cache.get(chunk)
                if cached is None:
                    cached = self._cache[chunk] = self._encode_chunk(chunk.encode("utf-8"), None)
                ids.extend(cached)
            else:
                ids.extend(self._encode_chunk(chunk.encode("utf-8"), max_merges))
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_text(self, i: int) -> str:
        """Readable form of a single token (it may be part of a multi-byte character)."""
        return self.vocab[i].decode("utf-8", errors="replace")

    def merge_list(self) -> list[dict]:
        """Every merge in the order it was learned, for the dashboard."""
        return [
            {"left": self.token_text(a), "right": self.token_text(b), "token": self.token_text(t), "id": t}
            for (a, b), t in self.merges.items()
        ]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": [[a, b] for (a, b) in self.merges]}))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_merges(json.loads(Path(path).read_text())["merges"])

    @classmethod
    def from_merges(cls, merges: list[list[int]]) -> "BPETokenizer":
        """Rebuild a trained tokenizer from its ordered merge list."""
        tok = cls()
        for i, (a, b) in enumerate(merges):
            tok.merges[(a, b)] = 256 + i
            tok.vocab[256 + i] = tok.vocab[a] + tok.vocab[b]
        return tok
