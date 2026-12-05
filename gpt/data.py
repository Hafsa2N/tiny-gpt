"""Training text.

By default the model trains on short stories generated from a grammar, so the
project needs no downloads and contains no copyrighted text. Pass any UTF-8
.txt file instead (a public-domain book, your own notes, code) to train on that.
"""

from __future__ import annotations

import random
from pathlib import Path

NAMES = ["Mia", "Leo", "Sam", "Ava", "Ben", "Zoe", "Max", "Lily", "Tom", "Nora", "Omar", "Ivy", "Kai", "Ruby"]
ANIMALS = ["cat", "dog", "fox", "owl", "bear", "rabbit", "duck", "frog", "mouse", "turtle", "squirrel", "pony"]
ADJS = ["little", "big", "brave", "sleepy", "curious", "happy", "tiny", "clever", "shy", "kind", "silly", "old"]
THINGS = ["a red ball", "a shiny stone", "an old map", "a blue kite", "a small key", "a yellow flower",
          "a wooden box", "a funny hat", "a golden feather", "a lost shoe", "a jar of honey", "a paper boat"]
PLACES = ["in the forest", "by the river", "at the park", "under the old tree", "on the hill",
          "near the pond", "in the garden", "behind the barn", "at the beach", "in the meadow"]
FEELINGS = ["happy", "sad", "scared", "excited", "tired", "surprised", "proud", "worried"]
WEATHER = ["The sun was warm.", "It started to rain.", "The wind was cold.", "The sky was full of stars.",
           "Snow fell softly.", "It was a bright morning."]
GOALS = ["to find a friend", "to climb the hill", "to see the sea", "to build a house", "to learn to swim",
         "to fly the kite", "to find the way home"]


def make_stories(count: int = 6000, seed: int = 7) -> str:
    rng = random.Random(seed)
    pick = rng.choice
    stories = []
    for _ in range(count):
        name, friend = rng.sample(NAMES, 2)
        animal, adj, thing, place = pick(ANIMALS), pick(ADJS), pick(THINGS), pick(PLACES)
        goal, feeling = pick(GOALS), pick(FEELINGS)
        lines = [
            pick([
                f"Once upon a time, there was a {adj} {animal} named {name}.",
                f"{name} was a {adj} {animal} who lived {place}.",
                f"There was a {adj} {animal} called {name}.",
            ]),
            pick([pick(WEATHER), f"{name} wanted {goal}.", f"Every day, {name} went {place}."]),
            pick([
                f"One day, {name} found {thing} {place}.",
                f"{name} looked everywhere for {thing}.",
                f"\"What is that?\" asked {name}, pointing at {thing}.",
            ]),
            pick([
                f"Then {name} met {friend}, a {pick(ADJS)} {pick(ANIMALS)}.",
                f"\"Hello,\" said {friend}. \"Can I help you?\"",
                f"{name} felt {feeling}, so {name} called {friend}.",
            ]),
            pick([
                f"Together they went {pick(PLACES)}.",
                f"{name} shared {thing} with {friend}.",
                f"\"Thank you,\" said {name}, and {friend} smiled.",
                f"{friend} helped {name} {goal.removeprefix('to ')}.",
            ]),
            pick([
                "From that day on, they were best friends.",
                f"{name} was very {pick(FEELINGS)}.",
                "They played until the sun went down.",
                "The end.",
            ]),
        ]
        stories.append(" ".join(lines))
    return "\n\n".join(stories) + "\n"


def load_text(path: str | None, pattern: str = "*.txt", max_chars: int | None = None) -> tuple[str, str]:
    """Returns (text, description of the source).

    path: nothing (generated stories), a single file, or a folder. For a folder,
    every file matching `pattern` underneath it is joined, in a stable order,
    until `max_chars` is reached.
    """
    if not path:
        return make_stories(), "generated stories"
    p = Path(path)
    if p.is_dir():
        parts: list[str] = []
        total = 0
        for f in sorted(x for x in p.rglob(pattern) if x.is_file()):
            t = f.read_text(encoding="utf-8", errors="replace")
            parts.append(t)
            total += len(t) + 2
            if max_chars and total >= max_chars:
                break
        if not parts:
            raise ValueError(f"no files matching {pattern!r} under {p}")
        text = "\n\n".join(parts)
        source = f"{p.name}/ ({len(parts)} {pattern} files)"
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
        source = p.name
    if max_chars:
        text = text[:max_chars]
    return text, source
