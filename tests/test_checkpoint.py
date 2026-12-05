import tempfile
import threading
import unittest
from pathlib import Path

import torch

from gpt.data import load_text, make_stories
from gpt.trainer import TrainConfig, Trainer

TEXT = make_stories(300, seed=1)


def quick_cfg(steps: int) -> TrainConfig:
    return TrainConfig(max_steps=steps, batch_size=4, eval_every=1000, sample_every=1000, eval_batches=1)


class CheckpointTest(unittest.TestCase):
    def test_save_load_gives_identical_model(self):
        t = Trainer(TEXT, "tiny", 300, quick_cfg(5))
        t.run(threading.Event())
        path = Path(tempfile.mkdtemp()) / "m.pt"
        t.save(path)

        loaded = Trainer.load(path)  # no text: generation only
        self.assertFalse(loaded.can_train)
        self.assertEqual(loaded.step, 5)
        x = torch.tensor([t.tok.encode("Once upon a time")])
        torch.testing.assert_close(t.model(x)[0], loaded.model(x)[0])
        self.assertEqual(loaded.tok.encode(TEXT[:500]), t.tok.encode(TEXT[:500]))

    def test_resume_continues_training(self):
        t = Trainer(TEXT, "tiny", 300, quick_cfg(3))
        t.run(threading.Event())
        path = Path(tempfile.mkdtemp()) / "m.pt"
        t.save(path)

        resumed = Trainer.load(path, TEXT)
        self.assertTrue(resumed.can_train)
        resumed.tc.max_steps = 6
        resumed.run(threading.Event())
        self.assertEqual(resumed.step, 6)
        self.assertEqual(len(resumed.history["loss"]), 6)  # history carried over

    def test_load_folder_with_pattern(self):
        d = Path(tempfile.mkdtemp())
        (d / "a.py").write_text("def a():\n    return 1\n")
        (d / "sub").mkdir()
        (d / "sub" / "b.py").write_text("def b():\n    return 2\n")
        (d / "notes.txt").write_text("ignored")
        text, source = load_text(str(d), "*.py")
        self.assertIn("def a()", text)
        self.assertIn("def b()", text)
        self.assertNotIn("ignored", text)
        self.assertIn("2 *.py files", source)
        capped, _ = load_text(str(d), "*.py", max_chars=10)
        self.assertEqual(len(capped), 10)


if __name__ == "__main__":
    unittest.main()
