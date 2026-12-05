import tempfile
import threading
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from gpt.data import make_stories
from gpt.server import App, create_app
from gpt.trainer import TrainConfig, Trainer


class DemoModeTest(unittest.TestCase):
    """A public demo must be impossible to change or overload from the outside."""

    @classmethod
    def setUpClass(cls):
        d = Path(tempfile.mkdtemp())
        t = Trainer(make_stories(300, seed=3), "tiny", 300,
                    TrainConfig(max_steps=4, batch_size=4, eval_every=1000, sample_every=1000, eval_batches=1))
        t.run(threading.Event())
        cls.model = d / "slim.pt"
        t.save(cls.model, slim=True)
        cls.autosave = d / "autosave.pt"
        cls.state = App("ignored text", "x", "tiny", 300, 100, checkpoint=str(cls.model),
                        save_to=str(cls.autosave), demo=True, repo_url="https://github.com/example/tiny-gpt")
        cls.client = TestClient(create_app(cls.state))

    def test_state_reports_demo(self):
        d = self.client.get("/api/state").json()
        self.assertTrue(d["demo"])
        self.assertFalse(d["can_train"])
        self.assertEqual(d["step"], 4)
        self.assertEqual(d["repo_url"], "https://github.com/example/tiny-gpt")

    def test_training_and_reset_are_refused(self):
        for action in ("start", "pause", "reset"):
            r = self.client.post("/api/train", json={"action": action})
            self.assertEqual(r.status_code, 403, action)
        self.assertFalse(self.state.running)
        self.assertFalse(self.autosave.exists())  # demo mode never writes files

    def test_generation_is_capped(self):
        with self.client.stream("POST", "/api/generate", json={"prompt": "Once", "max_tokens": 500}) as r:
            events = [line for line in r.iter_lines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "data: [DONE]")
        self.assertEqual(len(events) - 1, App.DEMO_MAX_TOKENS)

    def test_busy_server_returns_429_and_recovers(self):
        slots = self.state.generation_slots
        for _ in range(App.DEMO_CONCURRENT_GENERATIONS):
            slots.acquire()
        try:
            r = self.client.post("/api/generate", json={"prompt": "Once", "max_tokens": 5})
            self.assertEqual(r.status_code, 429)
        finally:
            for _ in range(App.DEMO_CONCURRENT_GENERATIONS):
                slots.release()
        r = self.client.post("/api/generate", json={"prompt": "Once", "max_tokens": 5})
        self.assertEqual(r.status_code, 200)

    def test_inspection_still_works(self):
        d = self.client.post("/api/inspect", json={"prompt": "Once upon a time"}).json()
        self.assertTrue(d["tokens"])
        self.assertTrue(d["attention"])

    def test_demo_requires_a_model(self):
        with self.assertRaises(ValueError):
            App("text", "x", "tiny", 300, 10, demo=True)

    def test_slim_checkpoint_cannot_resume_training(self):
        with self.assertRaises(ValueError):
            Trainer.load(self.model, make_stories(50, seed=4))


if __name__ == "__main__":
    unittest.main()
