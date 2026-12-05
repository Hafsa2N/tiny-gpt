import json
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from gpt.data import make_stories
from gpt.server import App, create_app


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt = Path(tempfile.mkdtemp()) / "latest.pt"
        cls.state = App(make_stories(300, seed=2), "test stories", "tiny", 300, 20, save_to=str(cls.ckpt))
        cls.client = TestClient(create_app(cls.state))

    @classmethod
    def tearDownClass(cls):
        cls.state.pause()

    def test_state(self):
        d = self.client.get("/api/state").json()
        self.assertEqual(d["preset"], "tiny")
        self.assertEqual(d["config"]["vocab_size"], 300)
        self.assertTrue(d["can_train"])

    def test_inspect_shapes(self):
        d = self.client.post("/api/inspect", json={"prompt": "Once upon a time"}).json()
        n = len(d["tokens"])
        cfg = self.state.trainer.cfg
        self.assertEqual(len(d["attention"]), cfg.n_layer)
        self.assertEqual(len(d["attention"][0]), cfg.n_head)
        self.assertEqual(len(d["attention"][0][0]), n)
        self.assertEqual(len(d["lens"]), cfg.n_layer + 1)
        self.assertAlmostEqual(sum(t["p"] for t in d["next"]), 1.0, delta=1.0)

    def test_generate_streams_until_done(self):
        with self.client.stream("POST", "/api/generate", json={"prompt": "Once", "max_tokens": 8}) as r:
            self.assertEqual(r.headers["content-type"].split(";")[0], "text/event-stream")
            events = [line[6:] for line in r.iter_lines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(len(events), 9)
        self.assertIn("text", json.loads(events[0]))

    def test_tokenize_partial_merges(self):
        full = self.client.post("/api/tokenize", json={"text": "Once upon a time"}).json()
        raw = self.client.post("/api/tokenize", json={"text": "Once upon a time", "max_merges": 0}).json()
        self.assertEqual(len(raw["tokens"]), len("Once upon a time"))
        self.assertLess(len(full["tokens"]), len(raw["tokens"]))

    def test_validation_rejects_bad_input(self):
        self.assertEqual(self.client.post("/api/train", json={"action": "explode"}).status_code, 422)
        self.assertEqual(self.client.post("/api/generate", json={"max_tokens": 0}).status_code, 422)
        self.assertEqual(self.client.post("/api/inspect", json={"temperature": -1}).status_code, 422)

    def test_train_start_pause_autosaves(self):
        self.client.post("/api/train", json={"action": "start"})
        deadline = time.time() + 60
        while self.state.trainer.step == 0 and time.time() < deadline:
            time.sleep(0.2)  # wait for the first real training step (after the initial eval + sample)
        r = self.client.post("/api/train", json={"action": "pause"}).json()
        self.assertFalse(r["running"])
        self.assertGreater(r["step"], 0)
        self.assertTrue(self.ckpt.exists())

    def test_dashboard_and_docs_are_served(self):
        self.assertIn("tiny-gpt", self.client.get("/").text)
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertIn("/api/generate", self.client.get("/openapi.json").json()["paths"])


if __name__ == "__main__":
    unittest.main()
