import unittest

import torch

from gpt.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GPT(CFG).eval()

    def test_shapes_and_initial_loss(self):
        x = torch.randint(0, 50, (3, 16))
        targets = torch.randint(0, 50, (3, 16))
        logits, loss = self.model(x, targets)
        self.assertEqual(logits.shape, (3, 16, 50))
        # An untrained model should be close to uniform: loss ~ ln(vocab).
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(50.0)).item(), delta=0.3)

    def test_causal_no_peeking_at_the_future(self):
        x = torch.randint(0, 50, (1, 16))
        y = x.clone()
        y[0, 10:] = (y[0, 10:] + 1) % 50  # change only future tokens
        a, _ = self.model(x)
        b, _ = self.model(y)
        torch.testing.assert_close(a[0, :10], b[0, :10])
        self.assertFalse(torch.allclose(a[0, 10:], b[0, 10:]))

    def test_inspect_path_matches_fast_path(self):
        x = torch.randint(0, 50, (2, 16))
        fast, _ = self.model(x)
        capture = {}
        slow, _ = self.model(x, capture=capture)
        torch.testing.assert_close(fast, slow, atol=1e-5, rtol=1e-5)

        att = capture["attention"]
        self.assertEqual(len(att), CFG.n_layer)
        self.assertEqual(att[0].shape, (2, CFG.n_head, 16, 16))
        torch.testing.assert_close(att[0].sum(-1), torch.ones(2, CFG.n_head, 16))  # each row is a distribution
        self.assertEqual(att[0].triu(1).abs().sum().item(), 0.0)  # nothing above the diagonal
        self.assertEqual(len(capture["residual"]), CFG.n_layer + 1)

    def test_weight_tying(self):
        self.assertIs(self.model.lm_head.weight, self.model.wte.weight)

    def test_learns_to_memorize_a_batch(self):
        model = GPT(CFG).train()
        opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0)
        x = torch.randint(0, 50, (4, 16))
        y = torch.roll(x, -1, dims=1)
        first = None
        for _ in range(150):
            _, loss = model(x, y)
            first = first or loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), first * 0.2)

    def test_generate_stays_in_context(self):
        idx = torch.zeros((1, 1), dtype=torch.long)
        out = list(self.model.generate(idx, 40, temperature=1.0, top_k=5))
        self.assertEqual(len(out), 40)
        self.assertTrue(all(0 <= t < 50 for t in out))


if __name__ == "__main__":
    unittest.main()
