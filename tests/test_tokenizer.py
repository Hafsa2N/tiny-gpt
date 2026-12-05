import unittest

from gpt.tokenizer import BPETokenizer

TEXT = "the cat sat on the mat. the cat ate the rat! " * 50 + "naïve café, 日本語 and emoji 🚀 too.\n\n"


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer()
        cls.tok.train(TEXT, 300)

    def test_roundtrip_any_text(self):
        for s in [TEXT, "", "unseen words: xylophone 12345", "  spaces\n\ttabs  ", "🚀🚀 ñ ü 中文"]:
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s)

    def test_merges_compress(self):
        raw = len(TEXT.encode("utf-8"))
        self.assertLess(len(self.tok.encode(TEXT)), raw / 2)

    def test_partial_merges(self):
        self.assertEqual(self.tok.encode("the cat", max_merges=0), list("the cat".encode()))
        fewer = len(self.tok.encode(TEXT, max_merges=10))
        self.assertGreater(fewer, len(self.tok.encode(TEXT)))

    def test_vocab_size(self):
        self.assertEqual(self.tok.vocab_size, 300)

    def test_save_load(self):
        import os
        import tempfile

        path = os.path.join(tempfile.mkdtemp(), "tok.json")
        self.tok.save(path)
        other = BPETokenizer.load(path)
        self.assertEqual(other.encode(TEXT), self.tok.encode(TEXT))


if __name__ == "__main__":
    unittest.main()
