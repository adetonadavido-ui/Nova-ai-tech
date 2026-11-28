import tempfile
import unittest
from pathlib import Path

from nova_bpe_tokenizer import NOVABPETokenizer, SPECIAL

class NOVABPETokenizerTests(unittest.TestCase):
    def test_unicode_round_trip_and_special_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.md"
            source.write_text("NOVA learns: café, Yoruba, 日本語 🙂\n<|assistant|>hello", encoding="utf-8")
            tokenizer = NOVABPETokenizer.train([source], vocab_size=400, min_frequency=2)
            sample = "NOVA: café / Yoruba / 日本語 🙂 <|assistant|>hello"
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)
            self.assertEqual(tokenizer.token_to_id("<|assistant|>"), SPECIAL.index("<|assistant|>"))

    def test_save_load_stability(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            saved = Path(directory) / "tokenizer.json"
            source.write_text("repeat repeat repeat multilingual naïve", encoding="utf-8")
            tokenizer = NOVABPETokenizer.train([source], vocab_size=400)
            tokenizer.save(saved)
            loaded = NOVABPETokenizer.from_file(saved)
            sample = "repeat — naïve 🙂"
            self.assertEqual(loaded.encode(sample), tokenizer.encode(sample))
            self.assertEqual(loaded.decode(loaded.encode(sample)), sample)

    def test_byte_fallback_has_no_unknowns_for_unicode(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            source.write_text("ordinary text", encoding="utf-8")
            tokenizer = NOVABPETokenizer.train([source], vocab_size=300)
            ids = tokenizer.encode("unseen 🛰️")
            self.assertTrue(ids)
            self.assertTrue(all(0 <= item < tokenizer.get_vocab_size() for item in ids))
            self.assertNotIn(tokenizer.unk_id, ids)

if __name__ == "__main__":
    unittest.main()
