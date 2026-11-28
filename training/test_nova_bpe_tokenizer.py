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


    def test_training_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.txt"
            source.write_text(("alpha beta gamma " * 30) + ("gamma delta " * 20), encoding="utf-8")
            first = NOVABPETokenizer.train([source], vocab_size=360)
            second = NOVABPETokenizer.train([source], vocab_size=360)
            self.assertEqual(first.merges, second.merges)
            sample = "alpha delta unseen 🚀"
            self.assertEqual(first.encode(sample), second.encode(sample))

    def test_duplicate_merge_outputs_reuse_ids_without_vocab_holes(self):
        tokenizer = NOVABPETokenizer([
            ("61", "62"),       # ab
            ("6162", "63"),     # abc
            ("62", "63"),       # bc
            ("61", "6263"),     # abc via a + bc: reuse existing ID
        ])
        self.assertEqual(tokenizer.get_vocab_size(), len(tokenizer.id_to_piece))
        self.assertEqual(sorted(tokenizer.id_to_piece), list(range(tokenizer.get_vocab_size())))
        self.assertEqual(tokenizer.decode(tokenizer.encode("abc")), "abc")

    def test_invalid_merge_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            NOVABPETokenizer([("6162", "63")])

    def test_incompatible_tokenizer_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "tokenizer.json"
            saved.write_text('{"format":"nova-byte-bpe-v1","special_tokens":[],"base_byte_count":256,"merges":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                NOVABPETokenizer.from_file(saved)

    def test_invalid_vocabulary_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.txt"
            source.write_text("simple text", encoding="utf-8")
            with self.assertRaises(ValueError):
                NOVABPETokenizer.train([source], vocab_size=100)

if __name__ == "__main__":
    unittest.main()
