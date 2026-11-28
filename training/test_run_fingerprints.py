import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pretrain_from_scratch import build_run_fingerprints, canonical_sha256


class RunFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "manifest.json"
        self.tokenizer = self.root / "tokenizer.json"
        self.train = self.root / "train.bin"
        self.validation = self.root / "validation.bin"
        self.manifest.write_text('{"documents": []}', encoding="utf-8")
        self.tokenizer.write_text('{"format":"nova-byte-bpe-v1"}', encoding="utf-8")
        self.train.write_bytes(b"train tokens")
        self.validation.write_bytes(b"validation tokens")
        self.args = SimpleNamespace(tokenizer="bpe", vocab_size=2000, context=64,
            width=32, layers=1, heads=2, batch_size=2, eval_interval=10,
            learning_rate=0.0003, validation_fraction=0.1, seed=42,
            deterministic=True, max_unknown_rate=None)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return build_run_fingerprints(self.manifest, self.tokenizer, self.train,
            self.validation, "split-hash", self.args, "cpu")

    def test_hashes_all_critical_inputs(self):
        result = self.build()
        self.assertEqual(result["schema"], "nova-run-fingerprints-v1")
        for key in ("source_manifest_sha256", "corpus_split_sha256",
                    "tokenizer_sha256", "train_tokens_sha256",
                    "validation_tokens_sha256", "training_settings_sha256"):
            self.assertTrue(result[key])

    def test_tokenizer_change_changes_fingerprint(self):
        before = self.build()
        self.tokenizer.write_text('{"format":"nova-word-v1"}', encoding="utf-8")
        self.assertNotEqual(before["tokenizer_sha256"], self.build()["tokenizer_sha256"])

    def test_training_setting_change_changes_fingerprint(self):
        before = self.build()
        self.args.context = 128
        self.assertNotEqual(before["training_settings_sha256"],
                            self.build()["training_settings_sha256"])

    def test_token_stream_change_changes_fingerprint(self):
        before = self.build()
        self.train.write_bytes(b"changed tokens")
        self.assertNotEqual(before["train_tokens_sha256"], self.build()["train_tokens_sha256"])

    def test_canonical_hash_is_key_order_independent(self):
        self.assertEqual(canonical_sha256({"a": 1, "b": 2}),
                         canonical_sha256({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()
