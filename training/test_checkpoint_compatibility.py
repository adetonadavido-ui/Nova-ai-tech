import json
import tempfile
import unittest
from pathlib import Path

import torch

from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from validate_checkpoint import validate


class CheckpointCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        source = self.root / "corpus.txt"
        source.write_text("NOVA research token compatibility test data " * 8, encoding="utf-8")
        self.tokenizer_path = self.root / "tokenizer.json"
        self.tokenizer = NOVATokenizer.train([source], max_vocab_size=80)
        self.tokenizer.save(self.tokenizer_path)
        self.config = NOVATransformerConfig(
            vocab_size=self.tokenizer.get_vocab_size(),
            context_length=32, width=16, layers=1, heads=2, dropout=0.0)
        model = NOVATransformer(self.config)
        self.state = {
            "config": self.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "training_args": {"tokenizer_type": "word"},
        }
        self.checkpoint = self.root / "best.pt"
        torch.save(self.state, self.checkpoint)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matching_pair_passes_and_reports_hashes(self):
        report = validate(self.checkpoint, self.tokenizer_path)
        self.assertEqual(report["status"], "compatible")
        self.assertEqual(report["tokenizer_type"], "word")
        self.assertEqual(len(report["checkpoint_sha256"]), 64)
        self.assertEqual(len(report["tokenizer_sha256"]), 64)

    def test_vocabulary_mismatch_is_rejected(self):
        state = dict(self.state)
        config = dict(state["config"])
        config["vocab_size"] += 1
        state["config"] = config
        torch.save(state, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "Vocabulary mismatch"):
            validate(self.checkpoint, self.tokenizer_path)

    def test_tokenizer_type_mismatch_is_rejected(self):
        state = dict(self.state)
        state["training_args"] = {"tokenizer_type": "bpe"}
        torch.save(state, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "Tokenizer type mismatch"):
            validate(self.checkpoint, self.tokenizer_path)

    def test_incompatible_model_state_shape_is_rejected(self):
        state = dict(self.state)
        broken = dict(state["model_state_dict"])
        broken["token_embedding.weight"] = torch.zeros(3, 3)
        state["model_state_dict"] = broken
        torch.save(state, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "weights do not match"):
            validate(self.checkpoint, self.tokenizer_path)

    def test_missing_required_token_is_rejected(self):
        metadata = json.loads(self.tokenizer_path.read_text(encoding="utf-8"))
        metadata["vocab"].pop("<|eos|>", None)
        self.tokenizer_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate(self.checkpoint, self.tokenizer_path)


if __name__ == "__main__":
    unittest.main()
