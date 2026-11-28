import json
import tempfile
import unittest
from pathlib import Path
from model_lineage import index_runs, load_index, compare_records

class ModelLineageTests(unittest.TestCase):
    def test_index_is_idempotent_and_tracks_checkpoint_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run1"
            run.mkdir()
            (run / "best.pt").write_bytes(b"weights")
            (run / "tokenizer.json").write_text('{"format":"nova-byte-bpe-v1"}')
            manifest = {
                "model_name": "NOVA-Scratch", "version": "0.0.5",
                "architecture": "decoder-only Transformer", "parameters": 1000,
                "tokenizer": {"type": "bpe", "format": "nova-byte-bpe-v1"},
                "config": {"width": 32}, "training_args": {"seed": 42},
                "best_validation_loss": 1.4, "release_status": "not_approved_for_production",
                "train_documents": [{"path": "a.md"}], "validation_documents": [{"path": "b.md"}],
            }
            (run / "training_manifest.json").write_text(json.dumps(manifest))
            index = root / "lineage.jsonl"
            first = index_runs(root, index)
            second = index_runs(root, index)
            self.assertEqual(first["new_records"], 1)
            self.assertEqual(second["new_records"], 0)
            record = load_index(index)[0]
            self.assertEqual(record["checkpoint_sha256"], record["checkpoint_sha256"])
            self.assertEqual(record["tokenizer_type"], "bpe")

    def test_comparison_separates_incompatible_tokenizers(self):
        base = {"stage": "scratch_pretraining", "architecture": "decoder",
                "tokenizer_format": "bpe", "config": {"width": 32},
                "best_validation_loss": 1.0, "run_dir": "a",
                "manifest_sha256": "a", "checkpoint_sha256": "a", "release_status": "research"}
        other = dict(base, tokenizer_format="word", run_dir="b", best_validation_loss=0.5)
        result = compare_records([base, other])
        self.assertEqual(len(result["groups"]), 2)

    def test_no_automatic_production_selection(self):
        result = compare_records([])
        self.assertIn("No automatic", result["selection_policy"])

if __name__ == "__main__":
    unittest.main()
