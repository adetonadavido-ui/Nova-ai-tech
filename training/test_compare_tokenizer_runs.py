import json
import tempfile
import unittest
from pathlib import Path

from compare_tokenizer_runs import compare_runs


class CrossTokenizerRunComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = []
        for index, (kind, fmt, vocab, bpb) in enumerate((
            ("word", "nova-word-v1", 500, 2.1),
            ("bpe", "nova-byte-bpe-v1", 500, 1.8),
        )):
            run = self.root / f"run-{index}"
            run.mkdir()
            (run / "best.pt").write_bytes(f"weights-{kind}".encode())
            settings = {
                "tokenizer_type": kind, "vocab_size": vocab,
                "context": 64, "width": 32, "layers": 1, "heads": 2,
                "batch_size": 2, "eval_interval": 10, "learning_rate": 0.0003,
                "validation_fraction": 0.1, "seed": 42, "deterministic": True,
                "max_unknown_rate": None, "device": "cpu",
            }
            manifest = {
                "version": "0.1-research",
                "tokenizer": {"type": kind, "format": fmt},
                "config": {"vocab_size": vocab, "context": 64, "width": 32, "layers": 1, "heads": 2},
                "training_args": {"steps": 40},
                "run_fingerprints": {
                    "schema": "nova-run-fingerprints-v1",
                    "source_manifest_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "corpus_split_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "training_settings": settings,
                },
                "training_performance": {
                    "best_validation_bits_per_byte": bpb,
                    "estimated_training_tokens_per_second": 100.0 + index,
                    "steps_per_second": 2.0,
                    "peak_cuda_memory_allocated_bytes": None,
                },
                "best_validation_loss": 1.2,
                "release_status": "not_approved_for_production",
            }
            (run / "training_manifest.json").write_text(json.dumps(manifest))
            self.runs.append(run)

    def tearDown(self):
        self.tmp.cleanup()

    def test_compares_only_matching_runs_and_ranks_bpb(self):
        result = compare_runs(self.runs)
        self.assertEqual(result["schema"], "nova-cross-tokenizer-run-comparison-v1")
        ranking = result["ranking_by_approx_validation_bits_per_byte"]
        self.assertEqual(ranking[0]["tokenizer_type"], "bpe")
        self.assertEqual(ranking[0]["approx_validation_bits_per_byte"], 1.8)
        self.assertIn("No checkpoint is automatically selected", " ".join(result["interpretation"]))

    def test_rejects_different_document_splits(self):
        manifest_path = self.runs[1] / "training_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["run_fingerprints"]["corpus_split_sha256"] = "different-split"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "not comparable"):
            compare_runs(self.runs)

    def test_rejects_different_architecture(self):
        manifest_path = self.runs[1] / "training_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["config"]["width"] = 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "not comparable"):
            compare_runs(self.runs)

    def test_rejects_same_tokenizer_format(self):
        manifest_path = self.runs[1] / "training_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["tokenizer"]["format"] = "nova-word-v1"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "distinct tokenizer"):
            compare_runs(self.runs)

    def test_rejects_missing_performance_metrics(self):
        manifest_path = self.runs[1] / "training_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["training_performance"]["best_validation_bits_per_byte"]
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "no valid best_validation_bits_per_byte"):
            compare_runs(self.runs)


if __name__ == "__main__":
    unittest.main()
