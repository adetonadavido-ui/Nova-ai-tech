import json
import tempfile
import unittest
from pathlib import Path
from runtime_dashboard import build, render

class RuntimeDashboardTests(unittest.TestCase):
    def test_empty_run_is_reported_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build(Path(tmp))
            self.assertEqual(report["status"], "no_telemetry_found")
            self.assertEqual(report["event_count"], 0)
            self.assertIn("not production approval", render(report))

    def test_dashboard_collects_nested_events_lineage_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "pretraining"
            run.mkdir()
            (run / "events.jsonl").write_text(
                '{"event":"evaluation","stage":"pretraining","step":2,"validation_loss":1.2}\n',
                encoding="utf-8")
            (run / "best.pt").write_bytes(b"weights")
            (root / "model-lineage.jsonl").write_text(
                '{"stage":"scratch_pretraining","model_version":"0.1","tokenizer_type":"bpe","best_validation_loss":1.2,"release_status":"research"}\n',
                encoding="utf-8")
            (root / "model-comparison.json").write_text(json.dumps({"groups": []}))
            (root / "tokenizer-comparison.json").write_text(json.dumps({
                "word_tokenizer": {"vocab_size": 500, "fit_seconds": 0.2,
                    "validation": {"token_count_per_pass": 90, "tokens_per_second_median": 120.0, "unknown_rate": 0.01}},
                "byte_bpe_tokenizer": {"vocab_size": 500, "fit_seconds": 0.3,
                    "validation": {"token_count_per_pass": 75, "tokens_per_second_median": 100.0, "unknown_rate": 0.0}}
            }))
            (root / "cross-tokenizer-comparison.json").write_text(json.dumps({
                "ranking_by_approx_validation_bits_per_byte": [{
                    "tokenizer_type": "bpe", "approx_validation_bits_per_byte": 1.8,
                    "training_tokens_per_second": 99.0, "steps_per_second": 2.0,
                    "peak_cuda_memory_allocated_bytes": None, "checkpoint_sha256": "abc123"
                }]
            }))
            (root / "training-regression-report.json").write_text(json.dumps({
                "status": "warning", "evaluation_count": 6,
                "warnings": [{"code": "latest_validation_regression",
                    "message": "Latest validation loss rose beyond the configured threshold."}]
            }))
            (root / "model-quality-intelligence.json").write_text(json.dumps({
                "status": "history_available", "evaluation_report_count": 2,
                "comparable_test_groups": [{"history": [{
                    "path": "run-01/evaluation.json",
                    "metrics": {"nonempty_rate": 0.9, "exact_match_rate": 0.4, "keyword_hit_rate": 0.7},
                    "warnings": ["exact_match_rate_decreased"]
                }]}]
            }))
            report = build(root)
            self.assertEqual(len(report["evaluation_history"]), 1)
            self.assertEqual(len(report["lineage_records"]), 1)
            self.assertEqual(len(report["artifacts"]["best.pt"]), 1)
            self.assertIn("Model lineage", render(report))
            self.assertIsNotNone(report["tokenizer_comparison"])
            self.assertIn("Tokenizer benchmark", render(report))
            self.assertIn("120.0", render(report))
            self.assertIsNotNone(report["cross_tokenizer_comparison"])
            self.assertIn("Matched cross-tokenizer training runs", render(report))
            self.assertIn("1.8", render(report))
            self.assertEqual(report["training_regression"]["status"], "warning")
            self.assertIn("Training regression monitor", render(report))
            self.assertIn("latest_validation_regression", render(report))
            self.assertEqual(report["model_quality_intelligence"]["status"], "history_available")
            self.assertIn("Model quality intelligence", render(report))
            self.assertIn("exact_match_rate_decreased", render(report))

if __name__ == "__main__":
    unittest.main()
