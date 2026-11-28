import json
import tempfile
import unittest
from pathlib import Path

from model_quality_intelligence import build_quality_report


class ModelQualityIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.test_hash = "a" * 64

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, checkpoint, predictions, test_hash=None):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "test_sha256": test_hash or self.test_hash,
            "checkpoint_sha256": checkpoint,
            "predictions": predictions,
        }), encoding="utf-8")
        return target

    def rows(self, second=""):
        return [
            {"id": "m1", "category": "mathematics", "prediction": "4",
             "exact_match": True, "expected_contains": ["4"],
             "expected_contains_found": ["4"]},
            {"id": "p1", "category": "physics", "prediction": second,
             "exact_match": bool(second), "expected_contains": ["6 N"],
             "expected_contains_found": ["6 N"] if second else []},
        ]

    def test_tracks_history_and_regression_signals(self):
        self.write("run-01/evaluation.json", "b" * 64, self.rows())
        self.write("run-02/evaluation.json", "c" * 64, self.rows("6 N"))
        report = build_quality_report(self.root)
        self.assertEqual(report["evaluation_report_count"], 2)
        history = report["comparable_test_groups"][0]["history"]
        self.assertEqual(history[0]["metrics"]["nonempty_rate"], 0.5)
        self.assertEqual(history[1]["deltas_vs_previous_path"]["nonempty_rate"], 0.5)
        self.assertEqual(history[1]["warnings"], [])

    def test_separates_different_test_sets(self):
        self.write("run-01/evaluation.json", "b" * 64, self.rows())
        self.write("run-02/evaluation.json", "c" * 64, self.rows(), "d" * 64)
        self.assertEqual(len(build_quality_report(self.root)["comparable_test_groups"]), 2)

    def test_duplicate_checkpoint_is_counted_once(self):
        self.write("run-01/evaluation.json", "b" * 64, self.rows())
        self.write("run-02/evaluation.json", "b" * 64, self.rows("6 N"))
        self.assertEqual(build_quality_report(self.root)["evaluation_report_count"], 1)

    def test_rejects_invalid_hash(self):
        self.write("run-01/evaluation.json", "bad", self.rows())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_quality_report(self.root)

    def test_no_history_is_explicit(self):
        report = build_quality_report(self.root)
        self.assertEqual(report["status"], "no_evaluation_history")
        self.assertEqual(report["evaluation_report_count"], 0)


if __name__ == "__main__":
    unittest.main()
