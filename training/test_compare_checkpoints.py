import json
import tempfile
import unittest
from pathlib import Path

from compare_checkpoints import compare_reports


class CheckpointComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base.json"
        self.candidate = self.root / "candidate.json"
        self.common = {
            "test_sha256": "a" * 64,
            "predictions": [
                {"id": "m1", "category": "mathematics", "prediction": "4",
                 "exact_match": True, "expected_contains": ["4"]},
                {"id": "p1", "category": "physics", "prediction": "",
                 "exact_match": False, "expected_contains": ["6 N"]},
            ],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def write_reports(self, left=None, right=None):
        left = left or dict(self.common, checkpoint_sha256="b" * 64)
        right = right or dict(self.common, checkpoint_sha256="c" * 64)
        self.base.write_text(json.dumps(left), encoding="utf-8")
        self.candidate.write_text(json.dumps(right), encoding="utf-8")

    def test_compares_identical_test_sets_and_reports_deltas(self):
        right = dict(self.common, checkpoint_sha256="c" * 64)
        right["predictions"] = [dict(self.common["predictions"][0]),
            {"id": "p1", "category": "physics", "prediction": "6 N",
             "exact_match": True, "expected_contains": ["6 N"]}]
        self.write_reports(right=right)
        result = compare_reports(self.base, self.candidate)
        self.assertEqual(result["delta"]["nonempty_rate"], 0.5)
        self.assertEqual(result["changed_prediction_ids"], ["p1"])
        self.assertEqual(result["per_category"]["physics"]["exact_match_rate_delta"], 1.0)

    def test_rejects_different_test_hashes(self):
        right = dict(self.common, checkpoint_sha256="c" * 64, test_sha256="d" * 64)
        self.write_reports(right=right)
        with self.assertRaisesRegex(ValueError, "different test-file hashes"):
            compare_reports(self.base, self.candidate)

    def test_rejects_different_case_ids(self):
        right = dict(self.common, checkpoint_sha256="c" * 64)
        right["predictions"] = [dict(self.common["predictions"][0])]
        self.write_reports(right=right)
        with self.assertRaisesRegex(ValueError, "same held-out case IDs"):
            compare_reports(self.base, self.candidate)

    def test_rejects_invalid_checkpoint_hash(self):
        left = dict(self.common, checkpoint_sha256="not-a-hash")
        self.write_reports(left=left)
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            compare_reports(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
