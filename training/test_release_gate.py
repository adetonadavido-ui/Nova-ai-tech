import json
import tempfile
import unittest
from pathlib import Path
from release_gate import assess, sha256, REQUIRED_REVIEWS

class ReleaseGateTests(unittest.TestCase):
    def test_pass_requires_matching_artifacts_and_all_human_reviews(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "best.pt"
            evaluation = root / "evaluation.json"
            review = root / "review.json"
            checkpoint.write_bytes(b"research checkpoint")
            evaluation.write_text(json.dumps({
                "checkpoint_sha256": sha256(checkpoint),
                "examples": 12,
                "nonempty_responses": 12
            }), encoding="utf-8")
            review.write_text(json.dumps({
                "scope": "research_demo",
                "decision": "approved",
                "reviewer": "Independent human reviewer",
                "reviewed_at": "2026-11-28",
                "checkpoint_sha256": sha256(checkpoint),
                "evaluation_sha256": sha256(evaluation),
                "checks": {name: True for name in REQUIRED_REVIEWS}
            }), encoding="utf-8")
            result = assess(checkpoint, evaluation, review)
            self.assertEqual(result["status"], "pass")
            self.assertFalse(result["production_approval"])

    def test_mismatched_checkpoint_and_missing_review_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "best.pt"
            evaluation = root / "evaluation.json"
            review = root / "review.json"
            checkpoint.write_bytes(b"checkpoint A")
            evaluation.write_text(json.dumps({
                "checkpoint_sha256": "not-the-checkpoint",
                "examples": 20,
                "nonempty_responses": 20
            }), encoding="utf-8")
            review.write_text("{}", encoding="utf-8")
            result = assess(checkpoint, evaluation, review)
            self.assertEqual(result["status"], "blocked")
            self.assertGreaterEqual(len(result["failures"]), 5)

if __name__ == "__main__":
    unittest.main()
