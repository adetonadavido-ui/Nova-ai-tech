import unittest

from curriculum_manager import build_curriculum


class CurriculumManagerTests(unittest.TestCase):
    def analysis(self):
        return {
            "schema": "nova-error-analysis-and-curriculum-v1",
            "checkpoint_sha256": "a" * 64,
            "test_sha256": "b" * 64,
            "human_review_queue": [
                {"id": "a", "category": "mathematics", "skill_tags": ["algebra"],
                 "difficulty": "introductory", "issues": ["reference_mismatch"]},
                {"id": "b", "category": "mathematics", "skill_tags": ["algebra"],
                 "difficulty": "intermediate", "issues": ["missing_reasoning_steps"]},
                {"id": "c", "category": "physics", "skill_tags": ["mechanics"],
                 "difficulty": "advanced", "issues": ["empty_response"]},
            ],
        }

    def test_builds_skill_priorities_and_difficulty_progression(self):
        result = build_curriculum(self.analysis())
        self.assertEqual(result["review_queue_items"], 3)
        algebra = next(row for row in result["skill_priorities"] if row["skill"] == "algebra")
        self.assertEqual(algebra["flagged_examples"], 2)
        self.assertEqual(algebra["difficulty_distribution"]["introductory"], 1)
        self.assertEqual(len(result["difficulty_progression"]), 3)

    def test_filters_low_sample_skill_priorities(self):
        result = build_curriculum(self.analysis(), min_skill_examples=2)
        self.assertEqual([row["skill"] for row in result["skill_priorities"]], ["algebra"])

    def test_rejects_duplicate_queue_ids(self):
        report = self.analysis()
        report["human_review_queue"].append(dict(report["human_review_queue"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            build_curriculum(report)

    def test_rejects_unknown_difficulty(self):
        report = self.analysis()
        report["human_review_queue"][0]["difficulty"] = "expert"
        with self.assertRaisesRegex(ValueError, "difficulty"):
            build_curriculum(report)

    def test_never_claims_to_create_training_data(self):
        result = build_curriculum(self.analysis())
        self.assertTrue(any("not training data" in line for line in result["training_data_policy"]))


if __name__ == "__main__":
    unittest.main()
