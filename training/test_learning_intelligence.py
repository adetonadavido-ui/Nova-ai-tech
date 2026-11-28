import unittest

from learning_intelligence import build_learning_plan


class LearningIntelligenceTests(unittest.TestCase):
    def error(self):
        return {
            "schema": "nova-error-analysis-and-curriculum-v1",
            "checkpoint_sha256": "a" * 64,
            "test_sha256": "b" * 64,
            "curriculum_priorities": [
                {"skill": "algebra", "issue_count": 4},
                {"skill": "physics", "issue_count": 1},
            ],
            "human_review_queue": [
                {"id": "x", "skill_tags": ["algebra"], "difficulty": "introductory"},
                {"id": "y", "skill_tags": ["physics"], "difficulty": "advanced"},
            ],
        }

    def dataset(self):
        return {
            "schema_version": "2.1",
            "human_review_still_required": True,
            "training_skill_difficulty_coverage": {
                "algebra": {"introductory": 2, "intermediate": 0, "advanced": 1},
                "physics": {"introductory": 1, "intermediate": 1, "advanced": 1},
            },
        }

    def taxonomy(self):
        return {"schema": "nova-skill-taxonomy-v1", "skills": [
            {"skill": "algebra", "category": "mathematics"},
            {"skill": "physics", "category": "physics"},
            {"skill": "biology", "category": "biology"},
        ]}

    def test_combines_errors_coverage_and_taxonomy(self):
        result = build_learning_plan(self.error(), self.dataset(), self.taxonomy())
        self.assertEqual(result["skill_count"], 3)
        algebra = next(row for row in result["skill_plan"] if row["skill"] == "algebra")
        self.assertEqual(algebra["priority"], "review_first")
        self.assertEqual(algebra["coverage_gaps"], ["intermediate"])
        biology = next(row for row in result["skill_plan"] if row["skill"] == "biology")
        self.assertEqual(biology["priority"], "coverage_gap")

    def test_zero_minimum_has_no_coverage_gaps(self):
        result = build_learning_plan(self.error(), self.dataset(), minimum_examples_per_level=0)
        algebra = next(row for row in result["skill_plan"] if row["skill"] == "algebra")
        self.assertEqual(algebra["coverage_gaps"], [])

    def test_rejects_bad_hash(self):
        report = self.error()
        report["test_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_learning_plan(report)

    def test_rejects_unreviewed_manifest_flag(self):
        manifest = self.dataset()
        manifest["human_review_still_required"] = False
        with self.assertRaisesRegex(ValueError, "human-review"):
            build_learning_plan(self.error(), manifest)

    def test_does_not_claim_mastery_or_create_training_data(self):
        result = build_learning_plan(self.error(), self.dataset(), self.taxonomy())
        self.assertFalse(result["training_data_created"])
        self.assertTrue(result["human_review_required"])
        self.assertTrue(any("not proof of mastery" in item for item in result["limitations"]))

    def test_taxonomy_only_skills_are_coverage_gaps_not_model_failures(self):
        result = build_learning_plan(self.error(), None, self.taxonomy())
        biology = next(row for row in result["skill_plan"] if row["skill"] == "biology")
        self.assertEqual(biology["priority"], "coverage_gap")
        self.assertEqual(biology["evaluation_issue_count"], 0)


if __name__ == "__main__":
    unittest.main()
