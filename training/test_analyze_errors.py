import unittest

from analyze_errors import analyze_report


class ErrorAnalysisTests(unittest.TestCase):
    def report(self):
        return {
            "checkpoint_sha256": "a" * 64,
            "test_sha256": "b" * 64,
            "predictions": [
                {
                    "id": "math-1", "category": "mathematics",
                    "prediction": "The result is 6.",
                    "reference_answer": "2 × 3 = 6",
                    "exact_match": False,
                    "expected_contains": ["6", "show multiplication"],
                    "expected_contains_found": ["6"],
                    "reasoning_rubric": {
                        "required_steps": ["2 × 3"],
                        "final_answer_contains": ["6"],
                    },
                    "skill_tags": ["multiplication", "word-problems"],
                },
                {
                    "id": "physics-1", "category": "physics",
                    "prediction": "", "reference_answer": "6 N",
                    "exact_match": False, "expected_contains": ["6 N"],
                    "expected_contains_found": [],
                },
            ],
        }

    def test_flags_errors_and_prioritizes_skill_tags(self):
        result = analyze_report(self.report())
        self.assertEqual(result["flagged_examples"], 2)
        first = result["human_review_queue"][0]
        self.assertIn("missing_expected_terms", first["issues"])
        self.assertIn("missing_reasoning_steps", first["issues"])
        self.assertIn("multiplication", [row["skill"] for row in result["curriculum_priorities"]])

    def test_empty_response_is_flagged(self):
        result = analyze_report(self.report())
        physics = next(row for row in result["human_review_queue"] if row["id"] == "physics-1")
        self.assertIn("empty_response", physics["issues"])

    def test_rejects_invalid_hash(self):
        report = self.report()
        report["test_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "test_sha256"):
            analyze_report(report)

    def test_rejects_duplicate_ids(self):
        report = self.report()
        report["predictions"].append(dict(report["predictions"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            analyze_report(report)

    def test_preserves_difficulty_for_curriculum_triage(self):
        report = self.report()
        report["predictions"][0]["difficulty"] = "intermediate"
        result = analyze_report(report)
        math = next(row for row in result["human_review_queue"] if row["id"] == "math-1")
        self.assertEqual(math["difficulty"], "intermediate")

    def test_rejects_unknown_difficulty(self):
        report = self.report()
        report["predictions"][0]["difficulty"] = "expert"
        with self.assertRaisesRegex(ValueError, "Invalid difficulty"):
            analyze_report(report)

    def test_does_not_claim_to_generate_training_data(self):
        result = analyze_report(self.report())
        self.assertTrue(any("separate train split" in item
                            for item in result["curriculum_guidance"]))


if __name__ == "__main__":
    unittest.main()
