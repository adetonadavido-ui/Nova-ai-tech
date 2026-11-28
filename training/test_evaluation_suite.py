import unittest

from evaluation_suite import build_scorecard


class EvaluationSuiteTests(unittest.TestCase):
    def report(self):
        return {
            "checkpoint": "best.pt",
            "checkpoint_sha256": "a" * 64,
            "test_sha256": "b" * 64,
            "predictions": [
                {"id": "r1", "category": "reasoning", "prediction": "because",
                 "exact_match": True, "expected_contains": ["because"],
                 "expected_contains_found": ["because"]},
                {"id": "m1", "category": "mathematics", "prediction": "4",
                 "exact_match": False, "expected_contains": ["4", "units"],
                 "expected_contains_found": ["4"]},
            ],
        }

    def test_scorecard_calculates_category_metrics_and_flags_missing(self):
        result = build_scorecard(self.report(),
                                 required_categories=["reasoning", "mathematics", "science"])
        self.assertEqual(result["status"], "coverage_incomplete")
        self.assertEqual(result["categories"]["reasoning"]["exact_match_rate"], 1.0)
        self.assertEqual(result["categories"]["mathematics"]["keyword_hit_rate"], 0.5)
        self.assertEqual(result["missing_or_underrepresented_categories"], ["science"])

    def test_complete_coverage_passes_only_the_coverage_gate(self):
        result = build_scorecard(self.report(), required_categories=["reasoning", "mathematics"])
        self.assertEqual(result["status"], "coverage_complete")
        self.assertIn("not a release approval", " ".join(result["limitations"]))

    def test_default_taxonomy_matches_nova_draft_benchmark_domains(self):
        from evaluation_suite import DEFAULT_CATEGORIES
        expected = {
            "artificial-intelligence",
            "biology",
            "chemistry",
            "computing",
            "databases",
            "defensive-cybersecurity",
            "engineering",
            "environment",
            "mathematics",
            "networking",
            "physics",
            "privacy",
            "statistics",
            "technical-writing",
        }
        self.assertEqual(set(DEFAULT_CATEGORIES), expected)

    def test_duplicate_ids_are_rejected(self):
        report = self.report()
        report["predictions"].append(dict(report["predictions"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_scorecard(report)

    def test_empty_report_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "predictions list"):
            build_scorecard({})

    def test_duplicate_required_categories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be unique"):
            build_scorecard(self.report(), required_categories=["science", "Science"])

    def test_non_string_case_id_is_rejected(self):
        report = self.report()
        report["predictions"][0]["id"] = 123
        with self.assertRaisesRegex(ValueError, "string id"):
            build_scorecard(report)


    def test_response_shape_flags_empty_and_repeated_outputs_without_claiming_quality(self):
        report = self.report()
        report["predictions"].extend([
            {"id": "r2", "category": "reasoning", "prediction": "because",
             "exact_match": False, "expected_contains": [], "expected_contains_found": []},
            {"id": "empty", "category": "computing", "prediction": "   ",
             "exact_match": False, "expected_contains": [], "expected_contains_found": []},
        ])
        result = build_scorecard(report, required_categories=[])
        shape = result["response_shape"]
        self.assertEqual(shape["empty_responses"], 1)
        self.assertEqual(shape["repeated_response_groups"], 1)
        self.assertEqual(shape["repeated_response_instances"], 2)
        self.assertEqual(len(shape["repeated_response_hashes"][0]["response_sha256"]), 64)
        self.assertIn("do not measure semantic correctness", " ".join(shape["limitations"]))


if __name__ == "__main__":
    unittest.main()
