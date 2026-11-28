import unittest

from compare_evaluations import compare_reports


def report(checkpoint_hash, prediction, exact, test_hash="c" * 64):
    return {
        "checkpoint_sha256": checkpoint_hash,
        "test_sha256": test_hash,
        "predictions": [{
            "id": "math-1", "category": "mathematics",
            "prediction": prediction, "exact_match": exact,
            "expected_contains": ["4"],
            "expected_contains_found": ["4"] if "4" in prediction else [],
        }],
    }


class CompareEvaluationTests(unittest.TestCase):
    def test_compares_identical_test_cases_and_reports_improvement(self):
        result = compare_reports(report("a" * 64, "three", False),
                                 report("b" * 64, "4", True))
        self.assertEqual(result["status"], "compared")
        self.assertEqual(result["exact_match_improvements"], ["math-1"])
        self.assertEqual(result["categories"]["mathematics"]["delta"]["exact_match_rate"], 1.0)

    def test_rejects_different_test_hashes(self):
        with self.assertRaisesRegex(ValueError, "same held-out test file"):
            compare_reports(report("a" * 64, "3", False),
                            report("b" * 64, "4", True, "d" * 64))

    def test_rejects_different_case_sets(self):
        a = report("a" * 64, "3", False)
        b = report("b" * 64, "4", True)
        b["predictions"][0]["id"] = "different-case"
        with self.assertRaisesRegex(ValueError, "same test case IDs"):
            compare_reports(a, b)

    def test_rejects_category_mismatch(self):
        a = report("a" * 64, "3", False)
        b = report("b" * 64, "4", True)
        b["predictions"][0]["category"] = "science"
        with self.assertRaisesRegex(ValueError, "Category mismatch"):
            compare_reports(a, b)


if __name__ == "__main__":
    unittest.main()
