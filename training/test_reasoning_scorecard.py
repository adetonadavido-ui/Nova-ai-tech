import unittest

from reasoning_scorecard import build_reasoning_scorecard


class ReasoningScorecardTests(unittest.TestCase):
    def test_scores_required_steps_and_final_answer_phrases(self):
        report = {
            "checkpoint_sha256": "a" * 64,
            "test_sha256": "b" * 64,
            "predictions": [{
                "id": "math-1",
                "category": "mathematics",
                "prediction": "First calculate total cost. Then subtract 1350 from 2000. The change is 650 naira.",
                "reasoning_rubric": {
                    "required_steps": ["calculate total cost", "subtract 1350 from 2000"],
                    "final_answer_contains": ["650 naira"],
                },
            }],
        }
        result = build_reasoning_scorecard(report)
        self.assertEqual(result["rubric_examples_scored"], 1)
        self.assertEqual(result["step_phrase_coverage"], 1.0)
        self.assertEqual(result["final_answer_phrase_coverage"], 1.0)

    def test_missing_step_is_reported(self):
        report = {"predictions": [{
            "id": "p1", "prediction": "The answer is 6 N.",
            "reasoning_rubric": {
                "required_steps": ["use F = ma", "multiply mass by acceleration"],
                "final_answer_contains": ["6 N"],
            },
        }]}
        result = build_reasoning_scorecard(report)
        self.assertEqual(result["step_phrase_coverage"], 0.0)
        self.assertEqual(result["examples"][0]["missing_step_phrases"],
                         ["use f = ma", "multiply mass by acceleration"])

    def test_predictions_without_rubrics_are_not_counted(self):
        result = build_reasoning_scorecard({"predictions": [
            {"id": "plain", "prediction": "Hello"}
        ]})
        self.assertEqual(result["rubric_examples_scored"], 0)
        self.assertIsNone(result["step_phrase_coverage"])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            build_reasoning_scorecard({"predictions": [
                {"id": "x", "prediction": "a"},
                {"id": "x", "prediction": "b"},
            ]})

    def test_empty_rubric_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "required_steps"):
            build_reasoning_scorecard({"predictions": [{
                "id": "x", "prediction": "a",
                "reasoning_rubric": {
                    "required_steps": [],
                    "final_answer_contains": ["answer"],
                },
            }]})


if __name__ == "__main__":
    unittest.main()
