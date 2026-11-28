import unittest

from evidence_verification import build_evidence_verification
from answer_quality import analyze_answer_quality


class AnswerQualityTests(unittest.TestCase):
    def test_empty_answer_is_flagged(self):
        result = analyze_answer_quality("Explain photosynthesis", "")
        self.assertEqual(result["quality_score"], 80)
        self.assertIn("empty_answer", [item["code"] for item in result["flags"]])

    def test_repeated_sentence_is_detected(self):
        result = analyze_answer_quality("Explain plants", "Plants need light to grow. Plants need light to grow.")
        self.assertEqual(result["metrics"]["repeated_sentence_groups"], 1)
        self.assertIn("repeated_sentences", [item["code"] for item in result["flags"]])

    def test_negation_pair_is_review_candidate(self):
        answer = "Water is essential for plant growth. Water is not essential for plant growth."
        result = analyze_answer_quality("Explain plant growth", answer)
        self.assertEqual(result["metrics"]["possible_internal_contradictions"], 1)

    def test_weak_evidence_generates_review_proposal(self):
        audit = {"claims": [{"status": "uncited_claim"}], "possible_numeric_disagreements": []}
        result = analyze_answer_quality("Explain a fact", "A factual statement with enough words to inspect.", audit)
        self.assertIn("uncited_or_invalid_claims", [item["code"] for item in result["flags"]])
        self.assertTrue(any(item["evidence_required"] for item in result["correction_proposals"]))

    def test_numeric_conflicts_are_not_asserted_as_facts(self):
        audit = {"claims": [], "possible_numeric_disagreements": [{"status": "possible_numeric_disagreement_needs_review"}]}
        result = analyze_answer_quality("Compare values", "The reported values differ across sources.", audit)
        self.assertIn("possible_numeric_conflicts_in_sources", [item["code"] for item in result["flags"]])
        self.assertIn("review", [item["severity"] for item in result["flags"]])

    def test_question_coverage_is_labeled_heuristic(self):
        result = analyze_answer_quality("Describe photosynthesis", "Plants use sunlight to make food.")
        self.assertEqual(result["score_type"], "heuristic_diagnostic_not_accuracy_probability")
        self.assertIn("question_term_coverage", result["metrics"])

    def test_no_auto_rewrite(self):
        result = analyze_answer_quality("Explain this", "A sufficiently long response that needs no automatic replacement.")
        self.assertNotIn("corrected_answer", result)
        self.assertIn("No answer is rewritten", result["limitations"][-1])


if __name__ == "__main__":
    unittest.main()
