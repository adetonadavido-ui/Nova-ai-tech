import unittest

from evidence_verification import build_evidence_verification


class EvidenceVerificationTests(unittest.TestCase):
    def test_strong_citation_alignment(self):
        sources = [{"filename": "Physics notes", "chunk_content": "The speed of light in vacuum is approximately 299792458 metres per second."}]
        research = {"source_assessments": [{"citation_id": "E1", "source_name": "Physics notes"}]}
        result = build_evidence_verification(
            "The speed of light in vacuum is approximately 299792458 metres per second. [E1]",
            sources, research,
        )
        self.assertEqual(result["claims"][0]["status"], "strong_lexical_alignment")

    def test_citation_remains_attached_to_its_sentence(self):
        sources = [
            {"chunk_content": "The speed of light in vacuum is approximately 299792458 metres per second."},
            {"chunk_content": "Plants use photosynthesis to convert light energy into chemical energy."},
        ]
        research = {"source_assessments": [
            {"citation_id": "E1", "source_name": "Physics"},
            {"citation_id": "E2", "source_name": "Biology"},
        ]}
        result = build_evidence_verification(
            "The speed of light in vacuum is approximately 299792458 metres per second. [E1] "
            "Plants use photosynthesis to convert light energy into chemical energy. [E2]",
            sources, research,
        )
        self.assertEqual(result["claim_count"], 2)
        self.assertEqual(result["claims"][0]["citation_ids"], ["E1"])
        self.assertEqual(result["claims"][0]["status"], "strong_lexical_alignment")
        self.assertEqual(result["claims"][1]["citation_ids"], ["E2"])

    def test_invalid_citation_detected(self):
        result = build_evidence_verification(
            "The speed of light in vacuum is a constant physical quantity. [E9]",
            [{"chunk_content": "The speed of light is constant."}],
            {"source_assessments": [{"citation_id": "E1"}]},
        )
        self.assertEqual(result["claims"][0]["status"], "invalid_citation")
        self.assertEqual(result["claims"][0]["invalid_citation_ids"], ["E9"])

    def test_uncited_claim_detected(self):
        result = build_evidence_verification(
            "The speed of light in vacuum is a constant physical quantity.",
            [{"chunk_content": "The speed of light is constant."}],
            {"source_assessments": [{"citation_id": "E1"}]},
        )
        self.assertEqual(result["claims"][0]["status"], "uncited_claim")

    def test_numeric_support_incomplete(self):
        result = build_evidence_verification(
            "The speed of light in vacuum is exactly 300000000 metres per second. [E1]",
            [{"chunk_content": "The speed of light in vacuum is approximately 299792458 metres per second."}],
            {"source_assessments": [{"citation_id": "E1", "source_name": "Physics"}]},
        )
        self.assertEqual(result["claims"][0]["status"], "numeric_support_incomplete")
        self.assertEqual(result["claims"][0]["best_cited_evidence"]["numeric_values_missing"], ["300000000"])

    def test_alternative_evidence_suggested(self):
        sources = [
            {"chunk_content": "Photosynthesis converts light energy into chemical energy in plants."},
            {"chunk_content": "Plants use photosynthesis to convert light energy into chemical energy."},
        ]
        research = {"source_assessments": [{"citation_id": "E1"}, {"citation_id": "E2"}]}
        result = build_evidence_verification(
            "Photosynthesis converts light energy into chemical energy in plants. [E1]",
            sources, research,
        )
        self.assertTrue(result["claims"][0]["alternative_evidence_candidates"])

    def test_empty_evidence_is_safe(self):
        result = build_evidence_verification("This statement has several important factual details.", [], {})
        self.assertEqual(result["claim_count"], 1)
        self.assertEqual(result["claims"][0]["status"], "uncited_claim")


if __name__ == "__main__":
    unittest.main()
