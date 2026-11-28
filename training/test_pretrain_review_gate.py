import unittest

from pretrain_from_scratch import validate_corpus_review, REQUIRED_CORPUS_REVIEW_CHECKS


class CorpusReviewGateTests(unittest.TestCase):
    def approved_record(self):
        return {
            "path": "texts/example.md",
            "consent": True,
            "human_reviewed": True,
            "review_status": "independently_human_reviewed",
            "reviewer": "Independent reviewer",
            "reviewed_at": "2026-11-28T20:00:00+00:00",
            "review_notes": "Checked the complete document against the review rubric.",
            "review_checks": {key: True for key in REQUIRED_CORPUS_REVIEW_CHECKS},
        }

    def test_approved_document_passes(self):
        result = validate_corpus_review([self.approved_record()])
        self.assertEqual(result, {"status": "approved", "documents": 1})

    def test_pending_document_is_blocked(self):
        record = self.approved_record()
        record["human_reviewed"] = False
        record["review_status"] = "project_owner_authorized_research_use"
        with self.assertRaisesRegex(ValueError, "not passed independent human review"):
            validate_corpus_review([record])

    def test_missing_review_check_is_blocked(self):
        record = self.approved_record()
        record["review_checks"]["safety"] = False
        with self.assertRaisesRegex(ValueError, "incomplete human-review checks"):
            validate_corpus_review([record])

    def test_timezone_is_required(self):
        record = self.approved_record()
        record["reviewed_at"] = "2026-11-28T20:00:00"
        with self.assertRaisesRegex(ValueError, "must include a timezone"):
            validate_corpus_review([record])

    def test_empty_provenance_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "non-empty provenance"):
            validate_corpus_review([])


if ( __name__ == "__main__" ):
    unittest.main()
