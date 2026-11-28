import unittest

from corpus_review_gate import (
    validate_corpus_review,
    validate_reviewed_dialogue_record,
    load_reviewed_dialogue_paths,
    REQUIRED_CORPUS_REVIEW_CHECKS,
)


class CorpusReviewGateTests(unittest.TestCase):
    def approved_record(self):
        return {
            "path": "texts/example.md",
            "source": "Original project dialogue",
            "license": "Project-created",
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

    def test_sft_dialogue_approval_uses_the_same_human_review_evidence(self):
        record = self.approved_record()
        record["source"] = "Original project dialogue"
        record["license"] = "Project-created"
        validate_reviewed_dialogue_record(record)

    def test_sft_dialogue_blocks_pending_review(self):
        record = self.approved_record()
        record["human_reviewed"] = False
        record["review_status"] = "pending_independent_human_review"
        with self.assertRaisesRegex(ValueError, "independent human review"):
            validate_reviewed_dialogue_record(record)

    def test_sft_loader_selects_only_reviewed_synthetic_dialogues(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "approved.md").write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            (root / "legacy.md").write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            approved = self.approved_record()
            approved.update({
                "path": "approved.md",
                "data_type": "synthetic_instruction_dialogue",
                "source": "Original project dialogue",
                "license": "Project-created",
            })
            legacy = {"path": "legacy.md", "data_type": "reference", "consent": True}
            paths = load_reviewed_dialogue_paths({"train": [approved, legacy]}, "train", root)
            self.assertEqual(paths, [root / "approved.md"])

    def test_sft_loader_blocks_unreviewed_synthetic_dialogue(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pending.md").write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            pending = self.approved_record()
            pending.update({
                "path": "pending.md",
                "data_type": "synthetic_instruction_dialogue",
                "source": "Original project dialogue",
                "license": "Project-created",
                "human_reviewed": False,
                "review_status": "pending_independent_human_review",
            })
            with self.assertRaisesRegex(ValueError, "independent human review"):
                load_reviewed_dialogue_paths({"train": [pending]}, "train", root)

    def test_empty_provenance_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "non-empty provenance"):
            validate_corpus_review([])


if ( __name__ == "__main__" ):
    unittest.main()
