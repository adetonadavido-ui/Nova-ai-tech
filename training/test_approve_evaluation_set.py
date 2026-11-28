import csv
import json
import tempfile
import unittest
from pathlib import Path

from approve_evaluation_set import validate_and_export


class EvaluationApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.draft = self.root / "draft.jsonl"
        self.review = self.root / "review.csv"
        self.output = self.root / "approved-test.jsonl"
        rows = []
        for index in range(10):
            rows.append({
                "id": f"item-{index}",
                "category": "basic",
                "messages": [{"role": "user", "content": f"Question {index}?"}],
                "reference_answer": f"Answer {index}",
                "expected_contains": [f"Answer {index}"],
                "source": "Original NOVA project-authored evaluation draft",
                "license": "Original project content",
                "consent": True,
                "review_status": "pending",
            })
        self.draft.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        self.write_reviews()

    def tearDown(self):
        self.temp.cleanup()

    def write_reviews(self, decision="approved", failed_field=None, notes=""):
        fields = [
            "item_id", "reviewer", "review_date_YYYY-MM-DD",
            "prompt_clear_yes_no", "reference_verified_yes_no",
            "expected_terms_fair_yes_no", "privacy_and_rights_checked_yes_no",
            "safety_checked_yes_no", "corrections_or_notes",
            "decision_pending_approved_rejected",
        ]
        with self.review.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index in range(10):
                row = {
                    "item_id": f"item-{index}",
                    "reviewer": "Human reviewer",
                    "review_date_YYYY-MM-DD": "2026-11-28",
                    "prompt_clear_yes_no": "yes",
                    "reference_verified_yes_no": "yes",
                    "expected_terms_fair_yes_no": "yes",
                    "privacy_and_rights_checked_yes_no": "yes",
                    "safety_checked_yes_no": "yes",
                    "corrections_or_notes": notes,
                    "decision_pending_approved_rejected": decision,
                }
                if failed_field:
                    row[failed_field] = "no"
                writer.writerow(row)

    def test_exports_only_after_all_review_checks_pass(self):
        result = validate_and_export(self.draft, self.review, self.output)
        self.assertEqual(result["examples"], 10)
        self.assertEqual(result["reviewer_count"], 1)
        self.assertEqual(result["source_draft_sha256"], __import__("hashlib").sha256(self.draft.read_bytes()).hexdigest())
        exported = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual([row["id"] for row in exported], [f"item-{i}" for i in range(10)])
        self.assertEqual(len(exported), 10)
        self.assertTrue(all(row["review_status"] == "approved" for row in exported))
        self.assertTrue(all("human_review" in row for row in exported))
        self.assertTrue(self.output.with_suffix(".jsonl.manifest.json").is_file())

    def test_pending_decision_blocks_export(self):
        self.write_reviews(decision="pending")
        with self.assertRaisesRegex(ValueError, "is not approved"):
            validate_and_export(self.draft, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_failed_review_check_blocks_export(self):
        self.write_reviews(failed_field="safety_checked_yes_no")
        with self.assertRaisesRegex(ValueError, "safety_checked_yes_no"):
            validate_and_export(self.draft, self.review, self.output)

    def test_corrections_require_re_review(self):
        self.write_reviews(notes="Fix reference answer")
        with self.assertRaisesRegex(ValueError, "correction notes"):
            validate_and_export(self.draft, self.review, self.output)

    def test_duplicate_review_ids_block_export(self):
        text = self.review.read_text(encoding="utf-8")
        self.review.write_text(text + text.splitlines()[1] + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate review row"):
            validate_and_export(self.draft, self.review, self.output)

    def test_invalid_date_format_blocks_export(self):
        self.write_reviews()
        text = self.review.read_text(encoding="utf-8").replace("2026-11-28", "20261128")
        self.review.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            validate_and_export(self.draft, self.review, self.output)

    def test_existing_output_is_never_overwritten(self):
        self.output.write_text("keep this", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            validate_and_export(self.draft, self.review, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep this")


if __name__ == "__main__":
    unittest.main()
