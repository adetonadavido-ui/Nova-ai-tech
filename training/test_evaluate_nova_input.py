import unittest

from evaluate_nova import validate_evaluation_item


def valid_item():
    return {
        "id": "case-001",
        "category": "mathematics",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "reference_answer": "4",
        "expected_contains": ["4"],
        "consent": True,
        "review_status": "approved",
        "human_review": {"reviewer": "Reviewer A", "reviewed_at": "2026-11-28"},
    }


class EvaluationInputTests(unittest.TestCase):
    def test_accepts_fully_reviewed_prompt(self):
        seen = set()
        item_id, messages, expected = validate_evaluation_item(valid_item(), 1, seen)
        self.assertEqual(item_id, "case-001")
        self.assertEqual(len(messages), 1)
        self.assertEqual(expected, ["4"])
        self.assertIn(item_id, seen)

    def test_accepts_dataset_validator_review_date_field(self):
        item = valid_item()
        item["human_review"] = {"reviewer": "Reviewer A", "date": "2026-11-28"}
        item_id, _, _ = validate_evaluation_item(item, 1, set())
        self.assertEqual(item_id, "case-001")

    def test_rejects_approved_flag_without_human_review_record(self):
        item = valid_item()
        del item["human_review"]
        with self.assertRaisesRegex(ValueError, "human_review.reviewer"):
            validate_evaluation_item(item, 1, set())

    def test_rejects_invalid_review_date(self):
        item = valid_item()
        item["human_review"]["reviewed_at"] = "20261128"
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            validate_evaluation_item(item, 1, set())

    def test_rejects_assistant_answer_in_prompt(self):
        item = valid_item()
        item["messages"].append({"role": "assistant", "content": "4"})
        with self.assertRaisesRegex(ValueError, "system/user role"):
            validate_evaluation_item(item, 1, set())

    def test_rejects_malformed_message(self):
        item = valid_item()
        item["messages"] = ["not an object"]
        with self.assertRaisesRegex(ValueError, "system/user role"):
            validate_evaluation_item(item, 1, set())

    def test_rejects_invalid_expected_terms(self):
        item = valid_item()
        item["expected_contains"] = ["4", None]
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            validate_evaluation_item(item, 1, set())

    def test_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Invalid/duplicate"):
            validate_evaluation_item(valid_item(), 1, {"case-001"})

    def test_rejects_unapproved_rows(self):
        item = valid_item()
        item["review_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "consent=true"):
            validate_evaluation_item(item, 1, set())


    def test_accepts_and_preserves_optional_reasoning_rubric_in_input(self):
        item = valid_item()
        item["reasoning_rubric"] = {
            "required_steps": ["add 7", "divide by 4"],
            "final_answer_contains": ["x = 7"],
        }
        item_id, _, _ = validate_evaluation_item(item, 1, set())
        self.assertEqual(item_id, "case-001")

    def test_rejects_malformed_reasoning_rubric(self):
        item = valid_item()
        item["reasoning_rubric"] = {
            "required_steps": [],
            "final_answer_contains": ["answer"],
        }
        with self.assertRaisesRegex(ValueError, "reasoning_rubric.required_steps"):
            validate_evaluation_item(item, 1, set())


if __name__ == "__main__":
    unittest.main()
