import json
import tempfile
import unittest
from pathlib import Path

from prepare_sft_dataset import validate_splits


class DatasetValidationTests(unittest.TestCase):
    def record(self, eid, role_answer=True, prompt="Explain gravity.", difficulty="introductory", answer="Gravity attracts masses."):
        messages = [{"role": "user", "content": prompt}]
        if role_answer:
            messages.append({"role": "assistant", "content": answer})
        row = {
            "id": eid, "category": "physics", "source": "Original test fixture", "license": "Project-authored",
            "consent": True, "review_status": "approved",
            "human_review": {"reviewer": "Reviewer A", "date": "2026-11-28"},
            "difficulty": difficulty, "skill_tags": ["physics"], "messages": messages,
        }
        if not role_answer:
            row["expected_contains"] = ["gravity"]
        return row

    def run_validation(self, train, valid, test):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {}
            for name, rows in (("train", train), ("validation", valid), ("test", test)):
                path = root / f"{name}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                paths[name] = path
            return validate_splits(paths)

    def test_validates_and_reports_skill_difficulty_coverage(self):
        result = self.run_validation(
            [self.record("tr1")], [self.record("va1", prompt="Explain inertia.")],
            [self.record("te1", False, prompt="What is gravity?")],
        )
        self.assertEqual(result["schema_version"], "2.1")
        self.assertEqual(result["training_skill_coverage"]["physics"], 2)
        self.assertEqual(result["training_difficulty_coverage"]["introductory"], 2)
        self.assertEqual(result["training_skill_difficulty_coverage"]["physics"]["introductory"], 2)

    def test_rejects_identical_normalized_prompt_across_splits(self):
        with self.assertRaisesRegex(ValueError, "prompt leakage"):
            self.run_validation(
                [self.record("tr1", prompt="Explain gravity!")],
                [self.record("va1", prompt="EXPLAIN gravity")],
                [self.record("te1", False, prompt="What is inertia?")],
            )

    def test_rejects_invalid_calendar_date(self):
        row = self.record("tr1")
        row["human_review"]["date"] = "2026-13-44"
        with self.assertRaisesRegex(ValueError, "valid ISO date"):
            self.run_validation([row], [self.record("va1", prompt="Explain inertia.")],
                                [self.record("te1", False, prompt="What is gravity?")])

    def test_rejects_unapproved_record(self):
        row = self.record("tr1")
        row["review_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "not approved"):
            self.run_validation([row], [self.record("va1", prompt="Explain inertia.")],
                                [self.record("te1", False, prompt="What is gravity?")])

    def test_rejects_train_without_assistant_target(self):
        row = self.record("tr1", role_answer=False)
        with self.assertRaisesRegex(ValueError, "require assistant targets"):
            self.run_validation([row], [self.record("va1", prompt="Explain inertia.")],
                                [self.record("te1", False, prompt="What is gravity?")])

    def test_rejects_unknown_difficulty(self):
        with self.assertRaisesRegex(ValueError, "difficulty"):
            self.run_validation([self.record("tr1", difficulty="expert")],
                                [self.record("va1", prompt="Explain inertia.")],
                                [self.record("te1", False, prompt="What is gravity?")])

    def test_flags_near_duplicate_prompts_for_human_review(self):
        result = self.run_validation(
            [self.record("tr1", prompt="Explain the basic principles of gravity.")],
            [self.record("va1", prompt="Explain the basic principles of gravity clearly.")],
            [self.record("te1", False, prompt="What is inertia?")],
        )
        self.assertTrue(result["near_duplicate_prompt_candidates"])
        self.assertEqual(result["near_duplicate_prompt_candidates"][0]["review_status"],
                         "pending_human_review")

    def test_flags_identical_answers_across_splits(self):
        result = self.run_validation(
            [self.record("tr1", answer="It is a force.")],
            [self.record("va1", prompt="Explain inertia.", answer="It is a force.")],
            [self.record("te1", False, prompt="What is gravity?")],
        )
        self.assertEqual(len(result["identical_answer_overlap_warnings"]), 1)


if __name__ == "__main__":
    unittest.main()
