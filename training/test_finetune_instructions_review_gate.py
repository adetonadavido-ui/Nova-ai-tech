import json
import tempfile
import unittest
from pathlib import Path

from finetune_instructions import load_examples


class FakeTokenizer:
    def token_to_id(self, token):
        return {"<|bos|>": 1, "<|eos|>": 2}.get(token)

    def encode(self, text):
        return [10 + (len(text) % 5), 20 + (len(text) % 5)]


def valid_record():
    return {
        "id": "sft-001",
        "messages": [
            {"role": "user", "content": "Explain gravity."},
            {"role": "assistant", "content": "Gravity attracts masses."},
        ],
        "source": "Original NOVA example",
        "license": "Project-authored",
        "consent": True,
        "review_status": "approved",
        "human_review": {"reviewer": "Reviewer A", "date": "2026-11-28"},
    }


class InstructionSFTReviewGateTests(unittest.TestCase):
    def load_row(self, row):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            return load_examples(path, FakeTokenizer(), context=64)

    def test_requires_auditable_human_review(self):
        examples, ids = self.load_row(valid_record())
        self.assertEqual(ids, {"sft-001"})
        self.assertEqual(len(examples), 1)
        tokens, labels, _ = examples[0]
        self.assertTrue((labels == -100).any().item())
        self.assertTrue((labels != -100).any().item())

    def test_rejects_approved_flag_without_reviewer_record(self):
        row = valid_record()
        row.pop("human_review")
        with self.assertRaisesRegex(ValueError, "human_review.reviewer"):
            self.load_row(row)

    def test_rejects_invalid_human_review_date(self):
        row = valid_record()
        row["human_review"]["date"] = "2026-13-40"
        with self.assertRaisesRegex(ValueError, "valid ISO date"):
            self.load_row(row)


if __name__ == "__main__":
    unittest.main()
