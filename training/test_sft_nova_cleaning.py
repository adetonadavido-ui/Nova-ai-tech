import tempfile
import unittest
from pathlib import Path

from sft_nova import read_pairs


class SFTCorpusCleaningTests(unittest.TestCase):
    def test_final_dialogue_answer_excludes_admin_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogue.md"
            path.write_text(
                "<|user|>\nWhat does a function do?\n"
                "<|assistant|>\nA function is reusable code that performs a task.\n\n"
                "**Domain:** Computer science\n"
                "**Dataset ID:** dialogue-computing-03-v1\n"
                "**Review status:** Pending independent human review\n",
                encoding="utf-8",
            )
            pairs = read_pairs([path])
            self.assertEqual(len(pairs), 1)
            self.assertIn("reusable code", pairs[0]["answer"])
            self.assertNotIn("Dataset ID", pairs[0]["answer"])
            self.assertNotIn("Pending independent human review", pairs[0]["answer"])


if __name__ == "__main__":
    unittest.main()
