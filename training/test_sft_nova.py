import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sft_nova import encode_pair, read_pairs


class FakeTokenizer:
    def token_to_id(self, token):
        return {"<|bos|>": 1, "<|eos|>": 2, "<|pad|>": 0}.get(token)

    def encode(self, text):
        return [10, 11, 12]


class AssistantSpanSFTTests(unittest.TestCase):
    def test_read_pairs_extracts_multiple_dialogues(self):
        content = """# Header
<|user|>
Question one?
<|assistant|>
Answer one.

<|user|>
Question two?
<|assistant|>
Answer two.
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogue.md"
            path.write_text(content, encoding="utf-8")
            pairs = read_pairs([path])
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["question"], "Question one?")
        self.assertEqual(pairs[0]["answer"], "Answer one.")

    def test_encode_pair_masks_prompt_and_trains_answer_plus_eos(self):
        encoded = encode_pair(
            {"question": "What is a variable?", "answer": "A named storage location."},
            FakeTokenizer(),
            context_length=16,
        )
        inputs, targets, mask = encoded
        self.assertEqual(inputs.shape[0], 16)
        self.assertEqual(targets.shape[0], 16)
        self.assertEqual(mask.shape[0], 16)
        self.assertEqual(int(mask.sum().item()), 4)
        self.assertEqual(int(targets[mask.bool()][-1].item()), 2)
        self.assertTrue(torch.all(mask[: int(mask.sum().item())] == 1) is False)


if __name__ == "__main__":
    unittest.main()
