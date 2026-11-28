import unittest
from types import SimpleNamespace

import torch

from evaluate_nova import generate


class FakeTokenizer:
    def token_to_id(self, token):
        return {
            "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3,
            "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6,
        }.get(token)

    def encode(self, text):
        return [9]

    def decode(self, ids):
        return "".join("OK" if token_id == 8 else "<control>" for token_id in ids)


class ControlTokenBiasedModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids):
        self.calls += 1
        logits = torch.zeros((1, input_ids.shape[1], 10))
        if self.calls == 1:
            logits[0, -1, 5] = 100.0  # The user control token must be blocked.
            logits[0, -1, 8] = 10.0   # Ordinary text token.
        else:
            logits[0, -1, 2] = 100.0  # EOS remains available.
        return logits


class EvaluatorGenerationTests(unittest.TestCase):
    def test_generation_blocks_structural_tokens_but_allows_eos(self):
        model = ControlTokenBiasedModel()
        answer = generate(
            model=model,
            tokenizer=FakeTokenizer(),
            config=SimpleNamespace(context_length=16),
            messages=[{"role": "user", "content": "hello"}],
            max_new_tokens=8,
            device=torch.device("cpu"),
            min_new_tokens=1,
        )
        self.assertEqual(answer, "OK")
        self.assertEqual(model.calls, 2)


if __name__ == "__main__":
    unittest.main()
