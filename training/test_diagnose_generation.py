import unittest

from diagnose_generation import diagnose


class TinyTokenizer:
    def token_to_id(self, token):
        return {"<|bos|>": 1, "<|eos|>": 2, "<|pad|>": 0,
                "<|unk|>": 3, "<|system|>": 4, "<|user|>": 5,
                "<|assistant|>": 6}.get(token)

    def encode(self, text):
        return [7, 8]

    def decode(self, ids):
        return "token-" + ",".join(map(str, ids))


class TinyModel:
    def __call__(self, input_ids):
        import torch
        logits = torch.zeros((1, input_ids.shape[1], 10))
        logits[0, -1, 2] = 5.0
        logits[0, -1, 9] = 4.0
        return logits


class DiagnosticTests(unittest.TestCase):
    def test_reports_eos_probability_rank_and_competing_tokens(self):
        import torch
        from types import SimpleNamespace
        report = diagnose(TinyModel(), TinyTokenizer(),
                          SimpleNamespace(context_length=8),
                          "test prompt", torch.device("cpu"))
        self.assertEqual(report["eos"]["raw_rank"], 1)
        self.assertGreater(report["eos"]["raw_probability"], 0.0)
        self.assertEqual(report["top_raw_tokens"][0]["id"], 2)
        self.assertEqual(report["top_eligible_tokens"][0]["id"], 2)
        self.assertFalse(report["prompt_was_truncated"])

    def test_reports_prompt_truncation(self):
        import torch
        from types import SimpleNamespace
        report = diagnose(TinyModel(), TinyTokenizer(),
                          SimpleNamespace(context_length=2),
                          "test prompt", torch.device("cpu"))
        self.assertTrue(report["prompt_was_truncated"])
        self.assertEqual(report["prompt_tokens_used"], 2)


if __name__ == "__main__":
    unittest.main()
