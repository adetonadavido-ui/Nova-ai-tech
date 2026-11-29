import unittest

import torch

from nova_transformer import NOVATransformer, NOVATransformerConfig
from model_presets import get_preset, estimate_parameter_count


class NOVATransformerArchitectureTests(unittest.TestCase):
    def test_decoder_returns_batch_sequence_vocabulary_logits(self):
        config = NOVATransformerConfig(
            vocab_size=37, context_length=16, width=16, layers=2, heads=4, dropout=0.0
        )
        model = NOVATransformer(config)
        logits = model(torch.randint(0, 37, (2, 9)))
        self.assertEqual(tuple(logits.shape), (2, 9, 37))

    def test_causal_attention_does_not_leak_future_tokens(self):
        torch.manual_seed(7)
        model = NOVATransformer(NOVATransformerConfig(
            vocab_size=31, context_length=12, width=16, layers=2, heads=4, dropout=0.0
        )).eval()
        first = torch.tensor([[1, 2, 3, 4, 5]])
        changed_future = torch.tensor([[1, 20, 21, 22, 23]])
        with torch.no_grad():
            first_logits = model(first)
            changed_logits = model(changed_future)
        self.assertTrue(torch.allclose(first_logits[:, :1], changed_logits[:, :1], atol=1e-6))

    def test_input_and_output_embeddings_are_tied(self):
        model = NOVATransformer(NOVATransformerConfig(
            vocab_size=29, context_length=8, width=16, layers=1, heads=4, dropout=0.0
        ))
        self.assertIs(model.output.weight, model.token_embedding.weight)

    def test_backward_produces_finite_gradients(self):
        model = NOVATransformer(NOVATransformerConfig(
            vocab_size=41, context_length=12, width=16, layers=2, heads=4, dropout=0.1
        ))
        logits = model(torch.randint(0, 41, (2, 8)))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 41), torch.randint(0, 41, (16,)))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.blocks[0].attention.qkv.weight.grad)
        self.assertTrue(torch.isfinite(model.blocks[0].attention.qkv.weight.grad).all())

    def test_parameter_estimate_matches_large_preset_model_formula(self):
        preset = get_preset("tiny")
        model = NOVATransformer(preset.config())
        self.assertEqual(model.parameter_count(), estimate_parameter_count(preset))

    def test_invalid_configurations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            NOVATransformerConfig(vocab_size=0)
        with self.assertRaisesRegex(ValueError, "divisible"):
            NOVATransformerConfig(vocab_size=20, width=15, heads=4)
        with self.assertRaisesRegex(ValueError, "dropout"):
            NOVATransformerConfig(vocab_size=20, dropout=1.0)

    def test_invalid_input_rank_and_context_are_rejected(self):
        model = NOVATransformer(NOVATransformerConfig(
            vocab_size=20, context_length=4, width=8, layers=1, heads=2, dropout=0.0
        ))
        with self.assertRaisesRegex(ValueError, "shape"):
            model(torch.ones(4, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "context"):
            model(torch.ones((1, 5), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
