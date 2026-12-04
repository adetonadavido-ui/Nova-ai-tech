import unittest
import numpy as np
import torch
from torch import nn

from pretrain_from_scratch import evaluate


class ConstantModel(nn.Module):
    def __init__(self, vocab_size=7):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, token_ids):
        return torch.zeros(
            token_ids.shape[0], token_ids.shape[1], self.vocab_size,
            device=token_ids.device,
        )


class DeterministicEvaluationTests(unittest.TestCase):
    def test_validation_is_independent_of_numpy_rng(self):
        data = np.arange(97, dtype=np.uint32) % 7
        model = ConstantModel().train()
        np.random.seed(1)
        first = evaluate(model, data, batch_size=3, context=8, device=torch.device("cpu"))
        np.random.seed(9876)
        second = evaluate(model, data, batch_size=5, context=8, device=torch.device("cpu"))
        self.assertAlmostEqual(first, second, delta=2e-7)

    def test_evaluation_restores_model_training_state(self):
        data = np.arange(97, dtype=np.uint32) % 7
        model = ConstantModel().train()
        evaluate(model, data, batch_size=4, context=8, device=torch.device("cpu"))
        self.assertTrue(model.training)
        model.eval()
        evaluate(model, data, batch_size=4, context=8, device=torch.device("cpu"))
        self.assertFalse(model.training)

    def test_too_short_validation_stream_fails_clearly(self):
        model = ConstantModel()
        with self.assertRaisesRegex(ValueError, "too short"):
            evaluate(model, np.arange(5, dtype=np.uint32), 2, 8, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
