import os
import unittest
from unittest.mock import patch

import torch

from distributed_support import (
    DistributedContext, cleanup_distributed, initialize_distributed,
    rank_seed, unwrap_model, wrap_distributed_model,
)


class DistributedSupportTests(unittest.TestCase):
    def test_single_process_cpu_context(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}, clear=False):
            context = initialize_distributed("cpu")
        self.assertEqual(context.world_size, 1)
        self.assertEqual(context.device.type, "cpu")
        self.assertTrue(context.is_main_process)
        self.assertFalse(context.is_distributed)

    def test_rank_seed_is_stable_and_distinct(self):
        first = DistributedContext(0, 2, 0, torch.device("cpu"))
        second = DistributedContext(1, 2, 1, torch.device("cpu"))
        self.assertEqual(rank_seed(42, first), 42)
        self.assertEqual(rank_seed(42, second), 1_000_045)

    def test_unwrap_plain_model(self):
        model = torch.nn.Linear(2, 2)
        self.assertIs(unwrap_model(model), model)

    def test_wrap_single_process_is_noop(self):
        model = torch.nn.Linear(2, 2)
        context = DistributedContext(0, 1, 0, torch.device("cpu"))
        self.assertIs(wrap_distributed_model(model, context), model)

    def test_invalid_environment_rejected(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "2", "LOCAL_RANK": "0"}, clear=False):
            with self.assertRaises(ValueError):
                initialize_distributed("cpu")

    def test_cleanup_does_not_destroy_unowned_group(self):
        context = DistributedContext(0, 1, 0, torch.device("cpu"), False)
        cleanup_distributed(context)
        self.assertFalse(context.owns_process_group)


if __name__ == "__main__":
    unittest.main()
