"""Two-process CPU/Gloo smoke test for NOVA's DDP training path.

Run with:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 training/distributed_smoke.py
"""
from __future__ import annotations

import json

import torch
import torch.distributed as dist
from torch import nn

from distributed_support import (
    initialize_distributed, wrap_distributed_model, unwrap_model,
    barrier, cleanup_distributed,
)


def main() -> None:
    context = initialize_distributed("cpu")
    try:
        if not context.is_distributed:
            raise RuntimeError("Launch this smoke test with at least two torchrun workers.")
        torch.manual_seed(17)
        model = wrap_distributed_model(nn.Linear(4, 2, bias=False), context)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        features = torch.full((3, 4), float(context.rank + 1))
        optimizer.zero_grad(set_to_none=True)
        loss = model(features).square().mean()
        loss.backward()

        local_gradient = unwrap_model(model).weight.grad.detach().clone()
        gathered = [torch.zeros_like(local_gradient) for _ in range(context.world_size)]
        dist.all_gather(gathered, local_gradient)
        if any(not torch.allclose(gathered[0], item, atol=1e-7) for item in gathered[1:]):
            raise AssertionError("DDP did not synchronize gradients across workers.")

        optimizer.step()
        barrier(context)
        if context.is_main_process:
            print(json.dumps({
                "status": "passed",
                "backend": dist.get_backend(),
                "world_size": context.world_size,
                "gradient_sync": "passed",
                "optimizer_step": "passed",
            }), flush=True)
    finally:
        cleanup_distributed(context)


if __name__ == "__main__":
    main()
