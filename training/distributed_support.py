"""NOVA distributed-training primitives for torchrun-launched experiments.

This module does not launch cloud resources. It only joins a process group
when torchrun has supplied WORLD_SIZE/RANK/LOCAL_RANK environment variables.
The current single-process trainer is not automatically converted to DDP by
importing this module; callers must wrap the model and coordinate checkpoint
writes explicitly.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    owns_process_group: bool = False

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def initialize_distributed(device_preference: str = "auto") -> DistributedContext:
    """Join torchrun's process group, or return a normal single-process context."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("Invalid WORLD_SIZE, RANK, or LOCAL_RANK environment.")

    if world_size == 1:
        if device_preference == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        elif device_preference == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("MPS was requested but is unavailable.")
            device = torch.device("mps")
        elif device_preference == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        elif device_preference == "cpu":
            device = torch.device("cpu")
        else:
            raise RuntimeError(f"Unsupported device preference: {device_preference}")
        return DistributedContext(0, 1, 0, device, False)

    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include torch.distributed.")
    if dist.is_initialized():
        raise RuntimeError("A torch.distributed process group is already initialized.")

    if torch.cuda.is_available() and device_preference in ("auto", "cuda"):
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError("LOCAL_RANK exceeds the number of visible CUDA devices.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    elif device_preference in ("auto", "cpu"):
        device = torch.device("cpu")
        backend = "gloo"
    else:
        raise RuntimeError("Distributed NOVA currently supports CUDA/NCCL or CPU/Gloo; MPS DDP is not enabled.")

    dist.init_process_group(backend=backend, init_method="env://")
    return DistributedContext(rank, world_size, local_rank, device, True)


def wrap_distributed_model(model: torch.nn.Module, context: DistributedContext) -> torch.nn.Module:
    if not context.is_distributed:
        return model
    if not dist.is_initialized():
        raise RuntimeError("Initialize the distributed process group before wrapping the model.")
    if context.device.type == "cuda":
        return DistributedDataParallel(
            model, device_ids=[context.local_rank], output_device=context.local_rank
        )
    return DistributedDataParallel(model)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def rank_seed(seed: int, context: DistributedContext) -> int:
    """Give each worker a deterministic but distinct random stream."""
    return int(seed) + int(context.rank) * 1_000_003


def barrier(context: DistributedContext) -> None:
    if context.is_distributed and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(context: DistributedContext) -> None:
    if context.owns_process_group and dist.is_initialized():
        dist.destroy_process_group()
        context.owns_process_group = False
