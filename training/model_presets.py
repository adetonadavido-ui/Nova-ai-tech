"""Named NOVA-Scratch architecture presets and transparent sizing estimates.

The large preset describes an approximately 1.3B-parameter randomly
initialised decoder-only Transformer. Defining it does not allocate weights
or imply that the current project has enough compute/data to train it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nova_transformer import NOVATransformerConfig


@dataclass(frozen=True)
class ModelPreset:
    name: str
    description: str
    vocab_size: int
    context_length: int
    width: int
    layers: int
    heads: int
    dropout: float = 0.1

    def config(self) -> NOVATransformerConfig:
        return NOVATransformerConfig(
            vocab_size=self.vocab_size,
            context_length=self.context_length,
            width=self.width,
            layers=self.layers,
            heads=self.heads,
            dropout=self.dropout,
        )


PRESETS: dict[str, ModelPreset] = {
    "tiny": ModelPreset("tiny", "CPU smoke tests only", 2000, 128, 128, 4, 4),
    "small": ModelPreset("small", "Small research baseline", 12000, 512, 384, 6, 6),
    "medium": ModelPreset("medium", "Multi-GPU research target", 32000, 2048, 1024, 16, 16),
    "large": ModelPreset("large", "Approximately 1.3B parameter research target", 32000, 2048, 2048, 24, 16),
}


def get_preset(name: str) -> ModelPreset:
    try:
        return PRESETS[name.strip().lower()]
    except (KeyError, AttributeError) as exc:
        raise ValueError(f"Unknown NOVA preset {name!r}; choose one of: {', '.join(PRESETS)}") from exc


def estimate_parameter_count(preset: ModelPreset) -> int:
    """Exact count for the current tied-embedding TransformerEncoderLayer design."""
    v, c, w, layers = (
        preset.vocab_size, preset.context_length, preset.width, preset.layers
    )
    # Token + learned position embeddings; tied output head adds no parameters.
    embeddings = v * w + c * w
    # MHA (4*w*w + 4*w), two FFN projections (8*w*w + 5*w),
    # and two block layer norms (4*w).
    block_parameters = 12 * w * w + 13 * w
    final_norm = 2 * w
    return embeddings + layers * block_parameters + final_norm


def estimate_training_memory(preset: ModelPreset, *, bytes_per_parameter: int = 16) -> dict[str, Any]:
    """Return a lower-bound model/optimizer memory estimate, not peak VRAM.

    The default 16 bytes/parameter approximates FP32 parameters + gradients +
    two FP32 Adam moments. Activations, temporary attention buffers, allocator
    overhead, data, and communication buffers are excluded.
    """
    if bytes_per_parameter <= 0:
        raise ValueError("bytes_per_parameter must be positive")
    parameters = estimate_parameter_count(preset)
    required = parameters * bytes_per_parameter
    gib = 1024 ** 3
    return {
        "parameters": parameters,
        "bytes_per_parameter": bytes_per_parameter,
        "model_and_optimizer_lower_bound_bytes": required,
        "model_and_optimizer_lower_bound_gib": round(required / gib, 2),
        "excludes": [
            "activations and attention workspaces",
            "CUDA allocator and framework overhead",
            "distributed communication buffers",
            "checkpoint and dataset storage",
        ],
        "warning": "This is not a device-fit guarantee; real peak memory is higher.",
    }


def preset_summary(name: str) -> dict[str, Any]:
    preset = get_preset(name)
    return {
        "name": preset.name,
        "description": preset.description,
        "config": preset.config().to_dict(),
        **estimate_training_memory(preset),
    }
