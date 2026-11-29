"""NOVA's independently implemented decoder-only Transformer.

The model is randomly initialized. It uses standard PyTorch tensor operations
and scaled-dot-product attention, but owns its decoder block, attention, MLP,
residual, normalization, positional embedding, and weight-tying implementation.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class NOVATransformerConfig:
    def __init__(
        self,
        vocab_size: int,
        context_length: int = 512,
        width: int = 384,
        layers: int = 6,
        heads: int = 6,
        dropout: float = 0.1,
    ):
        if min(vocab_size, context_length, width, layers, heads) < 1:
            raise ValueError("vocab_size, context_length, width, layers and heads must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.width = width
        self.layers = layers
        self.heads = heads
        self.dropout = dropout

    def to_dict(self):
        return dict(vars(self))


class NOVACausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with fused PyTorch SDPA kernels."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.dropout_probability = dropout
        self.qkv = nn.Linear(width, 3 * width, bias=True)
        self.proj = nn.Linear(width, width, bias=True)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, width = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.heads, self.head_dim
            ).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout_probability if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, width
        )
        return self.residual_dropout(self.proj(attended))


class NOVAMLP(nn.Module):
    """Position-wise feed-forward network used by each NOVA decoder block."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(4 * width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.activation(self.fc1(hidden))))


class NOVADecoderBlock(nn.Module):
    """Pre-normalized residual decoder block."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = NOVACausalSelfAttention(width, heads, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = NOVAMLP(width, dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.norm1(hidden))
        hidden = hidden + self.mlp(self.norm2(hidden))
        return hidden


class NOVATransformer(nn.Module):
    """NOVA decoder-only language model with tied input/output embeddings."""

    def __init__(self, config: NOVATransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            NOVADecoderBlock(config.width, config.heads, config.dropout)
            for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Tie only after initialization so the shared matrix is initialized once.
        self.output.weight = self.token_embedding.weight

        # Scale residual projections to keep deep-network residual variance bounded.
        residual_scale = 1.0 / math.sqrt(2.0 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.proj.weight, mean=0.0, std=0.02 * residual_scale)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=0.02 * residual_scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, length = token_ids.shape
        if length < 1:
            raise ValueError("Input sequence must not be empty")
        if length > self.config.context_length:
            raise ValueError("Input exceeds configured context length")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.embedding_dropout(
            self.token_embedding(token_ids)
            + self.position_embedding(positions)[None, :, :]
        )
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.norm(hidden))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
