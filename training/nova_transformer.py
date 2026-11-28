"""Small decoder-only Transformer for NOVA from-scratch research runs."""
from __future__ import annotations
import torch
from torch import nn

class NOVATransformerConfig:
    def __init__(self, vocab_size: int, context_length: int = 512, width: int = 384,
                 layers: int = 6, heads: int = 6, dropout: float = 0.1):
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.vocab_size, self.context_length = vocab_size, context_length
        self.width, self.layers, self.heads, self.dropout = width, layers, heads, dropout
    def to_dict(self):
        return dict(vars(self))

class NOVATransformer(nn.Module):
    def __init__(self, config: NOVATransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.width, nhead=config.heads,
                dim_feedforward=config.width * 4, dropout=config.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
    def forward(self, token_ids):
        _, length = token_ids.shape
        if length > self.config.context_length:
            raise ValueError("Input exceeds configured context length")
        positions = torch.arange(length, device=token_ids.device)
        x = self.dropout(self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :])
        mask = torch.triu(torch.ones(length, length, device=token_ids.device, dtype=torch.bool), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=mask, is_causal=True)
        return self.output(self.norm(x))
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
