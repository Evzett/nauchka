"""Общие блоки: ResMLP и т. п."""
from __future__ import annotations

import torch
from torch import nn

ACTS = {'silu': nn.SiLU, 'gelu': nn.GELU}


class ResBlock(nn.Module):
    """Pre-norm residual: x + Linear(act(Linear(LN(x))))."""

    def __init__(self, dim: int, hidden: int | None = None, dropout: float = 0.0, act: str = 'silu'):
        super().__init__()
        hidden = hidden or 2 * dim
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), ACTS[act](), nn.Dropout(dropout), nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class ResMLP(nn.Module):
    """in -> width -> depth × ResBlock -> LN -> out."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 512, depth: int = 6,
                 dropout: float = 0.0, act: str = 'silu', zero_init_out: bool = True):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.blocks = nn.Sequential(*[ResBlock(width, 2 * width, dropout, act) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, out_dim)
        if zero_init_out:  # старт с «среднего» прогноза — устойчивее на первых шагах
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.norm(self.blocks(self.inp(x))))


class MeanResidual(nn.Module):
    """Миксин: буфер y_mean (F, C) — средний отклик train-фолда, модель учит отклонение."""

    def _init_mean(self, n_freq: int, n_ch: int):
        self.register_buffer('y_mean', torch.zeros(n_freq, n_ch))

    @torch.no_grad()
    def init_from_data(self, y_train: torch.Tensor, **_) -> dict:
        self.y_mean.copy_(y_train.float().mean(0))
        return {}
