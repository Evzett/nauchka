"""Model 3 — 1D-ResCNN / Spectral Decoder (СТАРТОВАЯ ВЕРСИЯ, развивает Участник 4).

17 геометрий -> ResMLP -> (C, L0) -> n_up × [Upsample×2 + multi-scale ResBlock1d + SE]
-> Conv1d -> (B, 2001, 6) + y_mean. L0 · 2^n_up >= 2001, лишнее обрезается.
Что крутить: каналы, ядра multi-scale, число блоков на стадию, вес lam_df в лоссе.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .common import MeanResidual, ResMLP


class SE1d(nn.Module):
    """Channel attention (squeeze-excitation)."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(ch, ch // r, 1), nn.SiLU(),
                                 nn.Conv1d(ch // r, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x)


class MultiScaleResBlock1d(nn.Module):
    def __init__(self, ch: int, kernels=(3, 7, 15)):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.branches = nn.ModuleList([nn.Conv1d(ch, ch, k, padding=k // 2) for k in kernels])
        self.mix = nn.Conv1d(ch * len(kernels), ch, 1)
        self.se = SE1d(ch)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.act(self.norm(x))
        h = self.mix(torch.cat([b(h) for b in self.branches], dim=1))
        return x + self.se(h)


class ResCNN1D(MeanResidual, nn.Module):
    def __init__(self, in_dim: int, n_freq: int, n_ch: int = 6, channels: int = 96, n_up: int = 5,
                 blocks_per_stage: int = 1, width: int = 512, kernels=(3, 7, 15), **_):
        nn.Module.__init__(self)
        self.n_freq, self.n_ch, self.channels = n_freq, n_ch, channels
        self.l0 = math.ceil(n_freq / 2 ** n_up)
        self._init_mean(n_freq, n_ch)
        self.fc = ResMLP(in_dim, channels * self.l0, width, 2, zero_init_out=False)
        stages = []
        for _ in range(n_up):
            stages += [nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
                       nn.Conv1d(channels, channels, 3, padding=1)]
            stages += [MultiScaleResBlock1d(channels, kernels) for _ in range(blocks_per_stage)]
        self.decoder = nn.Sequential(*stages)
        self.head = nn.Conv1d(channels, n_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.fc(x).view(-1, self.channels, self.l0)
        h = self.head(self.decoder(h))[..., :self.n_freq]      # (B, C, F)
        return self.y_mean + h.transpose(1, 2)
