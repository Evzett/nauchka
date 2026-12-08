"""Model 2 — Fourier-DeepONet (Branch–Trunk).

Branch (ResMLP) кодирует геометрию в коэффициенты (6 каналов × p).
Trunk кодирует нормированную частоту f ∈ [-1, 1] через Fourier Features
(random gaussian или детерминированные синусоиды с геометрической шкалой)
— против spectral bias на узких резонансах.
y(x, f)_c = <branch_c(x), trunk(f)> / sqrt(p) + y_mean(f, c)
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .common import ACTS, MeanResidual, ResBlock, ResMLP


class FourierFeatures(nn.Module):
    """f (F, 1) -> [f, sin(π b f), cos(π b f)].

    kind='random'     : b ~ N(0, sigma²), n_features штук (Tancik et al.);
    kind='sinusoidal' : b = геометрическая шкала 1 … max_freq (число полупериодов на полосе).
    Масштаб sigma / max_freq — главный гиперпараметр Участника 3: в полосе ~2001 точка,
    резонансы шириной в десятки точек -> нужны частоты до ~100–300.
    """

    def __init__(self, n_features: int = 128, sigma: float = 32.0, kind: str = 'random',
                 max_freq: float = 256.0, learnable: bool = False, seed: int = 0):
        super().__init__()
        if kind == 'random':
            g = torch.Generator().manual_seed(seed)
            b = torch.randn(n_features, generator=g) * sigma
        elif kind == 'sinusoidal':
            b = torch.logspace(0, math.log10(max_freq), n_features)
        else:
            raise ValueError(kind)
        if learnable:
            self.b = nn.Parameter(b)
        else:
            self.register_buffer('b', b)
        self.out_dim = 1 + 2 * n_features

    def forward(self, f):
        z = math.pi * f * self.b
        return torch.cat([f, torch.sin(z), torch.cos(z)], dim=-1)


class FourierDeepONet(MeanResidual, nn.Module):
    def __init__(self, in_dim: int, f_norm, n_ch: int = 6, p: int = 128, width: int = 512, depth: int = 6,
                 trunk_width: int = 256, trunk_depth: int = 3, ff_kind: str = 'random', ff_n: int = 128,
                 ff_sigma: float = 32.0, ff_max: float = 256.0, ff_learnable: bool = False,
                 dropout: float = 0.0, act: str = 'silu', **_):
        nn.Module.__init__(self)
        f = torch.as_tensor(np.asarray(f_norm), dtype=torch.float32).view(-1, 1)
        self.register_buffer('f', f)
        self.n_ch, self.p = n_ch, p
        self._init_mean(len(f), n_ch)
        self.branch = ResMLP(in_dim, n_ch * p, width, depth, dropout, act, zero_init_out=False)
        ff = FourierFeatures(ff_n, ff_sigma, ff_kind, ff_max, ff_learnable)
        self.trunk = nn.Sequential(
            ff, nn.Linear(ff.out_dim, trunk_width), ACTS[act](),
            *[ResBlock(trunk_width, 2 * trunk_width, 0.0, act) for _ in range(trunk_depth)],
            nn.LayerNorm(trunk_width), nn.Linear(trunk_width, p),
        )
        self.out_scale = nn.Parameter(torch.tensor(1e-2))  # мягкий старт около y_mean

    def forward(self, x):
        b = self.branch(x).view(-1, self.n_ch, self.p)
        t = self.trunk(self.f)                                   # (F, p) — один раз на батч
        y = torch.einsum('bcp,fp->bfc', b, t) / math.sqrt(self.p)
        return self.y_mean + self.out_scale * y
