"""Model 4 — Neuro-TF: полюсно-вычетная передаточная функция + лёгкий residual
(СТАРТОВАЯ ВЕРСИЯ, развивает Участник 5).

H_c(s) = Σ_m R_cm(x) / (s - p_m(x)) + D_c(x),  s = j·f_norm,  c ∈ {S11, S21, S22}
Полюсы общие для всех трёх откликов (одна физическая система):
p_m = -σ_m + j·ω_m, σ_m = softplus(·) > 0 -> устойчивость по построению.
Начальные ω_m равномерно покрывают полосу [-1.1, 1.1], σ ~ 0.02.
Residual: низкоранговая поправка (r мод × learnable базис), стартует с нуля.
Что крутить: n_poles (≥ 12 по порядку фильтра; +запас на внеполосные), инициализацию σ,
вес lam_pass, порядок «сначала только TF, потом включить residual».
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .common import ResMLP


class NeuroTF(nn.Module):
    def __init__(self, in_dim: int, f_norm, n_ch: int = 6, n_poles: int = 24, width: int = 256,
                 depth: int = 4, residual_rank: int = 16, sigma0: float = 0.02, **_):
        super().__init__()
        assert n_ch == 6
        self.m = n_poles
        f = torch.as_tensor(np.asarray(f_norm), dtype=torch.float32)
        self.register_buffer('f', f)
        n_freq = len(f)
        # базовые полюсы (обучаемые) + поправки от геометрии
        self.omega0 = nn.Parameter(torch.linspace(-1.1, 1.1, n_poles))
        self.sigma0_raw = nn.Parameter(torch.full((n_poles,), float(np.log(np.expm1(sigma0)))))
        n_out = 2 * n_poles + 3 * n_poles * 2 + 3 * 2       # δω, δσ, Re/Im вычетов, Re/Im D
        self.head = ResMLP(in_dim, n_out, width, depth, zero_init_out=False)
        with torch.no_grad():                                 # малые стартовые вычеты и поправки
            self.head.out.weight.mul_(1e-2)
            self.head.out.bias.zero_()
        self.residual_rank = residual_rank
        if residual_rank:
            self.res_coef = ResMLP(in_dim, residual_rank, 128, 2)
            self.res_basis = nn.Parameter(torch.zeros(residual_rank, n_freq * n_ch))
        self.n_freq = n_freq

    def poles(self, x):
        out = self.head(x)
        m = self.m
        d_omega, d_sigma = out[:, :m], out[:, m:2 * m]
        sigma = F.softplus(self.sigma0_raw + d_sigma) + 1e-4
        omega = self.omega0 + 0.1 * d_omega
        return torch.complex(-sigma, omega), out[:, 2 * m:]

    def forward(self, x):
        b = x.shape[0]
        p, rest = self.poles(x)                                   # (B, M) complex
        r = rest[:, :6 * self.m].view(b, 3, self.m, 2)
        res = torch.complex(r[..., 0], r[..., 1])                 # (B, 3, M)
        dd = rest[:, 6 * self.m:].view(b, 3, 2)
        d = torch.complex(dd[..., 0], dd[..., 1])                 # (B, 3)
        s = torch.complex(torch.zeros_like(self.f), self.f)      # (F,)
        inv = 1.0 / (s[None, None, :] - p[:, :, None])            # (B, M, F)
        h = torch.einsum('bcm,bmf->bfc', res, inv) + d[:, None, :]  # (B, F, 3)
        y = torch.stack([h.real, h.imag], dim=-1).reshape(b, self.n_freq, 6)
        if self.residual_rank:
            y = y + (self.res_coef(x) @ self.res_basis).view(b, self.n_freq, 6)
        return y
