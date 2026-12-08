"""Model 1 — SVD (POD) + ResMLP, и SVD + Ridge для разнообразия ансамбля.

POD-базис считается ТОЛЬКО по train-фолду (init_from_data), K мод.
Сеть предсказывает нормированные коэффициенты мод, выход сразу
восстанавливается в частотное пространство (B, 2001, 6) -> лосс по частотам.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import ResMLP


def pod_basis(y_flat: torch.Tensor, k: int):
    """POD через Грам-матрицу (N×N вместо D×D): быстро при N=4800, D=12006.

    Возвращает mean (D,), basis (K, D) с ортонормированными строками, coeffs (N, K),
    долю энергии первых K мод.
    """
    y = y_flat.double()
    mean = y.mean(0)
    yc = y - mean
    gram = yc @ yc.T
    evals, evecs = torch.linalg.eigh(gram)
    evals, evecs = evals.flip(0), evecs.flip(1)
    k = min(k, y.shape[0] - 1)
    s = evals[:k].clamp_min(1e-30).sqrt()
    v = (yc.T @ evecs[:, :k]) / s              # (D, K)
    coeffs = yc @ v                            # (N, K)
    energy = float(evals[:k].sum() / evals.clamp_min(0).sum())
    return mean, v.T.contiguous(), coeffs, energy


class SVDResMLP(nn.Module):
    def __init__(self, in_dim: int, n_freq: int, n_ch: int = 6, K: int = 128, width: int = 512,
                 depth: int = 6, dropout: float = 0.0, act: str = 'silu', **_):
        super().__init__()
        self.n_freq, self.n_ch, self.K = n_freq, n_ch, K
        d = n_freq * n_ch
        self.register_buffer('mean', torch.zeros(d))
        self.register_buffer('basis', torch.zeros(K, d))
        self.register_buffer('coef_scale', torch.ones(K))
        self.net = ResMLP(in_dim, K, width, depth, dropout, act)

    @torch.no_grad()
    def init_from_data(self, y_train: torch.Tensor, **_) -> dict:
        n = y_train.shape[0]
        mean, basis, coeffs, energy = pod_basis(y_train.reshape(n, -1), self.K)
        k = basis.shape[0]
        self.mean.copy_(mean.float())
        self.basis.zero_()
        self.basis[:k].copy_(basis.float())
        self.coef_scale.fill_(0)
        self.coef_scale[:k].copy_(coeffs.std(0).float())
        # Потолок точности базиса: R² проекции train на K мод.
        recon = mean + coeffs @ basis
        yf = y_train.reshape(n, -1).double()
        r2_proj = float(1 - ((recon - yf) ** 2).sum() / ((yf - yf.mean(0)) ** 2).sum())
        return {'pod_energy': energy, 'pod_r2_train_projection': r2_proj, 'K': k}

    def forward(self, x):
        c = self.net(x) * self.coef_scale
        return (self.mean + c @ self.basis).view(-1, self.n_freq, self.n_ch)


class SVDRegressor:
    """SVD + классический регрессор коэффициентов мод (numpy/sklearn, сохраняется joblib).

    kind='ridge' — линейный бейзлайн на признаках poly/full;
    kind='gp'    — гауссовский процесс (Kriging) с ARD-ядром Matern 5/2 на 17 входах:
                   на гладких 17-мерных задачах с ~5000 примерами часто сильнейшая
                   одиночная модель и хороший разнородный член ансамбля.
                   Гиперпараметры ядра подбираются на подвыборке gp_opt_n, затем
                   GP переобучается на всём train-фолде с фиксированным ядром (O(n³), n≈4300 — секунды).
    Признаки для GP берутся только первые 17 (raw), даже если выбран poly/full.
    """

    def __init__(self, kind: str = 'ridge', K: int = 128, alpha: float = 1e-3, gp_opt_n: int = 1500,
                 gp_restarts: int = 2, **_):
        self.kind, self.K, self.alpha, self.gp_opt_n, self.gp_restarts = kind, K, alpha, gp_opt_n, gp_restarts

    def _x(self, feats):
        return feats[:, :17] if self.kind == 'gp' else feats

    def fit(self, feats: np.ndarray, y_train: np.ndarray) -> dict:
        n = y_train.shape[0]
        self.shape = y_train.shape[1:]
        mean, basis, coeffs, energy = pod_basis(torch.from_numpy(np.ascontiguousarray(y_train.reshape(n, -1))), self.K)
        self.mean, self.basis = mean.numpy(), basis.numpy()
        c = coeffs.numpy()
        self.c_std = c.std(0) + 1e-12
        c = c / self.c_std
        x = self._x(feats)
        info = {'pod_energy': energy, 'K': int(self.basis.shape[0])}
        if self.kind == 'ridge':
            from sklearn.linear_model import Ridge
            self.reg = Ridge(alpha=self.alpha).fit(x, c)
        elif self.kind == 'gp':
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
            kern = ConstantKernel(1.0) * Matern(length_scale=np.ones(x.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5) \
                + WhiteKernel(1e-6, (1e-12, 1e-2))
            rng = np.random.default_rng(0)
            sub = rng.choice(len(x), min(self.gp_opt_n, len(x)), replace=False)
            gp = GaussianProcessRegressor(kern, n_restarts_optimizer=self.gp_restarts, random_state=0).fit(x[sub], c[sub])
            self.reg = GaussianProcessRegressor(gp.kernel_, optimizer=None).fit(x, c)
            info['gp_kernel'] = str(gp.kernel_)
        else:
            raise ValueError(self.kind)
        return info

    def predict(self, feats: np.ndarray) -> np.ndarray:
        c = self.reg.predict(self._x(feats)) * self.c_std
        return (self.mean + c @ self.basis).reshape((len(feats),) + tuple(self.shape)).astype(np.float32)
