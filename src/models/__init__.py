"""Реестр моделей. Единый контракт: model(x_feat float32 (B, D)) -> (B, 2001, 6)."""
from __future__ import annotations

from .cnn1d import ResCNN1D
from .coupling_matrix import CouplingMatrixSurrogate
from .deeponet import FourierDeepONet
from .neuro_tf import NeuroTF
from .svd_resmlp import SVDRegressor, SVDResMLP

TORCH_MODELS = ('svd_resmlp', 'deeponet', 'cnn1d', 'neuro_tf', 'cm_residual')
SKLEARN_MODELS = ('svd_ridge', 'svd_gp')
MODEL_NAMES = TORCH_MODELS + SKLEARN_MODELS
PHYS_ONLY = ('cm_residual',)        # модели, которые учатся только в физических каналах


def build_model(name: str, in_dim: int, f_norm, n_freq: int, cfg: dict):
    """cfg — словарь гиперпараметров (из CLI train.py); лишние ключи игнорируются."""
    kw = {k: v for k, v in cfg.items() if v is not None}
    if name == 'svd_resmlp':
        return SVDResMLP(in_dim, n_freq, **kw)
    if name == 'deeponet':
        return FourierDeepONet(in_dim, f_norm, **kw)
    if name == 'cnn1d':
        return ResCNN1D(in_dim, n_freq, **kw)
    if name == 'neuro_tf':
        return NeuroTF(in_dim, f_norm, **kw)
    if name == 'cm_residual':
        return CouplingMatrixSurrogate(in_dim, f_norm, **kw)
    if name == 'svd_ridge':
        return SVDRegressor('ridge', **kw)
    if name == 'svd_gp':
        return SVDRegressor('gp', **kw)
    raise ValueError(f'Неизвестная модель {name}; есть: {MODEL_NAMES}')
