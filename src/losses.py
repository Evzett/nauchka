"""Составной лосс под метрики кейса и острые резонансы + быстрые torch-метрики.

L = MSE(Re, Im) + λ1·MAE(|S|) + λ2·MSE(Δ_f S) + λ3·Passivity

Все тензоры — в физических каналах (B, F, 6): ReS11, ImS11, ReS21, ImS21, ReS22, ImS22.
Если модель учится в S_sym/S_asym, перед лоссом её выход декодируют (data.decode_target).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-12


def magnitudes(y: torch.Tensor) -> torch.Tensor:
    """|S11|, |S21|, |S22| -> (B, F, 3)."""
    return torch.sqrt(y[..., 0::2] ** 2 + y[..., 1::2] ** 2 + EPS)


def passivity_penalty(y: torch.Tensor) -> torch.Tensor:
    """ReLU(|S11|²+|S21|²-1)² + ReLU(|S22|²+|S21|²-1)², среднее по точкам."""
    p11 = y[..., 0] ** 2 + y[..., 1] ** 2
    p21 = y[..., 2] ** 2 + y[..., 3] ** 2
    p22 = y[..., 4] ** 2 + y[..., 5] ** 2
    return (F.relu(p11 + p21 - 1) ** 2 + F.relu(p22 + p21 - 1) ** 2).mean()


def composite_loss(pred: torch.Tensor, target: torch.Tensor, lam_mag: float = 0.1,
                   lam_df: float = 1.0, lam_pass: float = 0.1) -> tuple[torch.Tensor, dict]:
    """Возвращает (loss, части для логов).

    lam_df штрафует производную по частоте: S[f+1]-S[f]. Против «замыливания»
    узких резонансов. Значения разностей малы, поэтому вес подбирают по логам
    (стартовый диапазон 1–100, задача Участника 4).
    """
    mse = F.mse_loss(pred, target)
    total = mse
    parts = {'mse': mse.detach()}
    if lam_mag:
        mag = (magnitudes(pred) - magnitudes(target)).abs().mean()
        total = total + lam_mag * mag
        parts['mag_mae'] = mag.detach()
    if lam_df:
        df = F.mse_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1])
        total = total + lam_df * df
        parts['df_mse'] = df.detach()
    if lam_pass:
        pas = passivity_penalty(pred)
        total = total + lam_pass * pas
        parts['passivity'] = pas.detach()
    return total, parts


@torch.no_grad()
def quick_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """r2 и magnitude_mae по той же формуле, что ref.response_metrics (для логов эпох).

    |Ŝ-S|² = ΔRe² + ΔIm², среднее S̄ берётся по вариантам для каждой частоты и канала.
    Итоговые цифры для отчёта всё равно считаются через ref.response_metrics во float64.
    """
    p, t = pred.double(), target.double()
    num = ((p - t) ** 2).sum()
    den = ((t - t.mean(0, keepdim=True)) ** 2).sum()
    r2 = float(1 - num / den) if den > 0 else float('nan')
    mae = float((magnitudes(p) - magnitudes(t)).abs().mean())
    return {'r2': r2, 'magnitude_mae': mae}
