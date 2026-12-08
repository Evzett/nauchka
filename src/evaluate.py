"""Оценка прогонов, графики, разбор ошибок и 5-Fold Diverse Ensemble.

    python -m src.evaluate --runs runs/svd_k128 runs/don_s32 --out reports
    python -m src.evaluate --runs runs/svd_k128 runs/don_s32 runs/cnn --ensemble --out reports

Для каждого прогона: таблица метрик на внутреннем тесте (официальные r2 / magnitude_mae
через case01_reference + дополнительные), графики лучшего/худшего варианта по
per_sample_squared_error, ошибка по частоте, корреляция ошибки с параметрами.
--ensemble: веса w ≥ 0, Σw = 1 по OOF (минимум суммарной комплексной квадратичной ошибки),
применяются к тестовым прогнозам; результат -> reports/ensemble.json (его читает predict.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import data as D

PASSBAND_DB = -3.0


# ----------------------------------------------------------------------------- метрики
def full_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Официальные + дополнительные метрики. y_* — (N, F, 6) физические каналы."""
    st, sp = D.channels_to_s(y_true), D.channels_to_s(y_pred)
    out = dict(D.ref.response_metrics(st, sp))
    err = D.ref.per_sample_squared_error(st, sp)
    t = st[..., [0, 1, 1], [0, 0, 1]]                      # (N, F, 3): S11, S21, S22
    p = sp[..., [0, 1, 1], [0, 0, 1]]
    passband = 20 * np.log10(np.abs(t[..., 1]) + 1e-15) > PASSBAND_DB
    db_t = 20 * np.log10(np.abs(t) + 1e-15)
    db_p = 20 * np.log10(np.abs(p) + 1e-15)
    dphase = np.abs(np.angle(p * np.conj(t), deg=True))    # разность фаз без проблемы «перескока» ±180°
    pas = np.maximum(np.abs(p[..., 0]) ** 2 + np.abs(p[..., 1]) ** 2,
                     np.abs(p[..., 2]) ** 2 + np.abs(p[..., 1]) ** 2)
    # групповая задержка S21 (нс): -dφ/dω по соседним точкам; ошибка в полосе пропускания
    f_hz = D.frequency_grid()
    dw = 2 * np.pi * np.diff(f_hz)
    gd_t = -np.angle(t[:, 1:, 1] * np.conj(t[:, :-1, 1])) / dw * 1e9
    gd_p = -np.angle(p[:, 1:, 1] * np.conj(p[:, :-1, 1])) / dw * 1e9
    pb_gd = passband[:, 1:] & passband[:, :-1]
    # подавление вне полосы: S21 от -60 до -20 дБ (ниже -60 дБ ошибка в дБ теряет смысл)
    stop = (db_t[..., 1] < -20) & (db_t[..., 1] > -60)
    out.update({
        'rmse_complex': float(np.sqrt(np.mean(np.abs(p - t) ** 2))),
        'group_delay_mae_ns_passband': float(np.abs(gd_p - gd_t)[pb_gd].mean()) if pb_gd.any() else None,
        'stopband_S21_db_mae': float(np.abs(db_p[..., 1] - db_t[..., 1])[stop].mean()) if stop.any() else None,
        'passband_S11_db_max_err': float(np.abs(db_p[..., 0] - db_t[..., 0])[passband].max()) if passband.any() else None,
        'passivity_max_excess': float(max(0.0, pas.max() - 1)),
        'per_sample_sq_err_mean': float(err.mean()),
        'per_sample_sq_err_p95': float(np.percentile(err, 95)),
        'per_sample_sq_err_max': float(err.max()),
        'max_abs_err': float(np.abs(p - t).max()),
        'passband_S21_db_mae': float(np.abs(db_p[..., 1] - db_t[..., 1])[passband].mean()) if passband.any() else None,
        'passband_S11_db_mae': float(np.abs(db_p[..., 0] - db_t[..., 0])[passband].mean()) if passband.any() else None,
        'passband_S21_phase_mae_deg': float(dphase[..., 1][passband].mean()) if passband.any() else None,
        'phase_mae_deg_all': float(dphase.mean()),
        'passivity_violation_rate': float((pas > 1 + 1e-6).mean()),
        'n_samples': int(len(y_true)),
    })
    return out


# ----------------------------------------------------------------------------- графики и разбор
def plot_best_worst(y_true, y_pred, f_hz, sample_ids, out_png: Path, title: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st, sp = D.channels_to_s(y_true), D.channels_to_s(y_pred)
    err = D.ref.per_sample_squared_error(st, sp)
    picks = {'лучший': int(np.argmin(err)), 'худший': int(np.argmax(err))}
    fg = f_hz / 1e9
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    for col, (label, i) in enumerate(picks.items()):
        for row, (c, name) in enumerate(((0, 'S11'), (1, 'S21'))):
            a, b = (0, 0) if c == 0 else (1, 0)
            ax = axes[row, col]
            ax.plot(fg, 20 * np.log10(np.abs(st[i, :, a, b]) + 1e-15), 'k-', lw=1.2, label='эталон')
            ax.plot(fg, 20 * np.log10(np.abs(sp[i, :, a, b]) + 1e-15), 'r--', lw=1.0, label='прогноз')
            ax.set_ylabel(f'|{name}|, дБ')
            ax.grid(alpha=.3)
            ax.legend(loc='lower right')
        ax = axes[2, col]
        ax.plot(fg, np.angle(st[i, :, 1, 0], deg=True), 'k-', lw=1.2, label='эталон')
        ax.plot(fg, np.angle(sp[i, :, 1, 0], deg=True), 'r--', lw=1.0, label='прогноз')
        ax.set_ylabel('arg S21, °')
        ax.set_xlabel('f, ГГц')
        ax.grid(alpha=.3)
        axes[0, col].set_title(f'{label}: вариант {sample_ids[i]}, Σ|ΔS|² = {err[i]:.3e}')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return {k: {'sample_id': int(sample_ids[i]), 'sq_err': float(err[i])} for k, i in picks.items()}


def error_by_frequency(y_true, y_pred, f_hz, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = (y_pred - y_true).astype(np.float64)
    e = d[..., 0::2] ** 2 + d[..., 1::2] ** 2                # (N, F, 3)
    fig, ax = plt.subplots(figsize=(12, 4))
    for c, name in enumerate(('S11', 'S21', 'S22')):
        ax.semilogy(f_hz / 1e9, e[..., c].mean(0), lw=1, label=name)
    ax.set_xlabel('f, ГГц')
    ax.set_ylabel('mean |ΔS|²')
    ax.grid(alpha=.3, which='both')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def error_vs_params(x_mm, y_true, y_pred) -> dict:
    """Спирмен между ошибкой варианта и каждым параметром: где модель «не дотягивает»."""
    from scipy.stats import spearmanr
    err = D.ref.per_sample_squared_error(D.channels_to_s(y_true), D.channels_to_s(y_pred))
    xn = D.normalize_x(x_mm)
    out = {}
    for j, name in enumerate(D.ref.PARAMETER_NAMES):
        rho_abs = spearmanr(np.abs(xn[:, j]), err).statistic       # краевые значения параметра
        rho = spearmanr(xn[:, j], err).statistic
        out[name] = {'rho': float(rho), 'rho_abs_dev': float(rho_abs)}
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1]['rho_abs_dev'])))


# ----------------------------------------------------------------------------- ансамбль
def ensemble_weights(preds: list[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """min_w || Σ w_i P_i - Y ||² при w ≥ 0, Σ w = 1. Квадратичная форма через Грам-матрицу ошибок."""
    from scipy.optimize import minimize
    e = [(p.astype(np.float64) - y_true).ravel() for p in preds]
    g = np.array([[ei @ ej for ej in e] for ei in e])
    m = len(preds)
    res = minimize(lambda w: w @ g @ w, np.full(m, 1 / m), jac=lambda w: 2 * g @ w, method='SLSQP',
                   bounds=[(0, 1)] * m, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


# ----------------------------------------------------------------------------- CLI
def load_run(run_dir: Path):
    cfg = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    return cfg, np.load(run_dir / 'oof_preds.npy'), np.load(run_dir / 'test_preds.npy'), np.load(run_dir / 'test_idx.npy')


def evaluate(runs: list[str], out_dir: str, do_ensemble: bool = False, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [(Path(r), *load_run(Path(r))) for r in runs]
    data_cfg = loaded[0][1]['data']
    if any(c['data'] != data_cfg for _, c, *_ in loaded):
        raise ValueError('Прогоны обучены на разных данных — сравнивать нельзя')
    ds = D.load_dataset(data_cfg)
    Y, X, f = ds['Y'], ds['X'], ds['f']
    te_idx = loaded[0][4]
    table, report = [], {}
    for run_dir, cfg, oof, test_pred, idx in loaded:
        if not np.array_equal(idx, te_idx):
            raise ValueError(f'{run_dir}: другой тестовый сплит')
        name = run_dir.name
        m = full_metrics(Y[te_idx], test_pred)
        picks = plot_best_worst(Y[te_idx], test_pred, f, te_idx, out / f'{name}_best_worst.png', f'{name} — внутренний тест')
        error_by_frequency(Y[te_idx], test_pred, f, out / f'{name}_err_vs_freq.png')
        report[name] = {'test': m, 'best_worst': picks, 'error_vs_params': error_vs_params(X[te_idx], Y[te_idx], test_pred)}
        table.append((name, m))
    if do_ensemble:
        mask = np.all([np.isfinite(o).all(axis=(1, 2)) for _, _, o, _, _ in loaded], axis=0)
        if mask.sum() == 0:
            raise ValueError('Нет общих OOF-предсказаний: прогоните модели с --folds all')
        w = ensemble_weights([o[mask] for _, _, o, _, _ in loaded], Y[mask])
        ens = sum(wi * t for wi, (_, _, _, t, _) in zip(w, loaded)).astype(np.float32)
        m = full_metrics(Y[te_idx], ens)
        plot_best_worst(Y[te_idx], ens, f, te_idx, out / 'ensemble_best_worst.png', 'Ансамбль — внутренний тест')
        report['ensemble'] = {'weights': dict(zip([r.name for r, *_ in loaded], w.tolist())), 'test': m,
                              'oof_samples': int(mask.sum())}
        table.append(('ensemble', m))
        (out / 'ensemble.json').write_text(json.dumps(
            {'runs': [str(r) for r, *_ in loaded], 'weights': w.tolist()}, ensure_ascii=False, indent=2), encoding='utf-8')
    cols = ('r2', 'magnitude_mae', 'rmse_complex', 'per_sample_sq_err_p95', 'per_sample_sq_err_max', 'max_abs_err',
            'passband_S21_db_mae', 'passband_S11_db_mae', 'passband_S21_phase_mae_deg',
            'group_delay_mae_ns_passband', 'stopband_S21_db_mae', 'passivity_violation_rate')
    lines = ['| модель | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for name, m in table:
        lines.append(f'| {name} | ' + ' | '.join('—' if m[c] is None else f'{m[c]:.6g}' for c in cols) + ' |')
    md = '\n'.join(lines)
    (out / 'metrics_table.md').write_text(md + '\n', encoding='utf-8')
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    log(md)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', default='reports')
    p.add_argument('--ensemble', action='store_true')
    a = p.parse_args(argv)
    evaluate(a.runs, a.out, a.ensemble)


if __name__ == '__main__':
    main()
