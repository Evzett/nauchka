"""--self-check: весь конвейер на синтетике (модель матрицы связей 12-го порядка), без реальных .s2p.

Проверяет: эталонные функции кейса, float64-нормировку, кодирование целей, сплит,
лосс и метрики (совпадение с ref.response_metrics), форму выхода и backward всех моделей,
обучение SVD-ResMLP / DeepONet / SVD-Ridge на 5 фолдах, evaluate + ансамбль,
сохранение/загрузку чекпоинтов и predict.py (прогноз = сохранённый тестовый прогноз), замер времени.
"""
from __future__ import annotations

import tempfile
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .losses import composite_loss, passivity_penalty, quick_metrics
from .models import TORCH_MODELS, build_model


def _ok(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f'  [ok] {msg}')


def _args(**kw) -> Namespace:
    from .train import build_parser
    a = build_parser().parse_args([])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def run_self_check(n_synth: int = 320):
    t_start = time.perf_counter()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print('1. Эталонные функции кейса (case01_reference --self-check)')
    D.ref.self_check()

    print('2. Данные')
    ds = D.make_synthetic(n_synth, seed=0)
    X, Y = ds['X'], ds['Y']
    xn = D.normalize_x(X)
    naive32 = (X.astype(np.float32) - D.BASE.astype(np.float32)) / np.float32(D.DX)
    _ok(np.abs(xn).max() <= 1 + 1e-9, 'x_norm в [-1, 1], float64')
    print(f'       потеря точности при вычитании во float32: {np.abs(naive32 - xn).max():.2e} (во float64 — 0)')
    _ok(np.array_equal(D.decode_target(D.encode_target(Y, 'symasym'), 'symasym'), Y) or
        np.abs(D.decode_target(D.encode_target(Y.astype(np.float64), 'symasym'), 'symasym') - Y).max() < 1e-12,
        'S_sym/S_asym: кодирование обратимо')
    s = D.channels_to_s(Y)
    _ok(np.array_equal(s[..., 0, 1], s[..., 1, 0]), 'сборка S с S12 = S21')
    _ok(np.allclose(D.s_to_channels(s), Y), 'каналы <-> комплексные S')
    sp = D.make_splits(n_synth, 5, 0.1, 42)
    tr, va, te = D.fold_indices(sp, 0)
    allv = np.concatenate([D.fold_indices(sp, k)[1] for k in range(5)])
    _ok(len(set(tr) & set(va)) == 0 and len(set(te) & set(allv)) == 0 and len(allv) + len(te) == n_synth,
        'сплит: фолды не пересекаются, тест отложен, все примеры учтены')
    _ok(D.make_splits(n_synth, 5, 0.1, 42) == sp, 'сплит воспроизводим при фиксированном seed')
    _ok(all(D.make_features(xn, m).shape == (n_synth, D.feature_dim(m)) for m in D.FEATURE_MODES),
        f'признаки raw/poly/full: {[D.feature_dim(m) for m in D.FEATURE_MODES]}')

    print('3. Лосс и метрики')
    yt = torch.as_tensor(Y[:16])
    loss, parts = composite_loss(yt, yt)
    _ok(float(loss) < 1e-9, 'лосс = 0 на точном прогнозе')
    _ok(float(passivity_penalty(yt)) == 0.0, 'штраф пассивности = 0 на пассивных данных')
    noisy = Y[:64] + np.random.default_rng(1).normal(0, 1e-2, Y[:64].shape).astype(np.float32)
    qm = quick_metrics(torch.as_tensor(noisy), torch.as_tensor(Y[:64]))
    rm = D.ref.response_metrics(D.channels_to_s(Y[:64]), D.channels_to_s(noisy))
    _ok(abs(qm['r2'] - rm['r2']) < 1e-9 and abs(qm['magnitude_mae'] - rm['magnitude_mae']) < 1e-6,
        f'quick_metrics совпадает с ref.response_metrics (r2 {rm["r2"]:.6f})')

    print('4. Модели: контракт (B, 2001, 6) и backward')
    f_norm = D.normalized_frequency()
    feats = torch.as_tensor(D.make_features(xn[:8], 'poly'), dtype=torch.float32)
    small = {'width': 64, 'depth': 2, 'K': 16, 'p': 32, 'trunk_width': 64, 'trunk_depth': 1, 'ff_n': 32,
             'channels': 32, 'n_up': 5, 'n_poles': 16, 'residual_rank': 4}
    for name in TORCH_MODELS:
        m = build_model(name, feats.shape[1], f_norm, D.N_FREQ, small)
        if hasattr(m, 'init_from_data') and name != 'cm_residual':   # prefit матрицы связей — в разделе 5
            m.init_from_data(torch.as_tensor(Y[:32]))
        out = m(feats)
        out.square().mean().backward()
        _ok(out.shape == (8, D.N_FREQ, 6) and torch.isfinite(out).all(), f'{name}: выход {tuple(out.shape)}')

    print('5. Обучение на синтетике (5 фолдов, малые модели, CPU/GPU)')
    from .train import run
    tmp = Path(tempfile.mkdtemp(prefix='surrogate_selfcheck_'))
    common = dict(out=str(tmp), synthetic=n_synth, folds='all', features='poly', eval_every=5, bs=32, lr=2e-3,
                  device='auto')
    quiet = lambda *a, **k: None  # noqa: E731
    results = {}
    t = time.perf_counter()
    results['svd_ridge'] = run(_args(model='svd_ridge', name='ridge', K=64, alpha=1e-4, **common), log=quiet)
    results['svd_gp'] = run(_args(model='svd_gp', name='gp', K=64, gp_opt_n=200, gp_restarts=0, **common), log=quiet)
    results['svd_resmlp'] = run(_args(model='svd_resmlp', name='svd', epochs=40, K=64, width=128, depth=3, **common), log=quiet)
    results['deeponet'] = run(_args(model='deeponet', name='don', epochs=40, width=128, depth=3, p=64,
                                    trunk_width=128, trunk_depth=2, ff_n=64, ff_sigma=24.0, **common), log=quiet)
    print(f'       4 модели × 5 фолдов за {time.perf_counter() - t:.1f} с')
    for name, r in results.items():
        m = r['test_fold_avg']
        _ok(np.isfinite(m['r2']) and m['r2'] > 0, f'{name}: тест r2 {m["r2"]:.4f}, mag_mae {m["magnitude_mae"]:.4f} '
            f'(малые модели, {n_synth} примеров — цифры не показатель реального качества)')
    smoke = dict(common, folds='0')
    t = time.perf_counter()
    r = run(_args(model='cm_residual', name='cm', epochs=30, width=128, depth=3, residual_rank=8,
                  prefit_steps=400, prefit_starts_steps=150, features='raw', **{k: v for k, v in smoke.items() if k != 'features'}), log=quiet)
    _ok(np.isfinite(r['test_fold_avg']['r2']) and r['test_fold_avg']['r2'] > 0.5,
        f'cm_residual (матрица связей + невязка, фолд 0): тест r2 {r["test_fold_avg"]["r2"]:.4f} '
        f'за {time.perf_counter() - t:.0f} с')
    for name, extra in (('cnn1d', {'channels': 32, 'width': 128}), ('neuro_tf', {'n_poles': 24, 'width': 128})):
        r = run(_args(model=name, name=name, epochs=10, **extra, **smoke), log=quiet)
        _ok(np.isfinite(r['test_fold_avg']['r2']), f'{name} (стартовая версия): обучается, тест r2 {r["test_fold_avg"]["r2"]:.4f}')

    print('6. evaluate.py + ансамбль на OOF')
    from .evaluate import evaluate
    rep = evaluate([str(tmp / 'ridge'), str(tmp / 'gp'), str(tmp / 'svd'), str(tmp / 'don')], str(tmp / 'reports'), True, log=quiet)
    w = rep['ensemble']['weights']
    _ok(abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) >= 0, f'веса ансамбля на симплексе: {w}')
    best_single = max(rep[k]['test']['r2'] for k in ('ridge', 'gp', 'svd', 'don'))
    print(f'       ансамбль r2 {rep["ensemble"]["test"]["r2"]:.4f} vs лучшая одиночная {best_single:.4f}')
    _ok((tmp / 'reports' / 'svd_best_worst.png').exists(), 'графики лучшего/худшего варианта сохранены')

    print('7. predict.py: загрузка чекпоинтов и совпадение с сохранёнными прогнозами')
    from .predict import Predictor, benchmark
    te_idx = np.load(tmp / 'svd' / 'test_idx.npy')
    for run_name in ('ridge', 'gp', 'svd', 'cm'):
        pr = Predictor.from_runs([str(tmp / run_name)], device='auto')
        y_hat = pr.predict_channels(X[te_idx])
        saved = np.load(tmp / run_name / 'test_preds.npy')
        _ok(np.abs(y_hat - saved).max() < 1e-4, f'{run_name}: прогноз predict.py = test_preds.npy '
                                                f'(Δ {np.abs(y_hat - saved).max():.1e})')
    s_out = Predictor.from_runs([str(tmp / 'svd')]).predict(X[:3])
    _ok(s_out.shape == (3, D.N_FREQ, 2, 2) and s_out.dtype == np.complex128, 'выход predict: (N, 2001, 2, 2) complex128')
    bm = benchmark([str(tmp / 'svd')], None, 'auto', repeats=20, batch=256)
    print(f'       1 вариант: {bm["single_sample_ms_median"]:.2f} мс (5 фолдов, {bm["device"]}), '
          f'пакет 256: {bm["per_sample_in_batch_ms"]:.3f} мс/вариант')
    print(f'\nSELF-CHECK OK за {time.perf_counter() - t_start:.0f} с. Артефакты: {tmp}')
