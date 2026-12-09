"""Проверка загрузки .s2p -> кэш (NAUC-11).

Что проверяется:
  1. каждый файл читается функцией организатора `case01_reference.read_sample`;
  2. 17 параметров берутся по именам, в порядке `PARAMETER_NAMES`, а не по порядку в заголовке;
  3. порядок портов: каналы кэша = (S11, S21, S22), где S21 = s[:, 1, 0] (вход 1 -> выход 2);
  4. сетка частот: 2001 точка, совпадает с сеткой приложения, одинакова во всех файлах;
  5. кэш (X.npy / Y.npy / f.npy) совпадает с повторным чтением файлов, сплит воспроизводим.

Реальные данные:
    python -m src.checkdata --raw путь/к/s2p --cache data/cache [--sample 200]
Без реальных данных (файлы в формате организатора из синтетики, с перемешанным порядком параметров
в заголовке, GHz/Hz и S12 != S21 на 1e-8 — как в self_check организатора):
    python -m src.checkdata --fake 300
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data as D

ref = D.ref


def write_fake_s2p(out_dir: Path, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Записать n файлов в формате набора кейса. Вернуть X (n, 17) и S (n, F, 2, 2) — «истину»."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X = D.BASE + rng.uniform(-D.DX, D.DX, size=(n, D.N_PARAMS))
    S = D.synthetic_sparams(X)
    S[:, :, 0, 1] += 1e-8j                       # S12 чуть отличается от S21: проверяем, что берём S21 = s[:,1,0]
    f = D.frequency_grid()
    names = list(ref.PARAMETER_NAMES)
    for i in range(n):
        order = rng.permutation(len(names))       # порядок полей в заголовке не должен влиять
        header = '; '.join(f'{names[j]}={X[i, j]:.17g}' for j in order)
        unit, scale = (('GHz', 1e9), ('Hz', 1.0))[i % 2]
        cols = S[i][:, [0, 1, 0, 1], [0, 0, 1, 1]]  # Touchstone 2-port: S11 S21 S12 S22
        data = np.empty((len(f), 9))
        data[:, 0] = f / scale
        data[:, 1::2], data[:, 2::2] = cols.real, cols.imag
        with (out_dir / f'sample_{i:05d}.s2p').open('w', encoding='utf-8') as fh:
            fh.write('! Parameters = {' + header + f'; sample_id={i}}}\n')
            fh.write(f'# {unit} S RI R 50.0\n')
            np.savetxt(fh, data, fmt='%.17g')
    return X, S


def check(raw: Path, cache: Path, sample: int = 200, truth: tuple | None = None, workers: int | None = None) -> dict:
    """Собрать кэш из raw и сверить его с повторным чтением файлов. Возвращает отчёт; бросает AssertionError."""
    results: list[tuple[str, bool, str]] = []

    def ok(cond: bool, msg: str):
        results.append(('ok' if cond else 'FAIL', bool(cond), msg))
        print(f'  [{"ok" if cond else "FAIL"}] {msg}')

    files = sorted(raw.rglob('*.s2p'))
    ok(len(files) > 0, f'найдено файлов .s2p: {len(files)}')
    if not files:
        raise AssertionError(f'В {raw} нет .s2p')

    t0 = time.perf_counter()
    meta = D.build_cache(raw, cache, workers)
    build_s = time.perf_counter() - t0
    ok(meta['n_failed'] == 0, f'все файлы прочитаны: {meta["n_samples"]} ок, {meta["n_failed"]} с ошибкой'
       + (f' (первая: {meta["errors"][0]})' if meta['errors'] else ''))
    c = D.load_cache(cache)
    X, Y, f = c['X'], c['Y'], c['f']
    n = len(X)
    ok(X.shape == (n, 17) and X.dtype == np.float64, f'X {X.shape} float64')
    ok(Y.shape == (n, D.N_FREQ, 6) and Y.dtype == np.float32, f'Y {Y.shape} float32, каналы {D.CHANNELS}')
    ok(f.shape == (D.N_FREQ,) and np.array_equal(f, ref.reference_grid()), 'f.npy = сетка приложения, 2001 точка')
    ok(np.isfinite(X).all() and np.isfinite(Y).all(), 'в кэше нет NaN/Inf')
    ok(len({tuple(r) for r in X}) == n, 'все наборы геометрии различны')
    ok(np.abs(X - D.BASE).max() <= D.DX + 1e-9, f'все размеры в пределах база ±{D.DX} мм '
       f'(макс. отклонение {np.abs(X - D.BASE).max():.6f})')
    ok(len(set(meta['files'])) == n, 'имена файлов уникальны (строка кэша однозначно связана с файлом)')

    # Повторное чтение случайной выборки файлов напрямую функцией организатора.
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(n, size=min(sample, n), replace=False))
    by_name = {p.name: p for p in files}
    f0 = None
    max_dx = max_dy = max_df = max_recip = 0.0
    for i in pick:
        x_i, f_i, s_i = ref.read_sample(by_name[meta['files'][i]])
        f0 = f_i if f0 is None else f0
        max_df = max(max_df, float(np.max(np.abs(f_i - f0))))
        max_dx = max(max_dx, float(np.max(np.abs(x_i - X[i]))))
        max_dy = max(max_dy, float(np.max(np.abs(D.s_to_channels(s_i) - Y[i]))))
        max_recip = max(max_recip, float(np.max(np.abs(s_i[:, 0, 1] - s_i[:, 1, 0]))))
    ok(max_dx == 0.0, f'геометрия в кэше = чтение файла по именам параметров ({len(pick)} файлов)')
    ok(max_dy < 1e-6, f'S в кэше = S из файла (каналы S11, S21=s[:,1,0], S22), макс. Δ {max_dy:.1e} (float32)')
    ok(max_df <= 1.0, f'сетка частот одинакова во всех проверенных файлах (Δ {max_df:.2e} Гц)')
    print(f'       взаимность |S12 - S21| max: {max_recip:.2e} (в кэш идёт S21, S12 = S21 при сборке ответа)')

    if truth is not None:                     # для --fake знаем истину
        Xt, St = truth
        order = np.argsort([f'sample_{i:05d}.s2p' for i in range(len(Xt))])
        ok(np.array_equal(X, Xt[order]), 'параметры совпадают с исходными при перемешанном порядке полей в заголовке')
        err = np.abs(D.channels_to_s(Y) - D.channels_to_s(D.s_to_channels(St[order]))).max()
        ok(err < 1e-6, f'S11/S21/S22 совпадают с исходными (Δ {err:.1e}); Hz и GHz читаются одинаково')

    sp = D.get_splits(n, cache / 'splits.json')
    sp2 = D.make_splits(n, sp['n_folds'], sp['test_frac'], sp['seed'])
    ok(sp['fold_id'] == sp2['fold_id'], f'splits.json воспроизводим (seed {sp["seed"]}, тест '
       f'{sum(v < 0 for v in sp["fold_id"])}, фолдов {sp["n_folds"]})')

    # Повторная загрузка кэша вместо разбора .s2p.
    t1 = time.perf_counter()
    D.load_cache(cache)
    load_s = time.perf_counter() - t1
    report = {
        'raw': str(raw), 'cache': str(cache), 'n_files': len(files), 'n_samples': n, 'n_failed': meta['n_failed'],
        'build_cache_seconds': build_s, 'parse_seconds_in_meta': meta['prep_seconds'], 'load_cache_seconds': load_s,
        'reciprocity_max_abs_S12_minus_S21': meta['reciprocity_max_abs_S12_minus_S21'],
        'symmetry': meta['symmetry'], 'checks': [{'status': s, 'msg': m} for s, _, m in results],
        'all_ok': all(r[1] for r in results),
    }
    (cache / 'check_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'       разбор {len(files)} .s2p: {build_s:.1f} с; загрузка кэша: {load_s:.2f} с')
    if not report['all_ok']:
        raise AssertionError('Есть проваленные проверки, см. ' + str(cache / 'check_report.json'))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--raw', type=Path, help='папка с .s2p (ищется рекурсивно)')
    g.add_argument('--fake', type=int, metavar='N', help='сгенерировать N файлов в формате набора и проверить')
    p.add_argument('--cache', type=Path, default=None, help='куда писать кэш (по умолчанию data/cache или временная)')
    p.add_argument('--sample', type=int, default=200, help='сколько файлов перечитать для сверки с кэшем')
    p.add_argument('--workers', type=int, default=None)
    a = p.parse_args(argv)
    if a.raw:
        cache = a.cache or D.ROOT / 'data' / 'cache'
        print(f'Проверка реального набора: {a.raw} -> {cache}')
        check(a.raw, cache, a.sample, workers=a.workers)
    else:
        tmp = Path(tempfile.mkdtemp(prefix='checkdata_'))
        cache = a.cache or tmp / 'cache'
        print(f'Сгенерированный набор в формате организатора: {a.fake} файлов -> {tmp / "raw"}')
        truth = write_fake_s2p(tmp / 'raw', a.fake)
        check(tmp / 'raw', cache, a.sample, truth=truth, workers=a.workers)
    print('CHECKDATA OK')


if __name__ == '__main__':
    sys.exit(main())
