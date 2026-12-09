"""Прогноз для закрытой выборки организатора (NAUC-20): 1000 вариантов геометрии -> S (1000, 2001, 2, 2).

Организатор передаёт программе геометрию контрольных вариантов и частотную сетку; эталонные S ему известны,
нам — нет. Если хоть один вариант не выдан, форма неверна или есть NaN/Inf — метрики не считаются вообще.
Поэтому перед записью ответа выполняются проверки, и при любой ошибке файл ответа НЕ создаётся (код выхода 1).

    python -m src.closed_set --run runs/cm --geometry closed_geometry.csv --freq closed_freq.txt --out submission
    python -m src.closed_set --ensemble reports/cm/ensemble.json --geometry closed_s2p_dir --out submission --write-s2p

Вход геометрии:
    .csv/.tsv/.txt — N строк × 17 чисел в мм; разделитель , ; табуляция или пробелы. Если первая строка —
                     имена параметров, столбцы берутся ПО ИМЕНАМ (порядок любой, лишние столбцы вроде id
                     игнорируются). Без заголовка порядок обязан быть как в case01_reference.PARAMETER_NAMES;
    .npy           — массив (N, 17) в порядке PARAMETER_NAMES;
    .json          — [[17 чисел], …] или [{"cavity_l1": …, …}, …];
    папка          — *.s2p, геометрия из строки «! Parameters = {…}» (case01_reference.read_geometry).
Сетка частот (--freq): .npy/.csv/.txt, один столбец; единицы --freq-unit Hz|GHz|auto (auto: < 1e6 — ГГц).
Без --freq используется сетка приложения (2001 точка, 12.627912–12.832914 ГГц).

Выход в --out:
    preds.npy      (N, 2001, 2, 2) complex128, S12 = S21, исходный масштаб, порядок вариантов = порядок входа;
    preds.npz      s, f_hz, x_mm, ids;
    s2p/           (--write-s2p) по файлу на вариант, имена = id варианта;
    splits.json    (--splits) состав train/val/test, seed — для комплекта сдачи;
    report.json    проверки, число успешно обработанных вариантов, время, устройство, коммит, SHA-256
                   ответа и чекпоинтов.

Репетиция на своём внутреннем тесте (с подсчётом метрик):
    python -m src.closed_set make-dry-run --cache data/cache --out dryrun
    python -m src.closed_set --run runs/cm --geometry dryrun/geometry.csv --freq dryrun/freq_ghz.txt \\
        --truth dryrun/truth.npz --out dryrun/submission
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .predict import Predictor, write_s2p

ref = D.ref
NAMES = list(ref.PARAMETER_NAMES)


# ----------------------------------------------------------------------------- чтение входа
def _split(line: str) -> list[str]:
    line = line.strip()
    for sep in (';', '\t', ','):
        if sep in line:
            return [v.strip() for v in line.split(sep)]
    return line.split()


def read_geometry_any(path: Path) -> tuple[np.ndarray, list[str], dict]:
    """-> x_mm (N, 17) float64 в порядке PARAMETER_NAMES, ids (N,), info о том, как прочитано."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob('*.s2p'))
        if not files:
            raise ValueError(f'В папке {path} нет *.s2p')
        x = np.stack([ref.read_geometry(p, check_bounds=False) for p in files])
        return x, [p.stem for p in files], {'source': 's2p-dir', 'by_names': True, 'n_files': len(files)}
    suf = path.suffix.lower()
    if suf == '.npy':
        x = np.load(path, allow_pickle=False)
        return np.asarray(x, dtype=np.float64), [f'{i:05d}' for i in range(len(x))], {'source': 'npy', 'by_names': False}
    if suf == '.json':
        obj = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(obj, dict):
            obj = obj.get('x_mm') or obj.get('params') or obj.get('data')
        if obj and isinstance(obj[0], dict):
            missing = [n for n in NAMES if n not in obj[0]]
            if missing:
                raise ValueError(f'В JSON нет параметров: {missing}')
            ids = [str(d.get('id', d.get('sample_id', f'{i:05d}'))) for i, d in enumerate(obj)]
            return np.asarray([[d[n] for n in NAMES] for d in obj], dtype=np.float64), ids, {'source': 'json', 'by_names': True}
        return np.asarray(obj, dtype=np.float64), [f'{i:05d}' for i in range(len(obj))], {'source': 'json', 'by_names': False}
    lines = [ln for ln in path.read_text(encoding='utf-8-sig').splitlines() if ln.strip() and not ln.lstrip().startswith(('#', '!'))]
    head = _split(lines[0])
    clean = [re.sub(r'[\s"\']|\(.*\)|,?mm$', '', h).lower() for h in head]
    if set(NAMES) <= set(clean):
        cols = [clean.index(n) for n in NAMES]
        id_col = next((i for i, h in enumerate(clean) if h in ('id', 'sample_id', 'name', 'file', 'variant')), None)
        rows = [_split(ln) for ln in lines[1:]]
        x = np.asarray([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
        ids = [r[id_col] for r in rows] if id_col is not None else [f'{i:05d}' for i in range(len(rows))]
        extra = [h for h in head if re.sub(r'[\s"\']|\(.*\)|,?mm$', '', h).lower() not in NAMES]
        return x, ids, {'source': suf[1:], 'by_names': True, 'ignored_columns': extra}
    try:
        float(head[0])
    except ValueError as exc:
        raise ValueError(f'Заголовок {head[:5]}… не содержит всех 17 имён параметров {NAMES}') from exc
    rows = [[float(v) for v in _split(ln)] for ln in lines]
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 18:           # первый столбец — номер варианта
        ids = [str(int(v)) if float(v).is_integer() else str(v) for v in x[:, 0]]
        return x[:, 1:], ids, {'source': suf[1:], 'by_names': False, 'first_column_as_id': True}
    return x, [f'{i:05d}' for i in range(len(x))], {'source': suf[1:], 'by_names': False}


def read_freq(path: Path | None, unit: str = 'auto') -> tuple[np.ndarray, dict]:
    if path is None:
        return ref.reference_grid(), {'source': 'reference_grid'}
    path = Path(path)
    if path.suffix.lower() == '.npy':
        f = np.load(path, allow_pickle=False).astype(np.float64).ravel()
    else:
        vals = []
        for ln in path.read_text(encoding='utf-8-sig').splitlines():
            ln = ln.strip()
            if not ln or ln.startswith(('#', '!')):
                continue
            try:
                vals.extend(float(v) for v in _split(ln))
            except ValueError:
                if vals:
                    raise
                continue                     # заголовок вроде «f_hz»
        f = np.asarray(vals, dtype=np.float64)
    if unit == 'auto':
        unit = 'GHz' if np.nanmax(f) < 1e6 else 'Hz'
    scale = {'Hz': 1.0, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}[unit]
    return f * scale, {'source': str(path), 'unit': unit}


# ----------------------------------------------------------------------------- служебное
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def g(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=D.ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {'commit': g('rev-parse', 'HEAD'), 'tag': g('describe', '--tags', '--exact-match'),
            'dirty': bool(g('status', '--porcelain', '--untracked-files=no'))}


class Checks:
    def __init__(self):
        self.items = []

    def __call__(self, cond: bool, msg: str, fatal: bool = True):
        status = 'ok' if cond else ('FAIL' if fatal else 'WARN')
        self.items.append({'status': status, 'msg': msg})
        print(f'  [{status}] {msg}')
        return cond

    @property
    def failed(self):
        return [c for c in self.items if c['status'] == 'FAIL']


# ----------------------------------------------------------------------------- основной сценарий
def run(runs, weights, geometry: Path, out: Path, freq: Path | None = None, freq_unit: str = 'auto',
        device: str = 'auto', write_s2p_files: bool = False, allow_out_of_range: bool = False,
        expected_n: int | None = None, truth: Path | None = None, splits: Path | None = None) -> dict:
    t_all = time.perf_counter()
    ck = Checks()
    print(f'Вход: {geometry}')
    x, ids, src = read_geometry_any(geometry)
    n = len(x)

    # 1. Геометрия: форма, числа, порядок параметров, диапазон.
    ck(x.ndim == 2 and x.shape[1] == 17, f'геометрия {list(x.shape)}: 17 параметров на вариант')
    ck(np.isfinite(x).all(), 'в геометрии нет NaN/Inf')
    if expected_n is not None:
        ck(n == expected_n, f'число вариантов {n} = ожидаемому {expected_n}')
    ck(len(set(ids)) == n, 'идентификаторы вариантов уникальны')
    col_dev = np.abs(np.nanmean(x, axis=0) - D.BASE) if x.ndim == 2 and x.shape[1] == 17 else np.full(17, np.inf)
    ck(bool(np.all(col_dev <= D.DX)), 'порядок параметров: среднее каждого столбца в пределах базы ±0,05 мм '
       f'(столбцы {"по именам" if src.get("by_names") else "по порядку PARAMETER_NAMES"}; '
       f'макс. |среднее − база| = {np.max(col_dev):.4f} мм)', fatal=not allow_out_of_range)
    out_rng = np.abs(x - D.BASE) > D.DX + 1e-9 if x.ndim == 2 and x.shape[1] == 17 else np.ones((1, 1), bool)
    n_out = int(out_rng.any(axis=1).sum())
    ck(n_out == 0, f'все размеры в пределах база ±0,05 мм (вне диапазона: {n_out} вариантов)'
       + ('; --allow-out-of-range: прогноз будет экстраполяцией' if allow_out_of_range and n_out else ''),
       fatal=not allow_out_of_range)

    # 2. Сетка частот: совпадает с сеткой приложения и с сеткой, на которой обучены модели.
    f_hz, f_info = read_freq(freq, freq_unit)
    try:
        ref.validate_frequency_grid(f_hz)
        ck(True, f'сетка частот: {len(f_hz)} точек, {f_hz[0]/1e9:.6f}–{f_hz[-1]/1e9:.6f} ГГц, '
           f'совпадает с сеткой приложения (допуск 1 Гц; единицы {f_info.get("unit", "Гц")})')
    except ValueError as exc:
        ck(False, f'сетка частот: {exc}')
    if ck.failed:
        return _finish(ck, out, None, {'input': str(geometry), 'n_input': n, 'freq': f_info, 'geometry_source': src}, t_all)

    # 3. Модель.
    t = time.perf_counter()
    pred = Predictor.from_runs(runs, weights, device)
    load_s = time.perf_counter() - t
    ck_files = sorted({str(p) for r in runs for p in list(Path(r).glob('fold*/model.pt')) + list(Path(r).glob('fold*/model.joblib'))})
    f_norm_ref = D.normalized_frequency(f_hz)
    grid_ok = all(np.allclose(np.asarray(m.fn.cpu()) if hasattr(m, 'fn') else f_norm_ref, f_norm_ref, atol=1e-6)
                  for m, _ in pred.members)
    ck(grid_ok, f'сетка частот совпадает с сеткой в чекпоинтах ({len(pred.members)} моделей)')

    # 4. Прогноз. Неконечные варианты пересчитываются на CPU (float32 -> другой порядок операций);
    #    если и там NaN/Inf — ответ не выдаётся.
    torch.manual_seed(0)
    t = time.perf_counter()
    y = pred.predict_channels(x, check_bounds=not allow_out_of_range)
    if pred.device.type == 'cuda':
        torch.cuda.synchronize()
    predict_s = time.perf_counter() - t
    bad = ~np.isfinite(y).all(axis=(1, 2))
    n_retry = int(bad.sum())
    if n_retry:
        print(f'  [..] {n_retry} вариантов с NaN/Inf — пересчёт на CPU')
        cpu = Predictor.from_runs(runs, weights, 'cpu')
        y[bad] = cpu.predict_channels(x[bad], check_bounds=not allow_out_of_range)
    bad = ~np.isfinite(y).all(axis=(1, 2))
    n_ok = int(n - bad.sum())
    ck(n_ok == n, f'успешно обработано {n_ok} из {n} вариантов'
       + (f'; с NaN/Inf: {[ids[i] for i in np.where(bad)[0][:20]]}' if bad.any() else ''))
    if ck.failed:
        return _finish(ck, out, None, {'input': str(geometry), 'n_input': n, 'n_ok': n_ok}, t_all)
    s = D.channels_to_s(y)                     # ref.assemble_sparams: S12 = S21, повторная проверка NaN/Inf

    # 5. Проверки ответа перед записью.
    ck(s.shape == (n, ref.N_FREQUENCIES, 2, 2) and s.dtype == np.complex128,
       f'ответ {list(s.shape)} {s.dtype} = (N, 2001, 2, 2) complex128')
    ck(bool(np.isfinite(s).all()), 'в ответе нет NaN/Inf')
    ck(bool(np.array_equal(s[..., 0, 1], s[..., 1, 0])), 'S12 = S21')
    mag = np.abs(s)
    # Физичность — только предупреждения: конечный, но неточный ответ лучше несданного
    # (метрики обнуляются только за пропуски, неверную форму и NaN/Inf).
    ck(float(mag.max()) < 1.5, f'|S| в разумных пределах (макс. {mag.max():.4f}; справочно)', fatal=False)
    p1 = mag[..., 0, 0] ** 2 + mag[..., 1, 0] ** 2          # порт 1: |S11|² + |S21|²
    p2 = mag[..., 1, 1] ** 2 + mag[..., 0, 1] ** 2          # порт 2: |S22|² + |S12|²
    v1, v2 = float((p1 > 1 + 1e-3).mean()), float((p2 > 1 + 1e-3).mean())
    ck(max(v1, v2) < 0.01, f'пассивность |S11|²+|S21|² ≤ 1 и |S22|²+|S12|² ≤ 1: нарушена в {100 * v1:.3f}% / '
       f'{100 * v2:.3f}% точек (справочно)', fatal=False)
    # повторный прогон на первых вариантах — ответ воспроизводим
    k = min(n, 16)
    y2 = pred.predict_channels(x[:k], check_bounds=not allow_out_of_range)
    rep = float(np.max(np.abs(y2 - y[:k]))) if not n_retry else 0.0
    ck(rep < 1e-5, f'повторный прогноз первых {k} вариантов совпадает (Δ {rep:.1e})')
    if ck.failed:
        return _finish(ck, out, None, {'input': str(geometry), 'n_input': n}, t_all)

    # 6. Запись и проверка записанного.
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'preds.npy', s)
    np.savez(out / 'preds.npz', s=s, f_hz=f_hz, x_mm=x, ids=np.asarray(ids), parameter_names=np.asarray(NAMES))
    back = np.load(out / 'preds.npy')
    ck(back.shape == s.shape and back.dtype == s.dtype and np.array_equal(back, s), 'preds.npy перечитан и совпадает')
    if write_s2p_files:
        names = [re.sub(r'[^\w.-]', '_', i) for i in ids]
        write_s2p(out / 's2p', x, s, f_hz, names)
        xr, fr, sr = ref.read_sample(out / 's2p' / f'{names[0]}.s2p')
        ck(np.allclose(xr, x[0], atol=1e-12) and np.abs(sr - s[0]).max() < 1e-9,
           f'.s2p ({n} файлов) читаются case01_reference.read_sample и совпадают с preds.npy')

    split_info = None
    if splits is not None:                    # состав train/val/test для комплекта сдачи (чек-лист 1.6, 4.5)
        import shutil
        shutil.copyfile(splits, out / 'splits.json')
        sp = json.loads((out / 'splits.json').read_text(encoding='utf-8'))
        fid = np.asarray(sp['fold_id'])
        split_info = {'file': 'splits.json', 'source': str(splits), 'sha256': sha256(out / 'splits.json'),
                      'n': sp['n'], 'n_test': int((fid < 0).sum()), 'n_folds': sp['n_folds'], 'seed': sp['seed'],
                      'note': 'fold_id[i] = номер фолда варианта i кэша (порядок = сортировка имён .s2p), -1 = '
                              'внутренний тест; модель фолда k обучена с seed + k'}
        ck(True, f'splits.json скопирован в ответ (тест {split_info["n_test"]}, фолдов {sp["n_folds"]}, seed {sp["seed"]})')
    info = {
        'input': str(geometry), 'splits': split_info, 'geometry_source': src, 'freq': f_info, 'n_input': n, 'n_ok': n_ok,
        'n_retried_on_cpu': n_retry, 'ids_first': ids[:5],
        'output': {'preds.npy': {'shape': list(s.shape), 'dtype': str(s.dtype), 'sha256': sha256(out / 'preds.npy')},
                   'preds.npz': {'keys': ['s', 'f_hz', 'x_mm', 'ids', 'parameter_names']},
                   'layout': 's[n, k, 0, 0] = S11, s[n, k, 1, 0] = S21, s[n, k, 0, 1] = S12 = S21, s[n, k, 1, 1] = S22; '
                             'f_hz — Гц; порядок вариантов = порядок входного файла'},
        'model': {'runs': list(runs), 'weights': weights, 'n_members': len(pred.members),
                  'checkpoints': {p: sha256(Path(p)) for p in ck_files}},
        'timing': {'model_load_seconds': load_s, 'predict_seconds': predict_s, 'per_variant_ms': 1e3 * predict_s / n},
        'env': {'device': str(pred.device), 'gpu': torch.cuda.get_device_name(0) if pred.device.type == 'cuda' else None,
                'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version()},
        'git': git_state(),
        'command': ' '.join(sys.argv),
    }
    if truth is not None:
        tz = np.load(truth)
        s_true = tz['s']
        ck(s_true.shape == s.shape, f'эталон {list(s_true.shape)} той же формы')
        info['metrics'] = ref.response_metrics(s_true, s)
        err = ref.per_sample_squared_error(s_true, s)
        info['metrics'].update({'best_id': ids[int(np.argmin(err))], 'worst_id': ids[int(np.argmax(err))]})
        print(f'  метрики на эталоне: {info["metrics"]}')
    if info['git']['dirty'] or not info['git']['tag']:
        print('  [WARN] код не зафиксирован тегом или есть незакоммиченные изменения — '
              'перед сдачей: git commit + git tag (см. docs/INFERENCE.md, раздел 6)')
    return _finish(ck, out, s, info, t_all)


def _finish(ck: Checks, out: Path, s, info: dict, t_all: float) -> dict:
    info.update({'checks': ck.items, 'all_ok': not ck.failed, 'total_seconds': time.perf_counter() - t_all})
    out.mkdir(parents=True, exist_ok=True)
    if ck.failed:
        for f in ('preds.npy', 'preds.npz'):        # частичный ответ сдавать нельзя
            (out / f).unlink(missing_ok=True)
    (out / 'report.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    if ck.failed:
        print(f'ОШИБКА: проверок не прошло {len(ck.failed)}, ответ НЕ записан. Подробности: {out / "report.json"}')
    else:
        print(f'ГОТОВО: {info["n_ok"]}/{info["n_input"]} вариантов -> {out / "preds.npy"} {list(s.shape)}; '
              f'отчёт {out / "report.json"}')
    return info


def make_dry_run(cache: Path, out: Path, splits: Path | None = None) -> None:
    """Внутренний тест в виде «как у организатора»: geometry.csv (с id и перемешанными столбцами), freq в ГГц, truth.npz."""
    c = D.load_cache(cache)
    sp = D.get_splits(len(c['X']), splits or cache / 'splits.json')
    te = D.fold_indices(sp, 0)[2]
    out.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(1).permutation(17)
    with open(out / 'geometry.csv', 'w', encoding='utf-8') as fh:
        fh.write('id,' + ','.join(NAMES[j] for j in order) + '\n')
        for i in te:
            fh.write(f'{i},' + ','.join(f'{c["X"][i, j]:.17g}' for j in order) + '\n')
    np.savetxt(out / 'freq_ghz.txt', c['f'] / 1e9, fmt='%.9f', header='f_ghz', comments='')
    np.savez(out / 'truth.npz', s=D.channels_to_s(c['Y'][te]), ids=te)
    print(f'Репетиция: {len(te)} вариантов -> {out} (geometry.csv, freq_ghz.txt, truth.npz)')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'make-dry-run':
        p = argparse.ArgumentParser(prog='closed_set make-dry-run')
        p.add_argument('--cache', type=Path, default=D.ROOT / 'data' / 'cache')
        p.add_argument('--splits', type=Path, default=None)
        p.add_argument('--out', type=Path, default=Path('dryrun'))
        a = p.parse_args(argv[1:])
        make_dry_run(a.cache, a.out, a.splits)
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', nargs='+', help='каталоги прогонов (все фолды, веса поровну)')
    g.add_argument('--ensemble', help='ensemble.json от evaluate.py')
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--freq', type=Path, default=None)
    p.add_argument('--freq-unit', choices=('auto', 'Hz', 'kHz', 'MHz', 'GHz'), default='auto')
    p.add_argument('--out', type=Path, default=Path('submission'))
    p.add_argument('--device', default='auto')
    p.add_argument('--write-s2p', action='store_true')
    p.add_argument('--expected-n', type=int, default=None, help='например 1000 для закрытой выборки')
    p.add_argument('--allow-out-of-range', action='store_true', help='не падать на размерах вне база ±0,05 мм')
    p.add_argument('--truth', type=Path, default=None, help='npz с s (N,2001,2,2) — для репетиции на своём тесте')
    p.add_argument('--splits', type=Path, default=None, help='data/cache/splits.json — положить в комплект сдачи')
    a = p.parse_args(argv)
    if a.ensemble:
        e = json.loads(Path(a.ensemble).read_text(encoding='utf-8'))
        runs, weights = e['runs'], e['weights']
    else:
        runs, weights = a.run, None
    info = run(runs, weights, a.geometry, a.out, a.freq, a.freq_unit, a.device, a.write_s2p,
               a.allow_out_of_range, a.expected_n, a.truth, a.splits)
    return 0 if info['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
