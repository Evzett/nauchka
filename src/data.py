"""Данные: .s2p -> кэш .npy, нормировка float64, признаки, сплиты, синтетика.

Единый формат целей во всём проекте: Y (N, 2001, 6) в каналах
(ReS11, ImS11, ReS21, ImS21, ReS22, ImS22), линейный масштаб. S12 = S21.

CLI:
    python -m src.data build-cache --raw data/raw --cache data/cache
    python -m src.data inspect --cache data/cache
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import case01_reference as ref  # noqa: E402

BASE = ref.BASE_VALUES_MM
DX = ref.MAX_DEVIATION_MM
N_FREQ = ref.N_FREQUENCIES
N_PARAMS = len(ref.PARAMETER_NAMES)
CHANNELS = ('ReS11', 'ImS11', 'ReS21', 'ImS21', 'ReS22', 'ImS22')
N_CH = len(CHANNELS)

FEATURE_MODES = ('raw', 'poly', 'full')
TARGET_MODES = ('phys', 'symasym')


# ----------------------------------------------------------------------------- сетка и нормировка
def frequency_grid() -> np.ndarray:
    """Частотная сетка кейса в Гц, (2001,) float64."""
    return ref.reference_grid()


def normalized_frequency(f_hz: np.ndarray | None = None) -> np.ndarray:
    """Частота в [-1, 1] (float64) для trunk-сетей и передаточных функций."""
    f = frequency_grid() if f_hz is None else np.asarray(f_hz, dtype=np.float64)
    return 2.0 * (f - f[0]) / (f[-1] - f[0]) - 1.0


def normalize_x(x_mm, *, check_bounds: bool = True) -> np.ndarray:
    """x_norm = (x - BASE) / 0.05 строго в float64 (в [-1, 1]).

    Перевод в float32 делать ТОЛЬКО после этой функции: отклонения ±0.05 мм
    на фоне ~17 мм теряют ~3 значащих цифры, если вычитать во float32.
    """
    x = ref.validate_geometry(x_mm, check_bounds=check_bounds)
    return (x - BASE) / DX


# ----------------------------------------------------------------------------- признаки
# Какие полости (1..6) примыкают к каждой диафрагме. Фильтр симметричный:
# резонатор k и 13-k лежат в полости min(k, 13-k).
IRIS_TO_CAVITIES = {
    'iris_h01': (1,), 'iris_h12': (1, 2), 'iris_h23': (2, 3), 'iris_h34': (3, 4),
    'iris_h45': (4, 5), 'iris_h56': (5, 6), 'iris_h67': (6,),
    'iris_h49': (4,), 'iris_h58': (5,), 'iris_h211': (2,), 'iris_h310': (3,),
}
_IDX = {name: i for i, name in enumerate(ref.PARAMETER_NAMES)}
PHYSICS_PAIRS = tuple(
    (_IDX[f'cavity_l{c}'], _IDX[iris]) for iris, cavs in IRIS_TO_CAVITIES.items() for c in cavs
)


def feature_dim(mode: str) -> int:
    if mode == 'raw':
        return N_PARAMS
    if mode == 'poly':
        return 2 * N_PARAMS + len(PHYSICS_PAIRS)
    if mode == 'full':
        return 2 * N_PARAMS + N_PARAMS * (N_PARAMS - 1) // 2
    raise ValueError(f'Неизвестный режим признаков: {mode}')


def make_features(x_norm: np.ndarray, mode: str = 'raw') -> np.ndarray:
    """Признаки из нормированной геометрии, float64, (N, feature_dim(mode)).

    raw  — 17 нормированных отклонений;
    poly — + квадраты + произведения «полость × соседняя диафрагма»;
    full — + квадраты + все попарные произведения.
    """
    x = np.atleast_2d(np.asarray(x_norm, dtype=np.float64))
    if mode == 'raw':
        return x
    parts = [x, x ** 2]
    if mode == 'poly':
        parts.append(np.stack([x[:, i] * x[:, j] for i, j in PHYSICS_PAIRS], axis=1))
    elif mode == 'full':
        iu, ju = np.triu_indices(N_PARAMS, 1)
        parts.append(x[:, iu] * x[:, ju])
    else:
        raise ValueError(f'Неизвестный режим признаков: {mode}')
    return np.concatenate(parts, axis=1)


# ----------------------------------------------------------------------------- цели
def s_to_channels(s: np.ndarray) -> np.ndarray:
    """(…, F, 2, 2) complex -> (…, F, 6) float64."""
    s = np.asarray(s)
    s11, s21, s22 = s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]
    return np.stack([s11.real, s11.imag, s21.real, s21.imag, s22.real, s22.imag], axis=-1)


def channels_to_s(y: np.ndarray) -> np.ndarray:
    """(…, F, 6) -> (…, F, 2, 2) complex128 c S12 = S21 (через ref.assemble_sparams)."""
    y = np.asarray(y, dtype=np.float64)
    return ref.assemble_sparams(y[..., 0] + 1j * y[..., 1], y[..., 2] + 1j * y[..., 3], y[..., 4] + 1j * y[..., 5])


def _cat(parts):
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts, axis=-1)
    import torch
    return torch.cat(parts, dim=-1)


def encode_target(y, mode: str = 'phys'):
    """Физические каналы -> внутреннее представление модели (numpy или torch).

    symasym: S_sym = (S11+S22)/2 и S_asym = (S11-S22)/2 вместо S11, S22.
    """
    if mode == 'phys':
        return y
    if mode == 'symasym':
        s11, s21, s22 = y[..., 0:2], y[..., 2:4], y[..., 4:6]
        return _cat([(s11 + s22) / 2, s21, (s11 - s22) / 2])
    raise ValueError(f'Неизвестный режим целей: {mode}')


def decode_target(z, mode: str = 'phys'):
    """Обратное к encode_target (numpy или torch)."""
    if mode == 'phys':
        return z
    if mode == 'symasym':
        sym, s21, asym = z[..., 0:2], z[..., 2:4], z[..., 4:6]
        return _cat([sym + asym, s21, sym - asym])
    raise ValueError(f'Неизвестный режим целей: {mode}')


# ----------------------------------------------------------------------------- кэш
def _read_one(path: str):
    try:
        x, _f, s = ref.read_sample(path)
        recip = float(np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])))
        return path, x, s_to_channels(s).astype(np.float32), recip, None
    except Exception as exc:  # noqa: BLE001 — собираем ошибки по всем файлам
        return path, None, None, None, f'{type(exc).__name__}: {exc}'


def build_cache(raw_dir: str | Path, cache_dir: str | Path, workers: int | None = None) -> dict:
    """Один раз прочитать все .s2p и сохранить X.npy (float64), Y.npy (float32), f.npy."""
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    files = sorted(str(p) for p in raw_dir.rglob('*.s2p'))
    if not files:
        raise FileNotFoundError(f'В {raw_dir} нет файлов .s2p')
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_read_one, files, chunksize=16))
    ok = [r for r in results if r[4] is None]
    errors = [{'file': r[0], 'error': r[4]} for r in results if r[4] is not None]
    X = np.stack([r[1] for r in ok]).astype(np.float64)
    Y = np.stack([r[2] for r in ok]).astype(np.float32)
    names = [Path(r[0]).name for r in ok]
    prep_s = time.perf_counter() - t0
    np.save(cache_dir / 'X.npy', X)
    np.save(cache_dir / 'Y.npy', Y)
    np.save(cache_dir / 'f.npy', frequency_grid())
    meta = {
        'n_samples': len(ok), 'n_failed': len(errors), 'errors': errors[:50],
        'files': names, 'prep_seconds': prep_s, 'workers': workers,
        'reciprocity_max_abs_S12_minus_S21': float(max(r[3] for r in ok)),
        'symmetry': analyze_symmetry(Y),
    }
    (cache_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return meta


def load_cache(cache_dir: str | Path) -> dict:
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / 'meta.json'
    return {
        'X': np.load(cache_dir / 'X.npy').astype(np.float64),
        'Y': np.load(cache_dir / 'Y.npy').astype(np.float32),
        'f': np.load(cache_dir / 'f.npy'),
        'meta': json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {},
    }


def analyze_symmetry(Y: np.ndarray) -> dict:
    """Насколько S11 близок к S22: решает, пробовать ли S_sym/S_asym."""
    y = np.asarray(Y, dtype=np.float64)
    s11 = y[..., 0] + 1j * y[..., 1]
    s22 = y[..., 4] + 1j * y[..., 5]
    asym = np.abs(s11 - s22)
    return {
        'rel_norm_S11_minus_S22': float(np.linalg.norm(s11 - s22) / np.linalg.norm(s11)),
        'mean_abs_S11_minus_S22': float(asym.mean()),
        'max_abs_S11_minus_S22': float(asym.max()),
        'mean_abs_S11': float(np.abs(s11).mean()),
    }


# ----------------------------------------------------------------------------- сплиты
def make_splits(n: int, n_folds: int = 5, test_frac: float = 0.1, seed: int = 42) -> dict:
    """Фиксированный отложенный тест + n_folds фолдов на остатке. Один на все модели."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    fold_id = np.full(n, -1, dtype=np.int64)
    for k, part in enumerate(np.array_split(perm[n_test:], n_folds)):
        fold_id[part] = k
    return {'n': n, 'n_folds': n_folds, 'test_frac': test_frac, 'seed': seed, 'fold_id': fold_id.tolist()}


def get_splits(n: int, path: Path | None, **kw) -> dict:
    """Загрузить splits.json, если он есть (и совпадает по n), иначе создать и сохранить."""
    if path is not None and path.exists():
        sp = json.loads(path.read_text(encoding='utf-8'))
        if sp['n'] != n:
            raise ValueError(f'{path}: сплит на {sp["n"]} примеров, а данных {n}')
        return sp
    sp = make_splits(n, **kw)
    if path is not None:
        path.write_text(json.dumps(sp), encoding='utf-8')
    return sp


def fold_indices(splits: dict, k: int):
    """(train, val, test) индексы для фолда k."""
    fid = np.asarray(splits['fold_id'])
    return np.where((fid >= 0) & (fid != k))[0], np.where(fid == k)[0], np.where(fid == -1)[0]


# ----------------------------------------------------------------------------- синтетика
# Модель матрицы связей (Cameron, N+2): 12 резонаторов + источник/нагрузка, топология кейса.
# Номинал — матрица из статьи Беляева и др. (Письма в ЖТФ, 2024): f0 = 12.73 ГГц,
# полоса 36 МГц по -1 дБ, Q0 = 6000. Чувствительности — оценка по физике волновода:
# ±0.05 мм длины полости ≈ ±18 МГц ≈ ±1 нормированная единица расстройки.
_F0 = 12.73e9
_FBW = 36e6 / 12.73e9
_Q0 = 6000.0
_MAIN = [1.05461, 0.668934, 0.594437, 0.507167, 0.422829, 0.671303]   # M12 … M67
_CROSS = {(4, 9): -0.05221, (5, 8): 0.044755, (2, 11): 0.011188, (3, 10): -0.01492}
_R_IN = 1.251899
_DETUNE = 1.0


def _coupling_matrix(xn: np.ndarray) -> np.ndarray:
    n = 12
    m = np.zeros((n + 2, n + 2))
    cav = xn[:6]
    for k in range(1, n + 1):
        c = min(k, 13 - k) - 1
        side = 1.0 if k <= 6 else -1.0
        m[k, k] = -_DETUNE * cav[c] + 0.02 * side * cav[c]   # лёгкая асимметрия -> S11 != S22
    iris_main = [_IDX[n_] for n_ in ('iris_h12', 'iris_h23', 'iris_h34', 'iris_h45', 'iris_h56', 'iris_h67')]
    for k in range(1, 7):                                     # k = 1..6 -> связи k,k+1 и зеркальная
        v = _MAIN[k - 1] * (1 + 0.06 * xn[iris_main[k - 1]])
        m[k, k + 1] = m[k + 1, k] = v
        if k < 6:
            a, b = 13 - k - 1, 13 - k
            m[a, b] = m[b, a] = v
    for (a, b), v0 in _CROSS.items():
        v = v0 * (1 + 0.08 * xn[_IDX[f'iris_h{a}{b}']])
        m[a, b] = m[b, a] = v
    r_in = _R_IN * (1 + 0.06 * xn[_IDX['iris_h01']])
    m[0, 1] = m[1, 0] = r_in
    m[n, n + 1] = m[n + 1, n] = r_in * (1 + 0.004 * xn[0])
    return m


def synthetic_sparams(x_mm: np.ndarray, loss: float = 1.0 / (_FBW * _Q0)) -> np.ndarray:
    """S-параметры (N, F, 2, 2) по модели матрицы связей. Пассивно, острые резонансы."""
    xn = normalize_x(x_mm)
    xn = np.atleast_2d(xn)
    f = frequency_grid()
    omega = (f / _F0 - _F0 / f) / _FBW
    fn = normalized_frequency(f)
    n = 12
    w = np.eye(n + 2)
    w[0, 0] = w[-1, -1] = 0
    r = np.zeros((n + 2, n + 2))
    r[0, 0] = r[-1, -1] = 1
    rhs = np.zeros((n + 2, 2), dtype=np.complex128)
    rhs[0, 0] = rhs[-1, 1] = 1
    out = np.empty((len(xn), len(f), 2, 2), dtype=np.complex128)
    for i, row in enumerate(xn):
        m = _coupling_matrix(row)
        a = m[None] + (omega - 1j * loss)[:, None, None] * w[None] - 1j * r[None]
        z = np.linalg.solve(a, np.broadcast_to(rhs, (len(f), n + 2, 2)))
        s11 = 1 + 2j * z[:, 0, 0]
        s21 = -2j * z[:, -1, 0]
        s22 = 1 + 2j * z[:, -1, 1]
        # фазы подводящих линий портов (как в ЭМ-расчёте с референсными плоскостями на фланцах)
        ph1, ph2 = 0.4 + 3.0 * fn, -0.3 + 2.8 * fn
        out[i] = ref.assemble_sparams(s11 * np.exp(-2j * ph1), s21 * np.exp(-1j * (ph1 + ph2)), s22 * np.exp(-2j * ph2))
    return out


def make_synthetic(n: int = 512, seed: int = 0) -> dict:
    """Детерминированный синтетический набор в формате кэша (для --self-check и отладки)."""
    rng = np.random.default_rng(seed)
    X = BASE + rng.uniform(-DX, DX, size=(n, N_PARAMS))
    Y = s_to_channels(synthetic_sparams(X)).astype(np.float32)
    return {'X': X, 'Y': Y, 'f': frequency_grid(), 'meta': {'synthetic': True, 'n_samples': n, 'seed': seed}}


def load_dataset(cfg: dict) -> dict:
    """Единая точка загрузки для train/evaluate: кэш или синтетика по конфигу."""
    if cfg.get('synthetic'):
        return make_synthetic(int(cfg['synthetic']), seed=int(cfg.get('synthetic_seed', 0)))
    return load_cache(cfg['cache'])


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build-cache', help='прочитать все .s2p в .npy')
    b.add_argument('--raw', required=True)
    b.add_argument('--cache', default='data/cache')
    b.add_argument('--workers', type=int, default=None)
    b.add_argument('--seed', type=int, default=42)
    i = sub.add_parser('inspect', help='сводка по кэшу')
    i.add_argument('--cache', default='data/cache')
    a = p.parse_args()
    if a.cmd == 'build-cache':
        meta = build_cache(a.raw, a.cache, a.workers)
        sp = get_splits(meta['n_samples'], Path(a.cache) / 'splits.json', seed=a.seed)
        print(json.dumps({k: v for k, v in meta.items() if k not in ('files', 'errors')}, ensure_ascii=False, indent=2))
        print(f'Сплит: тест {sum(1 for v in sp["fold_id"] if v < 0)}, фолдов {sp["n_folds"]}, seed {sp["seed"]}')
    else:
        d = load_cache(a.cache)
        print('X', d['X'].shape, 'Y', d['Y'].shape)
        print(json.dumps(analyze_symmetry(d['Y']), indent=2))


if __name__ == '__main__':
    main()
