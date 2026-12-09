"""Прогноз S-параметров по геометрии: CLI для закрытой проверки + замеры времени.

    # один прогон (усреднение по всем его фолдам):
    python -m src.predict --run runs/svd_k128 --input geometry.csv --out preds.npz
    # ансамбль с весами из evaluate.py:
    python -m src.predict --ensemble reports/ensemble.json --input geometry.npy --out preds.npz
    # замер времени (1 вариант и пакет):
    python -m src.predict --run runs/svd_k128 --benchmark

Вход: .npy (N, 17) или .csv (N строк × 17 чисел в мм, порядок как в case01_reference.PARAMETER_NAMES,
допускается строка заголовка с именами — тогда столбцы берутся по именам) или папка .s2p.
Частотную сетку можно передать (--freq f.npy, Гц): она проверяется на совпадение с сеткой кейса.
Выход .npz: s (N, 2001, 2, 2) complex128 в исходном масштабе (S12 = S21), f_hz (2001,) Гц, x_mm (N, 17).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .models import SVDRegressor
from .train import get_device, load_model, sync


class Predictor:
    """Набор моделей (фолды × прогоны) с весами; predict(x_mm) -> S (N, F, 2, 2) complex128."""

    def __init__(self, members: list[tuple[object, float]], device):
        self.members, self.device = members, device

    @classmethod
    def from_runs(cls, runs: list[str], weights: list[float] | None = None, device='auto') -> 'Predictor':
        device = get_device(device) if isinstance(device, str) else device
        weights = weights or [1.0 / len(runs)] * len(runs)
        members = []
        for run, w in zip(runs, weights):
            files = sorted(Path(run).glob('fold*/model.pt')) or sorted(Path(run).glob('fold*/model.joblib'))
            if not files:
                raise FileNotFoundError(f'В {run} нет fold*/model.pt|joblib')
            for fpath in files:
                members.append((_load_any(fpath, device), w / len(files)))
        return cls(members, device)

    @torch.no_grad()
    def predict_members(self, x_mm: np.ndarray, bs: int = 256, check_bounds: bool = True) -> np.ndarray:
        """Прогноз каждой модели отдельно: (M, N, F, 6) float64 — для полосы разброса по фолдам."""
        xn = D.normalize_x(x_mm, check_bounds=check_bounds)
        out = np.empty((len(self.members), len(xn), D.N_FREQ, D.N_CH), dtype=np.float64)
        for k, (model, _w) in enumerate(self.members):
            feats = D.make_features(xn, model.meta['features'])
            if isinstance(model, SVDRegressor):
                out[k] = D.decode_target(model.predict(feats), model.meta['target_mode'])
            else:
                xt = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
                out[k] = torch.cat([D.decode_target(model(xt[i:i + bs]), model.meta['target_mode'])
                                    for i in range(0, len(xt), bs)]).cpu().numpy()
        return out

    @property
    def weights(self) -> np.ndarray:
        return np.asarray([w for _, w in self.members], dtype=np.float64)

    @torch.no_grad()
    def predict_channels(self, x_mm: np.ndarray, bs: int = 256, check_bounds: bool = True) -> np.ndarray:
        # bs = 256: у cm_residual на пакет приходится bs×2001 систем 12×12 complex64 (~0.6 ГБ на A при 256),
        # при 1024 пик памяти > 4 ГБ — на 8-гигабайтной карте рядом с обучением не помещается.
        xn = D.normalize_x(x_mm, check_bounds=check_bounds)   # float64, проверка границ ±0.05 мм
        out = np.zeros((len(xn), D.N_FREQ, D.N_CH), dtype=np.float64)
        for model, w in self.members:
            feats = D.make_features(xn, model.meta['features'])
            if isinstance(model, SVDRegressor):
                y = D.decode_target(model.predict(feats), model.meta['target_mode'])
            else:
                xt = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
                y = torch.cat([D.decode_target(model(xt[i:i + bs]), model.meta['target_mode'])
                               for i in range(0, len(xt), bs)]).cpu().numpy()
            out += w * y
        return out

    def predict(self, x_mm: np.ndarray) -> np.ndarray:
        s = D.channels_to_s(self.predict_channels(x_mm))
        if not np.isfinite(s).all():
            raise FloatingPointError('В прогнозе NaN/Inf')
        return s


def _load_any(path: Path, device):
    if path.suffix == '.joblib':
        import joblib
        obj = joblib.load(path)          # только свои файлы: joblib = pickle
        m = obj['model']
        m.meta = obj['meta']
        return m
    return load_model(path, device)


def read_geometry_input(path: Path) -> np.ndarray:
    if path.is_dir():
        return np.stack([D.ref.read_geometry(p) for p in sorted(path.glob('*.s2p'))])
    if path.suffix == '.npy':
        return np.load(path).astype(np.float64)
    lines = path.read_text(encoding='utf-8-sig').strip().splitlines()
    sep = ';' if ';' in lines[0] else ','
    head = [h.strip() for h in lines[0].split(sep)]
    if set(D.ref.PARAMETER_NAMES) <= set(head):
        cols = [head.index(n) for n in D.ref.PARAMETER_NAMES]
        rows = [[float(v) for v in ln.split(sep)] for ln in lines[1:]]
        return np.asarray(rows, dtype=np.float64)[:, cols]
    return np.asarray([[float(v) for v in ln.split(sep)] for ln in lines], dtype=np.float64)


def s2p_text(x: np.ndarray, s: np.ndarray, f_hz: np.ndarray) -> str:
    """Один вариант в Touchstone того же формата, что и исходные данные (GHz, RI, 50 Ом).

    Файл читается обратно `case01_reference.read_sample` (проверено в tests/test_inference.py).
    """
    import io
    header = '; '.join(f'{n}={v:.17g}' for n, v in zip(D.ref.PARAMETER_NAMES, x))
    cols = s[:, [0, 1, 0, 1], [0, 0, 1, 1]]
    data = np.empty((len(f_hz), 9))
    data[:, 0] = np.asarray(f_hz) / 1e9
    data[:, 1::2], data[:, 2::2] = cols.real, cols.imag
    buf = io.StringIO()
    buf.write('! Parameters = {' + header + '}\n# GHz S RI R 50.0\n')
    buf.write('!freq ReS11 ImS11 ReS21 ImS21 ReS12 ImS12 ReS22 ImS22\n')
    np.savetxt(buf, data, fmt='%.12g')
    return buf.getvalue()


def write_s2p(out_dir: Path, x_mm: np.ndarray, s: np.ndarray, f_hz: np.ndarray, names: list[str] | None = None):
    """Сохранить прогнозы в Touchstone (GHz, RI): pred_00000.s2p … или <names[i]>.s2p."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (x, si) in enumerate(zip(x_mm, s)):
        name = names[i] if names else f'pred_{i:05d}'
        (out_dir / f'{name}.s2p').write_text(s2p_text(x, si, f_hz), encoding='utf-8')


def benchmark(runs, weights, device, repeats: int = 200, batch: int = 1000) -> dict:
    """Время: загрузка модели, 1 вариант (медиана), пакет. С синхронизацией CUDA."""
    t0 = time.perf_counter()
    pred = Predictor.from_runs(runs, weights, device)
    load_s = time.perf_counter() - t0
    rng = np.random.default_rng(0)
    x1 = D.BASE + rng.uniform(-D.DX, D.DX, (1, D.N_PARAMS))
    xb = D.BASE + rng.uniform(-D.DX, D.DX, (batch, D.N_PARAMS))
    for _ in range(20):
        pred.predict(x1)
    sync(pred.device)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        pred.predict(x1)
        sync(pred.device)
        times.append(time.perf_counter() - t)
    t = time.perf_counter()
    pred.predict(xb)
    sync(pred.device)
    batch_s = time.perf_counter() - t
    dev = pred.device
    return {
        'device': str(dev), 'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else None,
        'n_models_in_predictor': len(pred.members), 'model_load_seconds': load_s,
        'single_sample_ms_median': 1e3 * float(np.median(times)), 'single_sample_ms_p95': 1e3 * float(np.percentile(times, 95)),
        'repeats': repeats, 'batch_size': batch, 'batch_seconds': batch_s, 'per_sample_in_batch_ms': 1e3 * batch_s / batch,
        'note': 'время 1 варианта включает нормировку, все фолды/модели и сборку complex S (N,2001,2,2); загрузка модели не входит',
        'speedup_vs_em_5min': 300.0 / float(np.median(times)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', nargs='+', help='каталоги прогонов (веса поровну)')
    g.add_argument('--ensemble', help='ensemble.json от evaluate.py')
    p.add_argument('--input', type=Path)
    p.add_argument('--freq', type=Path, help='сетка частот, Гц (.npy) — проверяется на совпадение')
    p.add_argument('--out', type=Path, default=Path('preds.npz'))
    p.add_argument('--write-s2p', type=Path, default=None)
    p.add_argument('--device', default='auto')
    p.add_argument('--benchmark', action='store_true')
    a = p.parse_args(argv)
    if a.ensemble:
        e = json.loads(Path(a.ensemble).read_text(encoding='utf-8'))
        runs, weights = e['runs'], e['weights']
    else:
        runs, weights = a.run, None
    if a.benchmark:
        print(json.dumps(benchmark(runs, weights, a.device), ensure_ascii=False, indent=2))
        return
    if a.input is None:
        p.error('нужен --input (или --benchmark)')
    f_hz = D.frequency_grid()
    if a.freq is not None:
        f_hz = D.ref.validate_frequency_grid(np.load(a.freq))
    x = read_geometry_input(a.input)
    pred = Predictor.from_runs(runs, weights, a.device)
    t = time.perf_counter()
    s = pred.predict(x)
    sync(pred.device)
    dt = time.perf_counter() - t
    np.savez(a.out, s=s, f_hz=f_hz, x_mm=x)
    if a.write_s2p:
        write_s2p(a.write_s2p, x, s, f_hz)
    print(f'Готово: {len(x)} вариантов за {dt:.3f} с -> {a.out} (s: {s.shape}, complex128)')


if __name__ == '__main__':
    main()
