"""Замер скорости прогноза на CPU и GPU (NAUC-12): 1 вариант и пакет из 1000.

    python -m src.bench --run runs/cm --out reports/speed.json
    python -m src.bench --ensemble reports/ensemble.json --devices cpu cuda --batch 1000

Методика (раздел 4.3 приложения кейса):
  * время прогноза одного варианта — от массива 17 размеров в мм до готового complex S (1, 2001, 2, 2):
    нормировка, все модели/фолды предиктора, сборка S с S12 = S21; медиана и p95 по `--repeats` повторам
    после 20 прогревочных; на GPU перед остановкой таймера `torch.cuda.synchronize()`;
  * пакет — `--batch` вариантов одним вызовом, медиана по `--batch-repeats` повторам после 1 прогрева;
  * загрузка модели в замер не входит, указана отдельно (`model_load_seconds`);
  * сравнение — с 5 минутами на один электродинамический расчёт (i9-14900KF, данные куратора).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .predict import Predictor
from .train import sync

EM_SECONDS = 300.0   # электродинамический расчёт одного варианта, i9-14900KF (куратор)


def _cpu_name() -> str:
    if platform.system() == 'Windows':
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def bench_device(runs, weights, device: str, repeats: int, batch: int, batch_repeats: int) -> dict:
    dev = torch.device(device)
    t0 = time.perf_counter()
    pred = Predictor.from_runs(runs, weights, dev)
    sync(dev)
    load_s = time.perf_counter() - t0
    rng = np.random.default_rng(0)
    x1 = D.BASE + rng.uniform(-D.DX, D.DX, (1, D.N_PARAMS))
    xb = D.BASE + rng.uniform(-D.DX, D.DX, (batch, D.N_PARAMS))

    def timed(x):
        sync(dev)
        t = time.perf_counter()
        s = pred.predict(x)
        sync(dev)
        return time.perf_counter() - t, s

    for _ in range(20):
        timed(x1)
    single = np.array([timed(x1)[0] for _ in range(repeats)])
    timed(xb)                                     # прогрев на размере пакета
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    batch_times = []
    for _ in range(batch_repeats):
        dt, s = timed(xb)
        batch_times.append(dt)
    assert s.shape == (batch, D.N_FREQ, 2, 2) and np.isfinite(s).all()
    bt = float(np.median(batch_times))
    med = float(np.median(single))
    return {
        'device': str(dev),
        'hardware': torch.cuda.get_device_name(0) if dev.type == 'cuda' else _cpu_name(),
        'torch_threads': torch.get_num_threads() if dev.type == 'cpu' else None,
        'n_models_in_predictor': len(pred.members),
        'model_load_seconds': load_s,
        'single_ms_median': 1e3 * med, 'single_ms_p95': 1e3 * float(np.percentile(single, 95)),
        'single_ms_min': 1e3 * float(single.min()), 'single_repeats': repeats,
        'batch_size': batch, 'batch_seconds_median': bt, 'batch_repeats': batch_repeats,
        'batch_per_sample_ms': 1e3 * bt / batch, 'batch_throughput_per_s': batch / bt,
        'gpu_peak_mem_mb': torch.cuda.max_memory_allocated() / 2**20 if dev.type == 'cuda' else None,
        'speedup_single_vs_em': EM_SECONDS / med,
        'speedup_batch_vs_em': EM_SECONDS / (bt / batch),
        'em_time_for_batch_hours': EM_SECONDS * batch / 3600,
    }


def run(runs, weights, devices, repeats=200, batch=1000, batch_repeats=5) -> dict:
    res = {'runs': runs, 'weights': weights, 'em_seconds_per_variant': EM_SECONDS,
           'em_reference': 'электродинамический расчёт ~5 мин на вариант, Intel Core i9-14900KF (данные куратора)',
           'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
           'os': platform.platform(), 'cpu': _cpu_name(), 'cpu_count': os.cpu_count(),
           'note': ('время = нормировка 17 размеров + все модели/фолды + сборка complex S (N,2001,2,2), '
                    'S12 = S21; загрузка модели не входит (model_load_seconds); на GPU с cuda.synchronize'),
           'results': []}
    for d in devices:
        if d.startswith('cuda') and not torch.cuda.is_available():
            print(f'[{d}] пропущен: CUDA недоступна')
            continue
        r = bench_device(runs, weights, d, repeats, batch, batch_repeats)
        print(f'[{d}] {r["hardware"]}: 1 вариант {r["single_ms_median"]:.2f} мс (p95 {r["single_ms_p95"]:.2f}), '
              f'пакет {batch}: {r["batch_seconds_median"]:.3f} с ({r["batch_per_sample_ms"]:.3f} мс/вариант); '
              f'ускорение к ЭМ-расчёту: x{r["speedup_single_vs_em"]:,.0f} (1 вариант), '
              f'x{r["speedup_batch_vs_em"]:,.0f} (пакет)')
        res['results'].append(r)
    return res


def to_markdown(res: dict) -> str:
    b = res['results'][0]['batch_size'] if res['results'] else 1000
    lines = [f'| Устройство | Загрузка модели, с | 1 вариант, мс (медиана / p95) | Пакет {b}, с | мс/вариант в пакете | '
             f'Ускорение 1 вар. | Ускорение в пакете |', '|---|---|---|---|---|---|---|']
    for r in res['results']:
        lines.append(f'| {r["device"]} ({r["hardware"]}) | {r["model_load_seconds"]:.2f} | '
                     f'{r["single_ms_median"]:.2f} / {r["single_ms_p95"]:.2f} | {r["batch_seconds_median"]:.3f} | '
                     f'{r["batch_per_sample_ms"]:.3f} | ×{r["speedup_single_vs_em"]:,.0f} | ×{r["speedup_batch_vs_em"]:,.0f} |')
    em_h = 300 * b / 3600
    lines.append(f'\nЭлектродинамический расчёт: ~5 мин на вариант (i9-14900KF), {b} вариантов ≈ {em_h:.0f} ч.')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', nargs='+')
    g.add_argument('--ensemble')
    p.add_argument('--devices', nargs='+', default=['cpu', 'cuda'])
    p.add_argument('--repeats', type=int, default=200)
    p.add_argument('--batch', type=int, default=1000)
    p.add_argument('--batch-repeats', type=int, default=5)
    p.add_argument('--out', type=Path, default=Path('reports/speed.json'))
    a = p.parse_args(argv)
    if a.ensemble:
        e = json.loads(Path(a.ensemble).read_text(encoding='utf-8'))
        runs, weights = e['runs'], e['weights']
    else:
        runs, weights = a.run, None
    res = run(runs, weights, a.devices, a.repeats, a.batch, a.batch_repeats)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    md = to_markdown(res)
    a.out.with_suffix('.md').write_text(md + '\n', encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
