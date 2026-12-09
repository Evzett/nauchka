"""API «Лаборатории фильтра» (NAUC-12) по контракту docs/INTERFACE.md, раздел «API».

Запуск:
    $env:NAUC_RUNS = "runs\\cm"                         # каталог(и) прогонов через запятую, или
    $env:NAUC_ENSEMBLE = "reports\\cm\\ensemble.json"
    $env:NAUC_DEVICE = "cuda"                          # auto | cpu | cuda (по умолчанию auto)
    $env:NAUC_CACHE = "data\\cache"                     # для экрана «Сверка» (/api/samples); без него — 503
    python -m uvicorn src.service:app --host 127.0.0.1 --port 8000

Эндпоинты:
    GET  /api/meta                       параметры (имя, база, мин, макс), f_hz, модель, устройство, метрики на тесте
    POST /api/predict                    {"x": [[17]…], "spread": true} -> s11/s21/s22 (N×2001×[re,im]), spread_db, ms, out_of_range
    POST /api/predict.s2p                {"x": [17]} -> файл .s2p
    GET  /api/samples/{i|best|median|worst}   вариант внутреннего теста: x, s_true, s_pred, метрики
    POST /api/compare                    multipart: file=.s2p [, x=JSON] -> s_true, s_pred, ошибка по частоте, метрики
    POST /api/sensitivity                {"x": [17]} -> ∂|S21|дБ/∂размер, 17×2001 (дБ/мм)
    POST /api/coupling                   {"x": [17]} -> M 12×12, R1, R2, f0_ghz, fbw (только cm_residual)
    POST /api/tolerance, /api/inverse    501: модельная часть — NAUC-23 (Миша)
    GET  /health

Размеры в мм, порядок case01_reference.PARAMETER_NAMES. Комплексные значения — пары [re, im].
Вне база ±0,05 мм прогноз выдаётся, но вариант помечается в out_of_range: точность там не проверялась
(для закрытой выборки диапазон проверяется жёстко — src/closed_set.py).
"""
from __future__ import annotations


import json
import os
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import data as D
from .predict import Predictor, s2p_text

ref = D.ref
NAMES = list(ref.PARAMETER_NAMES)
MAX_BATCH = int(os.environ.get('NAUC_MAX_BATCH', '1000'))
SENS_STEP_MM = 0.002          # шаг центральной разности для /api/sensitivity


# ----------------------------------------------------------------------------- схемы запросов
class PredictRequest(BaseModel):
    x: list[float] | list[list[float]] = Field(..., description='17 размеров в мм или N×17')
    spread: bool = Field(False, description='вернуть разброс по фолдам spread_db (N×3×2001)')


class OneX(BaseModel):
    x: list[float] = Field(..., description='17 размеров в мм')


# ----------------------------------------------------------------------------- утилиты
def parse_x(x, max_n: int = MAX_BATCH) -> np.ndarray:
    """-> (N, 17) float64; NaN/Inf и неверная форма — 422; диапазон не проверяется (см. out_of_range)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[1] != 17 or len(a) == 0:
        raise HTTPException(422, f'ожидается 17 размеров или N×17, получено {list(a.shape)}')
    if len(a) > max_n:
        raise HTTPException(422, f'не больше {max_n} вариантов за запрос')
    if not np.isfinite(a).all():
        raise HTTPException(422, 'в размерах есть NaN/Inf')
    return a


def out_of_range(x: np.ndarray) -> tuple[list[bool], list[list[str]]]:
    bad = np.abs(x - D.BASE) > D.DX + 1e-9
    return bad.any(axis=1).tolist(), [[n for n, b in zip(NAMES, row) if b] for row in bad]


def ri(s: np.ndarray) -> list:
    """complex (..., F) -> [..., F, 2] списком."""
    return np.stack([s.real, s.imag], axis=-1).tolist()


def db(v: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(v), 1e-12))


def s_dict(s: np.ndarray) -> dict:
    """s (F, 2, 2) или (N, F, 2, 2) -> {s11, s21, s22} парами [re, im]."""
    return {'s11': ri(s[..., 0, 0]), 's21': ri(s[..., 1, 0]), 's22': ri(s[..., 1, 1])}


def sample_metrics(s_true: np.ndarray, s_pred: np.ndarray) -> dict:
    """Метрики одного варианта. Официальный R² при N = 1 не определён (case01_reference -> None),
    поэтому r2 здесь — по частотам одного варианта: 1 − Σ|e|² / Σ|S − ⟨S⟩_f|², по S11, S21, S22."""
    t = s_true[None]
    p = s_pred[None]
    off = ref.response_metrics(t, p)
    tt, pp = t[0][..., [0, 1, 1], [0, 0, 1]], p[0][..., [0, 1, 1], [0, 0, 1]]
    den = float(np.sum(np.abs(tt - tt.mean(axis=0)) ** 2))
    return {'r2': 1 - float(np.sum(np.abs(pp - tt) ** 2)) / den if den else None,
            'r2_definition': 'по 2001 частоте одного варианта (официальный R² считается по выборке)',
            'magnitude_mae': off['magnitude_mae'],
            'sq_err': float(ref.per_sample_squared_error(t, p)[0])}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=D.ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_predictor_from_env() -> tuple[Predictor, dict]:
    device = os.environ.get('NAUC_DEVICE', 'auto')
    if os.environ.get('NAUC_ENSEMBLE'):
        e = json.loads(Path(os.environ['NAUC_ENSEMBLE']).read_text(encoding='utf-8'))
        runs, weights = e['runs'], e['weights']
    elif os.environ.get('NAUC_RUNS'):
        runs, weights = [r.strip() for r in os.environ['NAUC_RUNS'].split(',') if r.strip()], None
    else:
        raise RuntimeError('Задайте NAUC_RUNS (каталоги прогонов) или NAUC_ENSEMBLE (ensemble.json)')
    t = time.perf_counter()
    pred = Predictor.from_runs(runs, weights, device)
    return pred, {'runs': runs, 'weights': weights, 'load_seconds': time.perf_counter() - t}


def _run_test_metrics(runs) -> list[dict]:
    """Метрики на внутреннем тесте по КАЖДОМУ прогону ансамбля: summary.json (среднее фолдов),
    а если его нет (папка weights/ с отдельными фолдами) — fold*/metrics.json по фолдам."""
    out = []
    for r in runs:
        r = Path(r)
        item = {'run': str(r), 'test': None, 'folds': {}}
        if (r / 'summary.json').exists():
            sm = json.loads((r / 'summary.json').read_text(encoding='utf-8'))
            item['test'] = sm.get('test_fold_avg')
        for mp in sorted(r.glob('fold*/metrics.json')):
            m = json.loads(mp.read_text(encoding='utf-8'))
            item['folds'][mp.parent.name] = m.get('test')
        if item['test'] is None and len(item['folds']) == 1:
            item['test'] = next(iter(item['folds'].values()))
        out.append(item)
    return out


def resolve_splits(runs, cache: Path, explicit: Path | None) -> Path:
    """Сплит, на котором обучена модель: NAUC_SPLITS > <run>/splits.json > config.json['splits'] > <cache>/splits.json.
    Новый сплит НЕ создаётся: «Сверка» по чужому тесту показала бы варианты, которые модель видела при обучении."""
    cands = [explicit] if explicit else []
    for r in runs or []:
        r = Path(r)
        cands.append(r / 'splits.json')
        if (r / 'config.json').exists():
            cfg = json.loads((r / 'config.json').read_text(encoding='utf-8'))
            if cfg.get('splits'):
                sp = Path(cfg['splits'])
                cands += [sp, D.ROOT / sp, cache / sp.name]
    cands.append(cache / 'splits.json')
    for c in cands:
        if c is not None and Path(c).exists():
            return Path(c)
    raise HTTPException(503, 'не найден сплит модели (splits.json): задайте NAUC_SPLITS')


# ----------------------------------------------------------------------------- «Сверка»: внутренний тест
class TestSet:
    """Варианты внутреннего теста + прогноз текущей модели; ленивая загрузка при первом запросе."""

    def __init__(self, pred: Predictor, cache: Path, splits: Path):
        c = D.load_cache(cache)
        sp = json.loads(Path(splits).read_text(encoding='utf-8'))
        if sp['n'] != len(c['X']):
            raise HTTPException(503, f'сплит {splits} на {sp["n"]} вариантов, а в кэше {len(c["X"])}')
        self.splits = str(splits)
        self.idx = D.fold_indices(sp, 0)[2]
        self.files = c['meta'].get('files')
        self.x = c['X'][self.idx]
        self.s_true = D.channels_to_s(c['Y'][self.idx])
        self.s_pred = D.channels_to_s(pred.predict_channels(self.x))
        self.err = ref.per_sample_squared_error(self.s_true, self.s_pred)
        self.order = np.argsort(self.err)
        self.metrics = ref.response_metrics(self.s_true, self.s_pred)

    def pick(self, key: str) -> int:
        if key == 'best':
            return int(self.order[0])
        if key == 'worst':
            return int(self.order[-1])
        if key == 'median':
            return int(self.order[len(self.order) // 2])
        try:
            i = int(key)
        except ValueError as exc:
            raise HTTPException(404, 'ожидается номер, best, median или worst') from exc
        if not 0 <= i < len(self.idx):
            raise HTTPException(404, f'номер варианта теста 0…{len(self.idx) - 1}')
        return i


# ----------------------------------------------------------------------------- приложение
def create_app(predictor: Predictor | None = None, info: dict | None = None,
               cache: str | Path | None = None, splits: str | Path | None = None) -> FastAPI:
    state: dict = {'pred': predictor, 'info': info or {}, 'lock': threading.Lock(), 'test': None,
                   'cache': Path(cache or os.environ.get('NAUC_CACHE', D.ROOT / 'data' / 'cache')),
                   'splits': Path(splits) if splits else (Path(os.environ['NAUC_SPLITS']) if os.environ.get('NAUC_SPLITS') else None)}

    @asynccontextmanager
    async def lifespan(_app):
        if state['pred'] is None:
            state['pred'], state['info'] = load_predictor_from_env()
        state['pred'].predict(D.BASE[None])          # прогрев (CUDA-контекст, кэши cuBLAS)
        yield

    app = FastAPI(title='Лаборатория фильтра: API суррогатной модели', version='1.0', lifespan=lifespan)
    # Фронтенд при разработке живёт на другом порту (Vite 5173 и т.п.) — без CORS браузер блокирует запросы.
    # NAUC_CORS_ORIGINS: через запятую; по умолчанию любые localhost/127.0.0.1.
    from fastapi.middleware.cors import CORSMiddleware
    origins = [o.strip() for o in os.environ.get('NAUC_CORS_ORIGINS', '').split(',') if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins,
                       allow_origin_regex=None if origins else r'https?://(localhost|127\.0\.0\.1)(:\d+)?',
                       allow_methods=['*'], allow_headers=['*'], expose_headers=['X-Out-Of-Range'])
    f_hz = D.frequency_grid()
    commit = _git_commit()

    def P() -> Predictor:
        return state['pred']

    def test_set() -> TestSet:
        if state['test'] is None:
            if not (state['cache'] / 'Y.npy').exists():
                raise HTTPException(503, f'нет кэша данных {state["cache"]} (NAUC_CACHE) — экран «Сверка» недоступен')
            with state['lock']:
                sp = resolve_splits(state['info'].get('runs'), state['cache'], state['splits'])
                state['test'] = TestSet(P(), state['cache'], sp)
        return state['test']

    @app.get('/health')
    def health():
        p = P()
        return {'status': 'ok' if p is not None else 'loading', 'device': str(p.device) if p else None,
                'n_models': len(p.members) if p else 0, 'commit': commit, **state['info']}

    @app.get('/api/meta')
    def meta():
        p = P()
        names = sorted({m.meta['model_name'] for m, _ in p.members})
        return {
            'params': [{'name': n, 'base': float(b), 'min': float(b - D.DX), 'max': float(b + D.DX)}
                       for n, b in zip(NAMES, D.BASE)],
            'f_hz': f_hz.tolist(),
            'model': {'names': names, 'n_members': len(p.members), 'runs': state['info'].get('runs'),
                      'weights': state['info'].get('weights'), 'commit': commit},
            'device': str(p.device),
            'gpu': torch.cuda.get_device_name(0) if p.device.type == 'cuda' else None,
            'metrics': _run_test_metrics(state['info'].get('runs') or []),
            'em_seconds_per_variant': 300.0,
        }

    @app.post('/api/predict')
    def predict(req: PredictRequest):
        x = parse_x(req.x)
        oor, oor_params = out_of_range(x)
        t = time.perf_counter()
        with state['lock']:                       # один GPU — запросы по очереди
            if req.spread:
                ym = P().predict_members(x, check_bounds=False)                 # (M, N, F, 6)
                y = np.tensordot(P().weights, ym, axes=1)
            else:
                ym, y = None, P().predict_channels(x, check_bounds=False)
        ms = 1e3 * (time.perf_counter() - t)
        if not np.isfinite(y).all():
            raise HTTPException(500, 'в прогнозе NaN/Inf')
        s = D.channels_to_s(y)
        res = {**s_dict(s), 'ms': ms, 'out_of_range': oor, 'out_of_range_params': oor_params}
        if req.spread:
            sm = D.channels_to_s(ym)                                            # (M, N, F, 2, 2)
            mags = np.stack([db(sm[..., 0, 0]), db(sm[..., 1, 0]), db(sm[..., 1, 1])], axis=2)   # (M, N, 3, F)
            w = P().weights[:, None, None, None]                                  # веса ансамбля, Σw = 1
            mean = np.sum(w * mags, axis=0)
            res['spread_db'] = np.sqrt(np.sum(w * (mags - mean) ** 2, axis=0)).tolist()
            res['spread_definition'] = ('взвешенное весами ансамбля СКО |S| в дБ по его моделям (фолдам), '
                                        'порядок S11, S21, S22; 0 для одной модели')
        return res

    @app.post('/api/predict.s2p')
    def predict_s2p(req: OneX):
        x = parse_x(req.x, max_n=1)
        with state['lock']:
            s = D.channels_to_s(P().predict_channels(x, check_bounds=False))
        return Response(s2p_text(x[0], s[0], f_hz), media_type='text/plain; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="prediction.s2p"',
                                 'X-Out-Of-Range': str(out_of_range(x)[0][0]).lower()})

    @app.get('/api/samples/{key}')
    def samples(key: str):
        ts = test_set()
        i = ts.pick(key)
        rank = int(np.where(ts.order == i)[0][0])
        return {'i': i, 'sample_id': int(ts.idx[i]),
                'file': ts.files[int(ts.idx[i])] if ts.files else None,
                'rank': rank, 'n_test': len(ts.idx), 'x': ts.x[i].tolist(),
                's_true': s_dict(ts.s_true[i]), 's_pred': s_dict(ts.s_pred[i]),
                **sample_metrics(ts.s_true[i], ts.s_pred[i]),
                'test_metrics': ts.metrics}

    @app.post('/api/compare')
    async def compare(file: UploadFile = File(...), x: str | None = Form(None)):
        raw = await file.read()
        # ignore_cleanup_errors: на Windows scikit-rf оставляет битый файл открытым — иначе 500 при удалении папки
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / 'upload.s2p'
            path.write_bytes(raw)
            try:
                f, s_true = ref.read_s2p(path)
                ref.validate_frequency_grid(f)
                xv = parse_x(json.loads(x)) if x else ref.read_geometry(path, check_bounds=False)[None]
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 — scikit-rf на битом файле бросает IndexError и др.: это 422, не 500
                raise HTTPException(422, f'файл .s2p не прочитан: {type(exc).__name__}: {exc}') from exc
        with state['lock']:
            s_pred = D.channels_to_s(P().predict_channels(xv, check_bounds=False))[0]
        e = np.abs(s_pred - s_true)
        return {'x': xv[0].tolist(), 'out_of_range': out_of_range(xv)[0][0], 'f_hz': f_hz.tolist(),
                's_true': s_dict(s_true), 's_pred': s_dict(s_pred),
                'error': {'s11': e[:, 0, 0].tolist(), 's21': e[:, 1, 0].tolist(), 's22': e[:, 1, 1].tolist()},
                'error_db': {'s11': (db(s_pred[:, 0, 0]) - db(s_true[:, 0, 0])).tolist(),
                             's21': (db(s_pred[:, 1, 0]) - db(s_true[:, 1, 0])).tolist(),
                             's22': (db(s_pred[:, 1, 1]) - db(s_true[:, 1, 1])).tolist()},
                **sample_metrics(s_true, s_pred)}

    @app.post('/api/sensitivity')
    def sensitivity(req: OneX):
        x0 = parse_x(req.x, max_n=1)[0]
        h = SENS_STEP_MM
        xs = np.concatenate([x0 + h * np.eye(17), x0 - h * np.eye(17)])
        t = time.perf_counter()
        with state['lock']:
            s = D.channels_to_s(P().predict_channels(xs, check_bounds=False))
        g = (db(s[:17, :, 1, 0]) - db(s[17:, :, 1, 0])) / (2 * h)               # (17, F), дБ/мм
        return {'matrix': g.tolist(), 'params': NAMES, 'units': 'дБ/мм (∂|S21|дБ/∂размер)',
                'step_mm': h, 'ms': 1e3 * (time.perf_counter() - t)}

    @app.post('/api/coupling')
    def coupling(req: OneX):
        x = parse_x(req.x, max_n=1)
        p = P()
        k = int(np.argmax(p.weights))
        model = p.members[k][0]
        if not hasattr(model, '_matrix'):
            raise HTTPException(501, f'матрица связей есть только у cm_residual, а модель — {model.meta["model_name"]}')
        from .models.coupling_matrix import N_THETA
        xn = D.normalize_x(x, check_bounds=False)
        with state['lock'], torch.no_grad():
            feats = torch.as_tensor(D.make_features(xn, model.meta['features']), dtype=torch.float32, device=p.device)
            d = model.net(feats)
            theta = model.theta0 + model.cm_scale * d[:, :N_THETA]
            m, r1, r2, g = model._matrix(theta.to(model.rdtype))
            f0 = float(model.f0_ref * (1 + model.fbw_ref * model.df0.double()))
            fbw = float(torch.exp(model.log_fbw))
        return {'M': m[0].cpu().numpy().tolist(), 'R1': float(r1[0]), 'R2': float(r2[0]), 'loss_g': float(g[0]),
                'f0_ghz': f0, 'fbw': fbw, 'member': k, 'n_members': len(p.members),
                'note': 'матрица одной модели ансамбля (с наибольшим весом): у фолдов могут отличаться знаки '
                        'перекрёстных связей, поэтому матрицы не усредняются'}

    @app.post('/api/tolerance')
    def tolerance():
        raise HTTPException(501, 'модельная часть допусков Монте-Карло — NAUC-23 (Миша); API подключит её')

    @app.post('/api/inverse')
    def inverse():
        raise HTTPException(501, 'модельная часть подбора размеров — NAUC-23 (Миша); API подключит её')

    return app


app = create_app()   # модель грузится при старте uvicorn (lifespan) по NAUC_RUNS / NAUC_ENSEMBLE
