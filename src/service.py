"""HTTP-сервис прогноза S-параметров (NAUC-12): FastAPI-обёртка над src/predict.py.

Запуск:
    set NAUC_RUNS=runs\\cm                 # каталог(и) прогонов через запятую, или
    set NAUC_ENSEMBLE=reports\\cm\\ensemble.json
    set NAUC_DEVICE=cuda                  # auto | cpu | cuda (по умолчанию auto)
    python -m uvicorn src.service:app --host 127.0.0.1 --port 8000

Эндпоинты:
    GET  /health           — модель загружена, устройство, коммит
    GET  /info             — порядок и диапазоны 17 параметров, сетка частот, формат ответа
    POST /predict          — JSON: S11, S21, S12, S22 (Re/Im) на 2001 точке для 1..N вариантов
    POST /predict/s2p      — Touchstone .s2p (1 вариант) или .zip (несколько)

Вход (любой из двух видов):
    {"x_mm": [[15.1984, 16.8424, ...17 чисел...], ...]}                 # порядок PARAMETER_NAMES
    {"params": [{"cavity_l1": 15.1984, ..., "iris_h310": 3.97}, ...]}   # по именам, порядок не важен
Размеры в мм, каждый в пределах база ±0,05 мм (проверка case01_reference.validate_geometry).
"""
from __future__ import annotations

import io
import os
import subprocess
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, model_validator

from . import data as D
from .predict import Predictor, s2p_text

MAX_BATCH = int(os.environ.get('NAUC_MAX_BATCH', '1000'))
NAMES = list(D.ref.PARAMETER_NAMES)


class PredictRequest(BaseModel):
    x_mm: list[list[float]] | None = Field(None, description='N×17, мм, порядок PARAMETER_NAMES')
    params: list[dict[str, float]] | None = Field(None, description='N словарей {имя: мм}')
    include_freq: bool = Field(True, description='вернуть сетку частот f_hz')
    format: str = Field('ri', pattern='^(ri|db)$', description='ri: Re/Im; db: |S| в дБ и фаза в градусах')

    @model_validator(mode='after')
    def _one_of(self):
        if (self.x_mm is None) == (self.params is None):
            raise ValueError('нужно ровно одно из полей: x_mm или params')
        return self

    def geometry(self) -> np.ndarray:
        if self.params is not None:
            rows = []
            for i, d in enumerate(self.params):
                missing = [n for n in NAMES if n not in d]
                extra = [k for k in d if k not in NAMES]
                if missing or extra:
                    raise ValueError(f'вариант {i}: нет {missing}, лишние {extra}')
                rows.append([d[n] for n in NAMES])
            x = np.asarray(rows, dtype=np.float64)
        else:
            x = np.asarray(self.x_mm, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 17 or len(x) == 0:
            raise ValueError(f'ожидается N×17 размеров, получено {list(x.shape)}')
        if len(x) > MAX_BATCH:
            raise ValueError(f'не больше {MAX_BATCH} вариантов за запрос (NAUC_MAX_BATCH)')
        D.ref.validate_geometry(x)          # NaN/Inf и база ±0,05 мм
        return x


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=D.ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_predictor_from_env() -> tuple[Predictor, dict]:
    device = os.environ.get('NAUC_DEVICE', 'auto')
    if os.environ.get('NAUC_ENSEMBLE'):
        import json
        e = json.loads(Path(os.environ['NAUC_ENSEMBLE']).read_text(encoding='utf-8'))
        runs, weights = e['runs'], e['weights']
    elif os.environ.get('NAUC_RUNS'):
        runs, weights = [r.strip() for r in os.environ['NAUC_RUNS'].split(',') if r.strip()], None
    else:
        raise RuntimeError('Задайте NAUC_RUNS (каталоги прогонов) или NAUC_ENSEMBLE (ensemble.json)')
    t = time.perf_counter()
    pred = Predictor.from_runs(runs, weights, device)
    return pred, {'runs': runs, 'weights': weights, 'load_seconds': time.perf_counter() - t}


def create_app(predictor: Predictor | None = None, info: dict | None = None) -> FastAPI:
    state: dict = {'pred': predictor, 'info': info or {}, 'lock': threading.Lock()}

    @asynccontextmanager
    async def lifespan(_app):
        if state['pred'] is None:
            state['pred'], state['info'] = load_predictor_from_env()
        state['pred'].predict(D.BASE[None])          # прогрев (CUDA-контекст, кэши cuBLAS)
        yield

    app = FastAPI(title='NAUC: суррогатная модель S-параметров СВЧ-фильтра', version='1.0', lifespan=lifespan)
    f_hz = D.frequency_grid()
    commit = _git_commit()

    def predict(req: PredictRequest):
        try:
            x = req.geometry()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        t = time.perf_counter()
        with state['lock']:                      # один GPU — запросы по очереди
            try:
                s = state['pred'].predict(x)
            except FloatingPointError as exc:
                raise HTTPException(500, str(exc)) from exc
        return x, s, 1e3 * (time.perf_counter() - t)

    @app.get('/health')
    def health():
        p = state['pred']
        return {'status': 'ok' if p is not None else 'loading', 'device': str(p.device) if p else None,
                'n_models': len(p.members) if p else 0, 'commit': commit, **state['info']}

    @app.get('/info')
    def info_():
        return {
            'parameter_names': NAMES, 'base_mm': D.BASE.tolist(), 'max_deviation_mm': D.DX,
            'n_frequencies': D.N_FREQ, 'f_min_hz': float(f_hz[0]), 'f_max_hz': float(f_hz[-1]),
            'output': {'ri': 'для каждого из S11, S21, S12, S22: {re: [2001], im: [2001]}; S12 = S21',
                       'db': 'для каждого из S11, S21, S12, S22: {db: 20·log10|S|, phase_deg}'},
            'max_batch': MAX_BATCH,
        }

    @app.post('/predict')
    def predict_json(req: PredictRequest):
        x, s, ms = predict(req)
        names = {'S11': (0, 0), 'S21': (1, 0), 'S12': (0, 1), 'S22': (1, 1)}
        out = []
        for si in s:
            item = {}
            for key, (i, j) in names.items():
                v = si[:, i, j]
                if req.format == 'ri':
                    item[key] = {'re': v.real.tolist(), 'im': v.imag.tolist()}
                else:
                    item[key] = {'db': (20 * np.log10(np.maximum(np.abs(v), 1e-15))).tolist(),
                                 'phase_deg': np.degrees(np.angle(v)).tolist()}
            out.append(item)
        res = {'n': len(x), 'elapsed_ms': ms, 'device': str(state['pred'].device), 'format': req.format,
               'parameter_names': NAMES, 'x_mm': x.tolist(), 'results': out}
        if req.include_freq:
            res['f_hz'] = f_hz.tolist()
        return res

    @app.post('/predict/s2p')
    def predict_s2p(req: PredictRequest):
        x, s, ms = predict(req)
        headers = {'X-Elapsed-Ms': f'{ms:.3f}'}
        if len(x) == 1:
            headers['Content-Disposition'] = 'attachment; filename="pred_00000.s2p"'
            return Response(s2p_text(x[0], s[0], f_hz), media_type='text/plain; charset=utf-8', headers=headers)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            for i in range(len(x)):
                z.writestr(f'pred_{i:05d}.s2p', s2p_text(x[i], s[i], f_hz))
        headers['Content-Disposition'] = 'attachment; filename="preds_s2p.zip"'
        return Response(buf.getvalue(), media_type='application/zip', headers=headers)

    return app


app = create_app()   # модель грузится при старте uvicorn (lifespan) по NAUC_RUNS / NAUC_ENSEMBLE
