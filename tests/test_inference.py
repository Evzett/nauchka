"""Тесты инференса (NAUC-12, NAUC-20) на маленькой модели, обученной на синтетике за секунды.

    python -m pytest tests -q
"""
from __future__ import annotations

import io
import json
import zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from src import data as D
from src.closed_set import main as closed_main
from src.closed_set import read_freq, read_geometry_any
from src.predict import Predictor

ref = D.ref


@pytest.fixture(scope='session')
def run_dir(tmp_path_factory) -> Path:
    """SVD + Ridge на 200 синтетических вариантах, 5 фолдов: быстро и детерминированно."""
    from src.train import build_parser, run
    out = tmp_path_factory.mktemp('runs')
    a = build_parser().parse_args([])
    for k, v in dict(model='svd_ridge', name='ridge', out=str(out), synthetic=200, folds='all', features='poly',
                     K=32, alpha=1e-4, device='cpu').items():
        setattr(a, k, v)
    run(a, log=lambda *x, **y: None)
    return out / 'ridge'


@pytest.fixture(scope='session')
def predictor(run_dir) -> Predictor:
    return Predictor.from_runs([str(run_dir)], device='cpu')


def _x(n, seed=0):
    return D.BASE + np.random.default_rng(seed).uniform(-D.DX, D.DX, (n, 17))


# ----------------------------------------------------------------------------- API
@pytest.fixture(scope='session')
def client(predictor):
    from fastapi.testclient import TestClient
    from src.service import create_app
    with TestClient(create_app(predictor, {'runs': ['test']})) as c:
        yield c


def test_health_info(client):
    h = client.get('/health').json()
    assert h['status'] == 'ok' and h['n_models'] == 5
    i = client.get('/info').json()
    assert i['parameter_names'] == list(ref.PARAMETER_NAMES) and i['n_frequencies'] == 2001


def test_predict_matches_predictor(client, predictor):
    x = _x(3)
    r = client.post('/predict', json={'x_mm': x.tolist()}).json()
    s = predictor.predict(x)
    assert r['n'] == 3 and len(r['f_hz']) == 2001
    for n, item in enumerate(r['results']):
        for key, (i, j) in {'S11': (0, 0), 'S21': (1, 0), 'S12': (0, 1), 'S22': (1, 1)}.items():
            got = np.asarray(item[key]['re']) + 1j * np.asarray(item[key]['im'])
            assert np.allclose(got, s[n, :, i, j], atol=1e-12)
        assert item['S12'] == item['S21']


def test_predict_by_names_any_order(client):
    x = _x(1, seed=3)[0]
    names = list(ref.PARAMETER_NAMES)
    params = {n: float(x[i]) for i, n in reversed(list(enumerate(names)))}
    a = client.post('/predict', json={'params': [params], 'include_freq': False}).json()
    b = client.post('/predict', json={'x_mm': [x.tolist()], 'include_freq': False}).json()
    assert a['results'] == b['results'] and 'f_hz' not in a


def test_predict_db_format(client):
    r = client.post('/predict', json={'x_mm': [D.BASE.tolist()], 'format': 'db'}).json()
    assert set(r['results'][0]['S21']) == {'db', 'phase_deg'}


@pytest.mark.parametrize('body', [
    {'x_mm': [[1.0] * 17]},                                   # вне диапазона
    {'x_mm': [D.BASE.tolist()[:16]]},                          # 16 параметров
    {'params': [{'cavity_l1': 15.2}]},                         # не все имена
    {},                                                        # пусто
    {'x_mm': [D.BASE.tolist()], 'params': [{}]},               # оба поля
])
def test_predict_rejects_bad_input(client, body):
    assert client.post('/predict', json=body).status_code == 422


def test_predict_s2p_roundtrip(client, tmp_path, predictor):
    x = _x(2, seed=5)
    one = client.post('/predict/s2p', json={'x_mm': [x[0].tolist()]})
    assert one.status_code == 200 and one.headers['content-type'].startswith('text/plain')
    p = tmp_path / 'one.s2p'
    p.write_bytes(one.content)
    xr, fr, sr = ref.read_sample(p)
    assert np.allclose(xr, x[0], atol=1e-12) and np.abs(sr - predictor.predict(x[:1])[0]).max() < 1e-9
    many = client.post('/predict/s2p', json={'x_mm': x.tolist()})
    assert sorted(zipfile.ZipFile(io.BytesIO(many.content)).namelist()) == ['pred_00000.s2p', 'pred_00001.s2p']


# ----------------------------------------------------------------------------- закрытая выборка
def _write_inputs(tmp: Path, x: np.ndarray):
    order = np.random.default_rng(2).permutation(17)
    names = list(ref.PARAMETER_NAMES)
    with open(tmp / 'geom.csv', 'w', encoding='utf-8') as fh:
        fh.write('id;' + ';'.join(names[j] for j in order) + '\n')
        for i, row in enumerate(x):
            fh.write(f'v{i};' + ';'.join(f'{row[j]:.17g}' for j in order) + '\n')
    np.savetxt(tmp / 'freq.txt', ref.reference_grid() / 1e9, fmt='%.9f', header='f_ghz', comments='')


def test_geometry_formats_agree(tmp_path):
    x = _x(4, seed=7)
    _write_inputs(tmp_path, x)
    np.save(tmp_path / 'g.npy', x)
    np.savetxt(tmp_path / 'g.txt', x, fmt='%.17g')
    (tmp_path / 'g.json').write_text(json.dumps([dict(zip(ref.PARAMETER_NAMES, r)) for r in x.tolist()]))
    for name in ('geom.csv', 'g.npy', 'g.txt', 'g.json'):
        got, ids, _ = read_geometry_any(tmp_path / name)
        assert np.array_equal(got, x), name
    f, info = read_freq(tmp_path / 'freq.txt')
    assert info['unit'] == 'GHz' and np.allclose(f, ref.reference_grid(), atol=1.0)


def test_closed_set_end_to_end(tmp_path, run_dir, predictor):
    x = _x(50, seed=11)
    _write_inputs(tmp_path, x)
    out = tmp_path / 'sub'
    rc = closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'geom.csv'), '--freq', str(tmp_path / 'freq.txt'),
                      '--out', str(out), '--device', 'cpu', '--expected-n', '50', '--write-s2p'])
    assert rc == 0
    s = np.load(out / 'preds.npy')
    assert s.shape == (50, 2001, 2, 2) and s.dtype == np.complex128 and np.isfinite(s).all()
    assert np.allclose(s, predictor.predict(x))              # порядок строк = порядок входа, столбцы по именам
    rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert rep['all_ok'] and rep['n_ok'] == 50 and len(list((out / 's2p').glob('*.s2p'))) == 50
    assert (out / 's2p' / 'v0.s2p').exists()


def test_closed_set_refuses_bad_input(tmp_path, run_dir):
    x = _x(5)
    x[2, 0] += 1.0                                            # вне диапазона
    np.save(tmp_path / 'bad.npy', x)
    out = tmp_path / 'sub'
    assert closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'bad.npy'), '--out', str(out), '--device', 'cpu']) == 1
    assert not (out / 'preds.npy').exists()
    np.save(tmp_path / 'ok.npy', _x(5))
    np.savetxt(tmp_path / 'f.txt', ref.reference_grid()[::-1])  # неверный порядок частот
    assert closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'ok.npy'), '--freq', str(tmp_path / 'f.txt'),
                        '--out', str(out), '--device', 'cpu']) == 1
    assert not (out / 'preds.npy').exists()
    swapped = _x(5)[:, ::-1].copy()                           # столбцы в обратном порядке без заголовка
    np.save(tmp_path / 'swap.npy', swapped)
    assert closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'swap.npy'), '--out', str(out), '--device', 'cpu']) == 1
    assert closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'ok.npy'), '--out', str(out),
                        '--device', 'cpu', '--expected-n', '1000']) == 1


def test_checkdata_fake(tmp_path):
    from src.checkdata import check, write_fake_s2p
    truth = write_fake_s2p(tmp_path / 'raw', 12)
    rep = check(tmp_path / 'raw', tmp_path / 'cache', sample=12, truth=truth)
    assert rep['all_ok'] and rep['n_samples'] == 12
