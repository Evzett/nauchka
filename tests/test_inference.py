"""Тесты инференса (NAUC-12, NAUC-20) на маленькой модели, обученной на синтетике за секунды.

    python -m pytest tests -q
"""
from __future__ import annotations

import json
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


# ----------------------------------------------------------------------------- API (контракт docs/INTERFACE.md)
@pytest.fixture(scope='session')
def cache_dir(tmp_path_factory) -> Path:
    """Кэш с теми же 200 синтетическими вариантами, на которых обучен run_dir: для /api/samples."""
    d = tmp_path_factory.mktemp('cache')
    ds = D.make_synthetic(200, seed=0)
    np.save(d / 'X.npy', ds['X'])
    np.save(d / 'Y.npy', ds['Y'])
    np.save(d / 'f.npy', ds['f'])
    (d / 'meta.json').write_text(json.dumps({'files': [f'sample_{i:05d}.s2p' for i in range(200)]}))
    return d


@pytest.fixture(scope='session')
def client(predictor, run_dir, cache_dir):
    from fastapi.testclient import TestClient
    from src.service import create_app
    (cache_dir / 'splits.json').write_text(json.dumps(D.make_splits(200)))   # сплит, на котором учился run_dir (synthetic)
    with TestClient(create_app(predictor, {'runs': [str(run_dir)], 'weights': None}, cache=cache_dir)) as c:
        yield c


def _c(pairs):
    a = np.asarray(pairs)
    return a[..., 0] + 1j * a[..., 1]


def test_health_meta(client):
    assert client.get('/health').json()['n_models'] == 5
    m = client.get('/api/meta').json()
    assert [p['name'] for p in m['params']] == list(ref.PARAMETER_NAMES)
    assert m['params'][0]['max'] == pytest.approx(D.BASE[0] + 0.05) and len(m['f_hz']) == 2001
    assert m['model']['names'] == ['svd_ridge'] and m['metrics'][0]['test']['r2'] is not None and len(m['metrics'][0]['folds']) == 5


def test_predict_matches_predictor(client, predictor):
    x = _x(3)
    r = client.post('/api/predict', json={'x': x.tolist()}).json()
    s = predictor.predict(x)
    assert np.asarray(r['s11']).shape == (3, 2001, 2)
    for key, (i, j) in {'s11': (0, 0), 's21': (1, 0), 's22': (1, 1)}.items():
        assert np.allclose(_c(r[key]), s[..., i, j], atol=1e-12)
    assert r['out_of_range'] == [False] * 3 and r['ms'] > 0 and 'spread_db' not in r


def test_predict_single_vector_and_spread(client, predictor):
    x = _x(1, seed=4)[0]
    r = client.post('/api/predict', json={'x': x.tolist(), 'spread': True}).json()
    assert np.allclose(_c(r['s21'])[0], predictor.predict(x[None])[0, :, 1, 0], atol=1e-12)
    sp = np.asarray(r['spread_db'])
    assert sp.shape == (1, 3, 2001) and (sp >= 0).all() and sp.max() > 0


def test_predict_out_of_range_flagged_not_rejected(client):
    x = D.BASE.copy()
    x[0] += 0.08
    r = client.post('/api/predict', json={'x': [x.tolist(), D.BASE.tolist()]})
    assert r.status_code == 200
    assert r.json()['out_of_range'] == [True, False] and r.json()['out_of_range_params'][0] == ['cavity_l1']


@pytest.mark.parametrize('body', [
    {'x': D.BASE.tolist()[:16]},
    {'x': [[1.0] * 17] * 1001},
    {},
])
def test_predict_rejects_bad_input(client, body):
    assert client.post('/api/predict', json=body).status_code == 422


def test_predict_s2p_roundtrip(client, tmp_path, predictor):
    x = _x(1, seed=5)[0]
    r = client.post('/api/predict.s2p', json={'x': x.tolist()})
    assert r.status_code == 200 and r.headers['content-type'].startswith('text/plain')
    p = tmp_path / 'one.s2p'
    p.write_bytes(r.content)
    xr, fr, sr = ref.read_sample(p)
    assert np.allclose(xr, x, atol=1e-12) and np.abs(sr - predictor.predict(x[None])[0]).max() < 1e-9


def test_samples(client, predictor):
    best, worst = client.get('/api/samples/best').json(), client.get('/api/samples/worst').json()
    med = client.get('/api/samples/median').json()
    assert best['sq_err'] <= med['sq_err'] <= worst['sq_err'] and worst['rank'] == worst['n_test'] - 1
    one = client.get('/api/samples/0').json()
    assert np.allclose(_c(one['s_pred']['s21']), predictor.predict(np.asarray([one['x']]))[0, :, 1, 0], atol=1e-9)
    assert client.get('/api/samples/99999').status_code == 404


def test_compare(client, tmp_path, predictor):
    from src.checkdata import write_fake_s2p
    X, S = write_fake_s2p(tmp_path / 'up', 1, seed=9)
    content = (tmp_path / 'up' / 'sample_00000.s2p').read_bytes()
    r = client.post('/api/compare', files={'file': ('a.s2p', content)}).json()
    assert np.allclose(r['x'], X[0]) and np.allclose(_c(r['s_true']['s21']), S[0, :, 1, 0], atol=1e-12)
    assert len(r['error']['s21']) == 2001 and r['magnitude_mae'] > 0
    bad = client.post('/api/compare', files={'file': ('b.s2p', b'garbage')})
    assert bad.status_code == 422


def test_cors_for_frontend_dev_server(client):
    r = client.options('/api/predict', headers={'Origin': 'http://localhost:5173', 'Access-Control-Request-Method': 'POST'})
    assert r.headers.get('access-control-allow-origin') == 'http://localhost:5173'
    r = client.get('/api/meta', headers={'Origin': 'http://evil.example'})
    assert 'access-control-allow-origin' not in r.headers


def test_compare_broken_s2p_is_422(client):
    for content in (b'', b'! Parameters = {}\n# GHz S RI R 50.0\n1 2 3\n', b'# GHz S RI R 50.0\n'):
        assert client.post('/api/compare', files={'file': ('b.s2p', content)}).status_code == 422


def test_spread_is_weighted(predictor):
    """Модель с нулевым весом не раздувает spread_db."""
    from fastapi.testclient import TestClient
    from src.predict import Predictor
    from src.service import create_app
    m0, m1 = predictor.members[0][0], predictor.members[1][0]
    only0 = Predictor([(m0, 1.0)], predictor.device)
    with_zero = Predictor([(m0, 1.0), (m1, 0.0)], predictor.device)
    x = D.BASE.tolist()
    with TestClient(create_app(only0, {'runs': []})) as c0, TestClient(create_app(with_zero, {'runs': []})) as c1:
        a = c0.post('/api/predict', json={'x': x, 'spread': True}).json()
        b = c1.post('/api/predict', json={'x': x, 'spread': True}).json()
    assert np.allclose(a['spread_db'], 0) and np.allclose(b['spread_db'], 0, atol=1e-9)
    assert np.allclose(_c(a['s21']), _c(b['s21']))


def test_sensitivity_and_stubs(client):
    r = client.post('/api/sensitivity', json={'x': D.BASE.tolist()}).json()
    assert np.asarray(r['matrix']).shape == (17, 2001) and np.isfinite(r['matrix']).all()
    assert client.post('/api/coupling', json={'x': D.BASE.tolist()}).status_code == 501   # ridge: матрицы нет
    assert client.post('/api/tolerance', json={}).status_code == 501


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
    (tmp_path / 'splits.json').write_text(json.dumps(D.make_splits(6000)))
    rc = closed_main(['--run', str(run_dir), '--geometry', str(tmp_path / 'geom.csv'), '--freq', str(tmp_path / 'freq.txt'),
                      '--out', str(out), '--device', 'cpu', '--expected-n', '50', '--write-s2p',
                      '--splits', str(tmp_path / 'splits.json')])
    assert rc == 0
    s = np.load(out / 'preds.npy')
    assert s.shape == (50, 2001, 2, 2) and s.dtype == np.complex128 and np.isfinite(s).all()
    assert np.allclose(s, predictor.predict(x))              # порядок строк = порядок входа, столбцы по именам
    rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert rep['all_ok'] and rep['n_ok'] == 50 and len(list((out / 's2p').glob('*.s2p'))) == 50
    assert (out / 's2p' / 'v0.s2p').exists()
    assert rep['splits']['n_test'] == 600 and (out / 'splits.json').exists()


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


def test_closed_set_allow_out_of_range(tmp_path, run_dir):
    x = _x(5)
    x[:, 0] += 0.08                                           # весь столбец вне диапазона (тот же порядок)
    np.save(tmp_path / 'oor.npy', x)
    out = tmp_path / 'sub'
    base = ['--run', str(run_dir), '--geometry', str(tmp_path / 'oor.npy'), '--out', str(out), '--device', 'cpu']
    assert closed_main(base) == 1 and not (out / 'preds.npy').exists()
    assert closed_main(base + ['--allow-out-of-range']) == 0
    assert np.load(out / 'preds.npy').shape == (5, 2001, 2, 2)


def test_checkdata_fake(tmp_path):
    from src.checkdata import check, write_fake_s2p
    truth = write_fake_s2p(tmp_path / 'raw', 12)
    rep = check(tmp_path / 'raw', tmp_path / 'cache', sample=12, truth=truth)
    assert rep['all_ok'] and rep['n_samples'] == 12
