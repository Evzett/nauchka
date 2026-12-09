"""Обучение любой модели на едином 5-fold сплите + отложенный внутренний тест.

AdamW + warmup -> CosineAnnealingLR (по шагам) + EMA весов; лучший EMA-чекпоинт по val r2.
Весь датасет лежит на GPU (6000×2001×6 float32 ≈ 0.29 ГБ), батчи — индексами, без DataLoader.

Примеры:
    python -m src.train --self-check
    python -m src.train --model svd_resmlp --cache data/cache --folds all --name svd_k128 --K 128
    python -m src.train --model deeponet  --cache data/cache --folds 0   --name don_s32 --ff-sigma 32
    python -m src.train --model svd_ridge --cache data/cache --folds all --name ridge --features poly
    python -m src.train --model svd_resmlp --synthetic 600 --epochs 30 --name smoke

Результат: runs/<name>/{config.json, fold{k}/model.pt|model.npz, fold{k}/metrics.json,
fold{k}/test_preds.npy, oof_preds.npy, test_preds.npy, summary.json}
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .losses import composite_loss, quick_metrics
from .models import MODEL_NAMES, PHYS_ONLY, SKLEARN_MODELS, build_model

ROOT = Path(__file__).resolve().parents[1]

MODEL_KEYS = ('K', 'width', 'depth', 'dropout', 'act', 'p', 'trunk_width', 'trunk_depth', 'ff_kind', 'ff_n',
              'ff_sigma', 'ff_max', 'ff_learnable', 'channels', 'n_up', 'blocks_per_stage', 'n_poles',
              'residual_rank', 'sigma0', 'alpha', 'cm_scale', 'prefit_steps', 'prefit_starts_steps', 'prefit_candidates',
              'solve_dtype', 'gp_opt_n', 'gp_restarts')


# ----------------------------------------------------------------------------- утилиты
def get_device(name: str = 'auto') -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    """Экспоненциальное среднее весов; буферы (POD-базис, y_mean) копируются как есть."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))        # быстрый прогрев EMA в начале
        for pe, pm in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(pm.detach(), 1 - d)
        for be, bm in zip(self.model.buffers(), model.buffers()):
            be.copy_(bm)


@torch.no_grad()
def predict_tensor(model, x: torch.Tensor, target_mode: str, bs: int = 256) -> torch.Tensor:
    """Прогноз в физических каналах (N, F, 6), float32 на том же устройстве."""
    model.eval()
    out = [D.decode_target(model(x[i:i + bs]), target_mode) for i in range(0, len(x), bs)]
    return torch.cat(out)


def ref_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Официальные метрики через case01_reference (float64)."""
    return D.ref.response_metrics(D.channels_to_s(y_true), D.channels_to_s(y_pred))


def model_cfg(args) -> dict:
    return {k: getattr(args, k) for k in MODEL_KEYS if getattr(args, k, None) is not None}


# ----------------------------------------------------------------------------- один фолд (torch)
def train_fold_torch(args, k: int, feats: torch.Tensor, Y: torch.Tensor, tr, va, te, f_norm, out_dir: Path,
                     device, log=print) -> dict:
    seed_everything(args.seed + k)
    cfg = model_cfg(args)
    model = build_model(args.model, feats.shape[1], f_norm, D.N_FREQ, cfg).to(device)
    info = {}
    if hasattr(model, 'init_from_data'):
        info = model.init_from_data(D.encode_target(Y[tr], args.target), x_train=feats[tr]) or {}
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f'[fold {k}] {args.model}: {n_params/1e6:.2f}M параметров {info}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(tr) / args.bs)
    total = args.epochs * steps_per_epoch
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total - warm), eta_min=args.lr * args.lr_min_ratio),
    ], milestones=[warm])
    ema = EMA(model, args.ema)

    tr_t = torch.as_tensor(tr, device=device)
    best = {'r2': -float('inf'), 'epoch': -1}
    history = []
    ckpt_path = out_dir / 'model.pt'
    sync(device)
    t0 = time.perf_counter()
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        agg = {}
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            pred = D.decode_target(model(feats[idx]), args.target)
            loss, parts = composite_loss(pred, Y[idx], args.lam_mag, args.lam_df, args.lam_pass)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            ema.update(model, step)
            step += 1
            for key, v in parts.items():
                agg[key] = agg.get(key, 0.0) + float(v) * len(idx)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            pv = predict_tensor(ema.model, feats[va], args.target)
            m = quick_metrics(pv, Y[va])
            row = {'epoch': epoch, **{key: v / len(tr) for key, v in agg.items()},
                   'val_r2': m['r2'], 'val_mag_mae': m['magnitude_mae'], 'lr': sched.get_last_lr()[0]}
            history.append(row)
            if m['r2'] > best['r2']:
                best = {'r2': m['r2'], 'epoch': epoch}
                torch.save(make_checkpoint(args, ema.model, feats.shape[1], f_norm), ckpt_path)
            log(f'[fold {k}] ep {epoch:4d} loss_mse {row["mse"]:.3e} val r2 {m["r2"]:.6f} '
                f'mag_mae {m["magnitude_mae"]:.5f} (best {best["r2"]:.6f} @ {best["epoch"]})')
            if args.patience and epoch - best['epoch'] >= args.patience:
                log(f'[fold {k}] ранняя остановка')
                break
    sync(device)
    train_s = time.perf_counter() - t0

    best_model = load_model(ckpt_path, device)
    pv = predict_tensor(best_model, feats[va], args.target).cpu().numpy()
    pt = predict_tensor(best_model, feats[te], args.target).cpu().numpy()
    return {'val_pred': pv, 'test_pred': pt, 'train_seconds': train_s, 'best': best, 'history': history,
            'init_info': info, 'n_params': n_params}


def make_checkpoint(args, model, in_dim, f_norm) -> dict:
    return {'model_name': args.model, 'cfg': model_cfg(args), 'in_dim': in_dim, 'features': args.features,
            'target_mode': args.target, 'f_norm': np.asarray(f_norm), 'state_dict': model.state_dict()}


def load_model(path: Path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck['model_name'], ck['in_dim'], ck['f_norm'], D.N_FREQ, ck['cfg']).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    model.meta = {k: ck[k] for k in ('model_name', 'features', 'target_mode')}
    return model


# ----------------------------------------------------------------------------- один фолд (sklearn)
def train_fold_sklearn(args, k, feats_np, Y_np, tr, va, te, out_dir: Path, log=print) -> dict:
    model = build_model(args.model, feats_np.shape[1], None, D.N_FREQ, model_cfg(args))
    t0 = time.perf_counter()
    info = model.fit(feats_np[tr], D.encode_target(Y_np[tr], args.target))
    train_s = time.perf_counter() - t0
    import joblib
    joblib.dump({'model': model, 'meta': {'model_name': args.model, 'features': args.features,
                                          'target_mode': args.target}}, out_dir / 'model.joblib')
    pv = D.decode_target(model.predict(feats_np[va]), args.target)
    pt = D.decode_target(model.predict(feats_np[te]), args.target)
    log(f'[fold {k}] {args.model} {info} за {train_s:.1f} с')
    return {'val_pred': pv, 'test_pred': pt, 'train_seconds': train_s, 'best': {}, 'history': [],
            'init_info': info, 'n_params': int(model.basis.size)}


# ----------------------------------------------------------------------------- запуск
def run(args, log=print) -> dict:
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    data_cfg = {'synthetic': args.synthetic, 'synthetic_seed': args.synthetic_seed, 'cache': args.cache}

    t0 = time.perf_counter()
    ds = D.load_dataset(data_cfg)
    X_mm, Y_np = ds['X'], ds['Y']
    feats64 = D.make_features(D.normalize_x(X_mm), args.features)   # float64 -> только потом float32
    split_path = None if args.synthetic else (Path(args.splits) if args.splits else Path(args.cache) / 'splits.json')
    splits = D.get_splits(len(X_mm), split_path, n_folds=args.n_folds, test_frac=args.test_frac, seed=args.split_seed)
    prep_s = time.perf_counter() - t0
    f_norm = D.normalized_frequency(ds['f'])

    cfg_dump = {**vars(args), 'data': data_cfg, 'device_used': str(device),
                'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                'torch': torch.__version__, 'numpy': np.__version__}
    # параметры сплита — из реально использованного файла, а не из аргументов по умолчанию
    # (при --splits аргументы --test-frac/--n-folds/--split-seed не применяются)
    cfg_dump.update({'test_frac': splits['test_frac'], 'n_folds': splits['n_folds'], 'split_seed': splits['seed'],
                     'splits': str(split_path) if split_path else None,
                     'n_test': int(sum(1 for v in splits['fold_id'] if v < 0))})
    if split_path is not None:   # прогон самодостаточен: API и «Сверка» берут тест из папки прогона
        (out / 'splits.json').write_text(json.dumps(splits), encoding='utf-8')
    (out / 'config.json').write_text(json.dumps(cfg_dump, ensure_ascii=False, indent=2), encoding='utf-8')

    folds = list(range(splits['n_folds'])) if args.folds == 'all' else [int(v) for v in args.folds.split(',')]
    is_torch = args.model not in SKLEARN_MODELS
    if is_torch:
        sync(device)
        t1 = time.perf_counter()
        feats = torch.as_tensor(feats64, dtype=torch.float32, device=device)
        Y = torch.as_tensor(Y_np, dtype=torch.float32, device=device)
        sync(device)
        prep_s += time.perf_counter() - t1

    oof = np.full(Y_np.shape, np.nan, dtype=np.float32)
    test_preds, summary = [], {'folds': {}}
    for k in folds:
        tr, va, te = D.fold_indices(splits, k)
        fdir = out / f'fold{k}'
        fdir.mkdir(exist_ok=True)
        if is_torch:
            res = train_fold_torch(args, k, feats, Y, tr, va, te, f_norm, fdir, device, log)
        else:
            res = train_fold_sklearn(args, k, feats64, Y_np, tr, va, te, fdir, log)
        oof[va] = res['val_pred']
        test_preds.append(res['test_pred'])
        np.save(fdir / 'test_preds.npy', res['test_pred'].astype(np.float32))
        m = {'val': ref_metrics(Y_np[va], res['val_pred']), 'test': ref_metrics(Y_np[te], res['test_pred']),
             'train_seconds': res['train_seconds'], 'best': res['best'], 'init_info': res['init_info'],
             'n_params': res['n_params'], 'history': res['history']}
        (fdir / 'metrics.json').write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding='utf-8')
        summary['folds'][k] = {key: m[key] for key in ('val', 'test', 'train_seconds')}
        log(f'[fold {k}] VAL {m["val"]}  TEST {m["test"]}')

    np.save(out / 'oof_preds.npy', oof)
    te_idx = D.fold_indices(splits, 0)[2]
    test_mean = np.mean(test_preds, axis=0).astype(np.float32)
    np.save(out / 'test_preds.npy', test_mean)
    np.save(out / 'test_idx.npy', te_idx)
    summary.update({'model': args.model, 'prep_seconds': prep_s, 'n_folds_run': len(folds),
                    'test_fold_avg': ref_metrics(Y_np[te_idx], test_mean)})
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'ИТОГ {args.name}: тест (среднее по {len(folds)} фолдам) {summary["test_fold_avg"]}')
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--self-check', action='store_true', help='проверки на синтетике и выход')
    p.add_argument('--model', choices=MODEL_NAMES, default='svd_resmlp',
                   help='svd_resmlp | deeponet | cnn1d | neuro_tf | cm_residual | svd_ridge | svd_gp')
    p.add_argument('--name', default=None, help='имя прогона (по умолчанию = model)')
    p.add_argument('--out', default=str(ROOT / 'runs'))
    p.add_argument('--cache', default=str(ROOT / 'data' / 'cache'))
    p.add_argument('--splits', default='', help='свой файл сплита (по умолчанию <cache>/splits.json); если файла нет — создаётся с --test-frac')
    p.add_argument('--synthetic', type=int, default=0, help='N синтетических примеров вместо кэша')
    p.add_argument('--synthetic-seed', type=int, default=0)
    p.add_argument('--folds', default='0', help="'all' или '0,1'")
    p.add_argument('--n-folds', type=int, default=5)
    p.add_argument('--test-frac', type=float, default=0.1)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--features', choices=D.FEATURE_MODES, default='raw')
    p.add_argument('--target', choices=D.TARGET_MODES, default='phys')
    # оптимизация
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr-min-ratio', type=float, default=1e-2)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--warmup', type=float, default=0.03)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--patience', type=int, default=0, help='0 = без ранней остановки')
    # лосс
    p.add_argument('--lam-mag', type=float, default=0.1)
    p.add_argument('--lam-df', type=float, default=1.0)
    p.add_argument('--lam-pass', type=float, default=0.1)
    # гиперпараметры моделей (None = значение по умолчанию в классе)
    for key, typ in (('K', int), ('width', int), ('depth', int), ('dropout', float), ('p', int),
                     ('trunk_width', int), ('trunk_depth', int), ('ff_n', int), ('ff_sigma', float),
                     ('ff_max', float), ('channels', int), ('n_up', int), ('blocks_per_stage', int),
                     ('n_poles', int), ('residual_rank', int), ('sigma0', float), ('alpha', float),
                     ('cm_scale', float), ('prefit_steps', int), ('prefit_starts_steps', int), ('prefit_candidates', int),
                     ('gp_opt_n', int), ('gp_restarts', int)):
        p.add_argument('--' + key.replace('_', '-'), dest=key, type=typ, default=None)
    p.add_argument('--act', choices=('silu', 'gelu'), default=None)
    p.add_argument('--solve-dtype', dest='solve_dtype', choices=('complex64', 'complex128'), default=None)
    p.add_argument('--ff-kind', dest='ff_kind', choices=('random', 'sinusoidal'), default=None)
    p.add_argument('--ff-learnable', dest='ff_learnable', action='store_true', default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.model in PHYS_ONLY and args.target != 'phys':
        raise SystemExit(f'{args.model} учится только с --target phys')
    if args.self_check:
        from .selfcheck import run_self_check
        run_self_check()
        return
    args.name = args.name or args.model
    run(args)


if __name__ == '__main__':
    main()
