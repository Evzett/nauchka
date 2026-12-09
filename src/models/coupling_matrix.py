"""Model 6 — Physics-Augmented: дифференцируемая матрица связей + нейросетевая невязка.

Сеть предсказывает параметры матрицы связей M(x) фиксированной топологии кейса
(12 резонаторов, основные связи k–k+1, перекрёстные 4–9, 5–8, 2–11, 3–10, входная/выходная
связь R1, R2, потери g), а S(f) считается аналитически (Cameron, N×N):

    A(Ω) = (Ω - j·g)·I - j·R + M,   R = diag(R1, 0, …, 0, R2),   Ω = (f/f0 - f0/f) / FBW
    S11 = 1 + 2j·R1·[A⁻¹]₁₁,  S22 = 1 + 2j·R2·[A⁻¹]_NN,  S21 = -2j·√(R1R2)·[A⁻¹]_N1

плюс фазы подводящих линий портов φ_p(f) = a_p + b_p·f_norm:
S11·e^{-2jφ1}, S22·e^{-2jφ2}, S21·e^{-j(φ1+φ2)}.
Резонансы, нули передачи, взаимность и пассивность (при g ≥ 0) получаются из физики,
а низкоранговая невязка ΔS(x, f) доучивает то, чего нет в модели (дисперсия связей, высшие типы волн).

init_from_data: «извлечение» базовой матрицы по номинальному варианту train-фолда
(ближайшему к BASE): оценка f0/FBW по полосе -3 дБ, фаз портов по внеполосному S11/S22,
мульти-старт по знакам 4 перекрёстных связей и знаку S21, затем уточнение Adam.
Только для --target phys.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .common import ResMLP

N_RES = 12
MAIN = [(k, k + 1) for k in range(1, N_RES)]                  # 11 основных связей (1-based)
CROSS = [(4, 9), (5, 8), (2, 11), (3, 10)]
# Стартовая матрица — синтезированная матрица связей ЭТОГО фильтра из статьи в приложении к кейсу:
# Беляев и др., Письма в ЖТФ, 2024, т. 50, вып. 15 (таблица «Матрица связи фильтра двенадцатого порядка»).
# f0 = 12.73 ГГц, полоса 36 МГц по уровню -1 дБ (FBW ≈ 0.283 %), Q0 = 6000.
# Перекрёстные связи: 4-9 и 3-10 емкостные (<0), 5-8 и 2-11 индуктивные (>0).
MAIN0 = [1.05461, 0.668934, 0.594437, 0.507167, 0.422829, 0.671303,
         0.423016, 0.507249, 0.594529, 0.669319, 1.054203]
CROSS0 = [0.05221, 0.044755, 0.011188, 0.01492]           # |M| для 4-9, 5-8, 2-11, 3-10
PAPER_SIGNS = (-1, 1, 1, -1)
R0 = 1.251899 ** 2                                        # R = M_S1²
F0_GHZ, FBW0, Q0 = 12.73, 36e6 / 12.73e9, 6000.0
G0 = 1.0 / (FBW0 * Q0)                                    # нормированные потери резонаторов ≈ 0.059
N_THETA = N_RES + len(MAIN) + len(CROSS) + 2 + 1               # diag, main, cross, R1, R2, g -> 30


def _soft_inv(y):
    return y + math.log(-math.expm1(-y))                        # обратная к softplus


class CouplingMatrixSurrogate(nn.Module):
    def __init__(self, in_dim: int, f_norm, f_hz=None, n_ch: int = 6, width: int = 256, depth: int = 4,
                 residual_rank: int = 32, cm_scale: float = 0.05, prefit_steps: int = 1500,
                 prefit_starts_steps: int = 250, prefit_candidates: int = 4, solve_dtype: str = 'complex64', **_):
        super().__init__()
        assert n_ch == 6
        f_norm = np.asarray(f_norm, dtype=np.float64)
        if f_hz is None:
            from ..data import frequency_grid
            f_hz = frequency_grid()
        self.register_buffer('f_ghz', torch.as_tensor(np.asarray(f_hz) / 1e9, dtype=torch.float64))
        self.register_buffer('fn', torch.as_tensor(f_norm, dtype=torch.float32))
        self.n_freq = len(f_norm)
        self.cdtype = getattr(torch, solve_dtype)
        self.rdtype = torch.float32 if self.cdtype == torch.complex64 else torch.float64
        self.prefit_steps, self.prefit_starts_steps = prefit_steps, prefit_starts_steps
        self.prefit_candidates = prefit_candidates
        # глобальные (общие для всех вариантов) параметры — уточняются при prefit и обучении
        self.theta0 = nn.Parameter(torch.zeros(N_THETA))
        # f0 = f0_ref·(1 + fbw_ref·df0): сдвиг в долях полосы, чтобы шаг оптимизатора был соизмерим с резонансами
        self.register_buffer('f0_ref', torch.tensor(F0_GHZ, dtype=torch.float64))
        self.register_buffer('fbw_ref', torch.tensor(FBW0, dtype=torch.float64))
        self.df0 = nn.Parameter(torch.tensor(0.0))
        self.log_fbw = nn.Parameter(torch.tensor(math.log(FBW0)))
        self.port = nn.Parameter(torch.zeros(4))                 # a1, b1, a2, b2
        self.cm_scale = cm_scale
        self.net = ResMLP(in_dim, N_THETA + 4, width, depth)      # Δθ(x) и Δфаз(x); стартует с нуля
        self.residual_rank = residual_rank
        if residual_rank:
            self.res_coef = ResMLP(in_dim, residual_rank, 128, 2)
            self.res_basis = nn.Parameter(torch.zeros(residual_rank, self.n_freq * 6))
            self.res_mean = nn.Parameter(torch.zeros(self.n_freq, 6))
        self._set_default_theta()

    # ------------------------------------------------------------------ параметризация
    @torch.no_grad()
    def _set_default_theta(self, cross_signs=PAPER_SIGNS):
        t = torch.zeros(N_THETA)
        o = N_RES
        t[o:o + len(MAIN)] = torch.tensor(MAIN0)
        o += len(MAIN)
        t[o:o + len(CROSS)] = torch.tensor([s * v for s, v in zip(cross_signs, CROSS0)])
        o += len(CROSS)
        t[o], t[o + 1] = _soft_inv(R0), _soft_inv(R0)
        t[o + 2] = _soft_inv(G0)
        self.theta0.copy_(t)

    def _matrix(self, theta):
        """theta (B, 30) -> A-матрица без частоты: K = M - jR (B, 12, 12), потери g (B,), R1, R2."""
        b = theta.shape[0]
        diag = theta[:, :N_RES]
        o = N_RES
        main = theta[:, o:o + len(MAIN)]
        o += len(MAIN)
        cross = theta[:, o:o + len(CROSS)]
        o += len(CROSS)
        r1, r2, g = F.softplus(theta[:, o]), F.softplus(theta[:, o + 1]), F.softplus(theta[:, o + 2])
        m = torch.zeros(b, N_RES, N_RES, dtype=theta.dtype, device=theta.device)
        idx = torch.arange(N_RES, device=theta.device)
        m[:, idx, idx] = diag
        for j, (p, q) in enumerate(MAIN):
            m[:, p - 1, q - 1] = main[:, j]
            m[:, q - 1, p - 1] = main[:, j]
        for j, (p, q) in enumerate(CROSS):
            m[:, p - 1, q - 1] = cross[:, j]
            m[:, q - 1, p - 1] = cross[:, j]
        return m, r1, r2, g

    def response(self, theta, port, df0, log_fbw, ports: bool = True):
        """theta (B,30), port (B,4), df0/log_fbw скаляр или (B,) -> y (B, F, 6) в физических каналах."""
        b = theta.shape[0]
        m, r1, r2, g = self._matrix(theta.to(self.rdtype))
        fg = self.f_ghz.to(self.rdtype)[None, :]
        f0 = (self.f0_ref * (1 + self.fbw_ref * df0.double())).to(self.rdtype).reshape(-1, 1)
        fbw = torch.exp(log_fbw.to(self.rdtype)).reshape(-1, 1)
        omega = (fg / f0 - f0 / fg) / fbw                                              # (B или 1, F)
        eye = torch.eye(N_RES, dtype=self.cdtype, device=theta.device)
        k = m.to(self.cdtype)
        k[:, 0, 0] = k[:, 0, 0] - 1j * r1.to(self.cdtype)
        k[:, -1, -1] = k[:, -1, -1] - 1j * r2.to(self.cdtype)
        lam = omega.to(self.cdtype) - 1j * g[:, None].to(self.cdtype)                  # (B, F)
        a = k[:, None] + lam[..., None, None] * eye                                    # (B, F, 12, 12)
        rhs = torch.zeros(N_RES, 2, dtype=self.cdtype, device=theta.device)
        rhs[0, 0] = 1
        rhs[-1, 1] = 1
        z = torch.linalg.solve(a, rhs.expand(b, self.n_freq, N_RES, 2))
        r1c, r2c = r1.to(self.cdtype)[:, None], r2.to(self.cdtype)[:, None]
        s11 = 1 + 2j * r1c * z[..., 0, 0]
        s22 = 1 + 2j * r2c * z[..., -1, 1]
        s21 = -2j * torch.sqrt(r1c * r2c) * z[..., -1, 0]
        if not ports:
            return torch.stack([s11.real, s11.imag, s21.real, s21.imag, s22.real, s22.imag], dim=-1).float()
        fn = self.fn.to(self.rdtype)
        ph1 = (port[:, 0:1] + port[:, 1:2] * fn).to(self.rdtype)
        ph2 = (port[:, 2:3] + port[:, 3:4] * fn).to(self.rdtype)
        s11 = s11 * torch.exp(-2j * ph1.to(self.cdtype))
        s22 = s22 * torch.exp(-2j * ph2.to(self.cdtype))
        s21 = s21 * torch.exp(-1j * (ph1 + ph2).to(self.cdtype))
        y = torch.stack([s11.real, s11.imag, s21.real, s21.imag, s22.real, s22.imag], dim=-1)
        return y.float()

    def forward(self, x):
        d = self.net(x)
        theta = self.theta0 + self.cm_scale * d[:, :N_THETA]
        port = self.port + self.cm_scale * d[:, N_THETA:]
        y = self.response(theta, port, self.df0, self.log_fbw)
        if self.residual_rank:
            y = y + self.res_mean + (self.res_coef(x) @ self.res_basis).view(-1, self.n_freq, 6)
        return y

    # ------------------------------------------------------------------ извлечение базовой матрицы
    @torch.enable_grad()
    def init_from_data(self, y_train: torch.Tensor, x_train: torch.Tensor | None = None, **_) -> dict:
        """Извлечь базовую матрицу связей по номинальному варианту train-фолда (ближайшему к BASE).

        Этап A: подгонка по модулям |S11|, |S21|, |S22| (не зависит от фаз портов),
                мульти-старт по 16 комбинациям знаков перекрёстных связей.
        Этап B: фазы портов — когерентный поиск наклона/сдвига S_data·conj(S_model).
        Этап C: совместное уточнение по комплексным S (официальная метрика R² — комплексная).
        """
        dev = self.theta0.device
        if x_train is None:
            return self._prefit_one(y_train, 0)
        # Мульти-кандидат: подгоняем базу по нескольким ближайшим к номиналу вариантам и берём ту,
        # что лучше описывает соседей (база, идеально подогнанная под один вариант, может оказаться
        # «эквивалентным», но плохо обобщающимся решением — так было на фолде 2).
        order = torch.argsort(x_train[:, :17].float().pow(2).sum(1))
        k = max(1, min(self.prefit_candidates, len(order)))
        nb = order[k:k + 64].tolist() or order[:k].tolist()
        y_nb = y_train[nb].to(dev).float()
        best = None
        for i0 in order[:k].tolist():
            info = self._prefit_one(y_train, i0)
            with torch.no_grad():
                yb = self.response(self.theta0[None], self.port[None], self.df0[None], self.log_fbw[None])[0]
                score = float(((yb[None] - y_nb) ** 2).mean())
            info['neighbors_mse'] = score
            if best is None or score < best[0]:
                best = (score, info, {n: b.detach().clone() for n, b in
                                      [('theta0', self.theta0), ('port', self.port), ('df0', self.df0),
                                       ('log_fbw', self.log_fbw), ('f0_ref', self.f0_ref), ('fbw_ref', self.fbw_ref)]})
        with torch.no_grad():
            for n, v in best[2].items():
                getattr(self, n).copy_(v)
        best[1]['prefit_candidates'] = k
        return best[1]

    def _prefit_one(self, y_train: torch.Tensor, i0: int) -> dict:
        dev = self.theta0.device
        y = y_train[i0].to(dev).float()
        yd = y.double()
        sd = [torch.complex(yd[:, 2 * c], yd[:, 2 * c + 1]) for c in range(3)]      # S11, S21, S22
        fg, fn = self.f_ghz.double(), self.fn.double()
        # полоса по уровню -1 дБ от минимальных потерь — как в статье (36 МГц у номинала)
        db21 = 20 * torch.log10(sd[1].abs() + 1e-15)
        pb = (db21 > db21.max() - 1).nonzero().flatten()
        f0, fbw = F0_GHZ, FBW0
        if len(pb) > 10:
            f_lo, f_hi = float(fg[pb[0]]), float(fg[pb[-1]])
            f0_est, fbw_est = math.sqrt(f_lo * f_hi), (f_hi - f_lo) / math.sqrt(f_lo * f_hi)
            if 0.5 * FBW0 < fbw_est < 2 * FBW0:                # иначе остаёмся на значениях статьи
                f0, fbw = f0_est, fbw_est
        self.f0_ref.fill_(f0)
        self.fbw_ref.fill_(fbw)
        mag_t = y.view(-1, 3, 2).pow(2).sum(-1).add(1e-12).sqrt()[None]             # (1, F, 3)

        def mag_loss(th, df, lf):
            ym = self.response(th, None, df, lf, ports=False)
            mag = ym.view(ym.shape[0], -1, 3, 2).pow(2).sum(-1).add(1e-12).sqrt()
            return ((mag - mag_t) ** 2).mean(dim=(1, 2))

        def fit(loss_fn, params, steps, lr):
            opt = torch.optim.Adam(params, lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                opt.zero_grad()
                loss_fn(*params).sum().backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                return loss_fn(*params)

        # Этап A
        starts = []
        for signs in itertools.product((-1, 1), repeat=4):
            self._set_default_theta(signs)
            starts.append(self.theta0.detach().clone())
        n = len(starts)
        th = torch.stack(starts).to(dev).requires_grad_(True)
        df = torch.zeros(n, device=dev, requires_grad=True)
        lf = torch.full((n,), math.log(fbw), device=dev, requires_grad=True)
        la = fit(mag_loss, [th, df, lf], self.prefit_starts_steps, 1e-2)
        best = int(torch.argmin(la))
        th = th[best:best + 1].detach().clone().requires_grad_(True)
        df = df[best:best + 1].detach().clone().requires_grad_(True)
        lf = lf[best:best + 1].detach().clone().requires_grad_(True)
        la_best = fit(mag_loss, [th, df, lf], self.prefit_steps, 3e-3)

        # Этап B: S_data ≈ S_model·e^{-2jφ}; φ = a + b·fn, перебор наклона b по сетке
        with torch.no_grad():
            ym = self.response(th, None, df, lf, ports=False)[0].double()
            sm = [torch.complex(ym[:, 2 * c], ym[:, 2 * c + 1]) for c in range(3)]
            slopes = torch.linspace(-60, 60, 4801, dtype=torch.float64, device=dev)

            def phase_fit(d, m):
                c = ((d * m.conj())[None, :] * torch.exp(2j * slopes[:, None] * fn[None, :])).sum(1)
                j = int(torch.argmax(c.abs()))
                return float(-torch.angle(c[j]) / 2), float(slopes[j])

            a1, b1 = phase_fit(sd[0], sm[0])
            a2, b2 = phase_fit(sd[2], sm[2])
            # знак S21 (a2 и a2+π дают одинаковые S22, но разный знак S21)
            rot = torch.exp(-1j * ((a1 + a2) + (b1 + b2) * fn))
            if float((sd[1] * (sm[1] * rot).conj()).sum().real) < 0:
                a2 += math.pi
        port = torch.tensor([[a1, b1, a2, b2]], device=dev, requires_grad=True)
        target = y[None]

        def cplx_loss(th_, po_, df_, lf_):
            return ((self.response(th_, po_, df_, lf_) - target) ** 2).mean(dim=(1, 2))

        # Этап C
        lc = fit(cplx_loss, [th, port, df, lf], self.prefit_steps, 2e-3)
        with torch.no_grad():
            self.theta0.copy_(th[0])
            self.port.copy_(port[0])
            self.df0.copy_(df[0])
            self.log_fbw.copy_(lf[0])
            yb = self.response(th, port, df, lf)[0]
            r2 = 1 - ((yb - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
        return {'prefit_sample': i0, 'prefit_mag_mse': float(la_best[0]), 'prefit_cplx_mse': float(lc[0]),
                'prefit_r2_on_sample': float(r2), 'f0_ghz': float(self.f0_ref * (1 + self.fbw_ref * self.df0.detach())),
                'fbw': float(torch.exp(self.log_fbw.detach())), 'stageA_start_losses': [float(la.min()), float(la.max())]}
