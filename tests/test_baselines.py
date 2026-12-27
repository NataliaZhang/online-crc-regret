"""The baselines (src/cc.py, src/rucc.py, src/coco.py, src/cost_ogd.py) and the empirical CVaR
(src/metrics.py), against the updates stated in the paper (Appendix A)."""
import numpy as np
import pytest

from src.cc import CC
from src.coco import COCO, project_ball
from src.cost_ogd import CostOGD
from src.metrics import empirical_cvar, empirical_cvar_grid, running_cvar
from src.rucc import RUCC


def test_cc_update():
    """lambda_{t+1} = lambda_t + eta (alpha - L_t(lambda_t)), not projected."""
    cc, lam = CC(0.05, 0.1, 0.3), 0.3
    for L in (0.0, 0.2, 1.0, 0.04, 0.9):
        lam = lam + 0.1 * (0.05 - L)
        assert cc.step(L) == pytest.approx(lam, abs=1e-15)


def test_rucc_update():
    """Algorithm 1 of Chen et al.: the iterate moves against the
    Rockafellar-Uryasev gap c_t + [r_t - c_t]_+/(1 - beta) - alpha; the
    threshold c_t is AdaGrad-FTRL over [R_min, R_max] from its midpoint; an
    iterate outside [lam_min, lam_max] observes R_min or R_max."""
    beta, alpha, step0, R_min, R_max = 0.8, 0.05, 0.2, 0.0, 1.0
    alg = RUCC(0.0, 1.0, R_min, R_max, alpha, beta, step0, lam_init=0.1)
    k = 1.0 / (1.0 - beta)
    lam, c, c0, q, hist = 0.1, 0.5, 0.5, max(1.0, beta / (1.0 - beta)) ** 2, []
    grid = np.linspace(R_min, R_max, 200_001)
    for loss in (0.0, 0.6, 0.9, 0.02, 0.3, 0.7, 0.0, 0.0):
        r = R_min if lam < 0.0 else R_max if lam > 1.0 else loss
        lam = lam - step0 * (c + k * max(r - c, 0.0) - alpha)
        q += (1.0 - (k if r > c else 0.0)) ** 2
        hist.append(r)
        obj = (np.sqrt(q) * (grid - c0) ** 2
               + (grid[:, None] + k * np.maximum(np.array(hist)[None, :] - grid[:, None], 0.0)).sum(axis=1))
        assert alg.step(loss) == pytest.approx(lam, abs=1e-12)
        c = alg.c
        assert c == pytest.approx(grid[np.argmin(obj)], abs=1e-4)


def test_coco_update():
    """COCO as run in the fraud experiment: the signed queue
    Q_t = Q_{t-1} + (L_t(x_t) - alpha), the direction
    h_t = grad f_t + rate exp(rate Q_t) grad L_t, the step
    eta_t = D / sqrt(2 (G0 + sum ||h_s||^2)), and projection onto the ball."""
    rng = np.random.default_rng(0)
    alpha, rate, D, radius, G0 = 0.01, 1.3, 10.0, 2.0, 1e-3
    x = rng.normal(size=3)
    alg = COCO(alpha, rate, D, radius, x, G0)
    x, Q, acc = project_ball(x, radius), 0.0, G0
    for _ in range(25):
        gf, gL, L = rng.normal(size=3), rng.normal(size=3), float(rng.uniform(0.0, 0.03))
        Q += L - alpha
        h = gf + rate * np.exp(rate * Q) * gL
        acc += float(h @ h)
        x = project_ball(x - D / np.sqrt(2.0 * acc) * h, radius)
        np.testing.assert_allclose(alg.step(gf, L, gL), x, rtol=1e-12, atol=1e-14)


def test_cost_ogd_update():
    """Cost-only OGD: x_{t+1} = Proj_X(x_t - eta_t grad ell_t(x_t)) with
    eta_t = c D / sqrt(2 (g0 + sum_{s<=t} ||grad ell_s||^2)); X = [0, 1] with D = 1
    for a scalar, the ball for a vector. The safety feedback is ignored."""
    rng = np.random.default_rng(3)
    alg, x, acc = CostOGD(0.1, 0.25), 0.1, 1e-3
    for _ in range(25):
        g = float(rng.normal())
        acc += g * g
        x = min(max(x - 0.25 / np.sqrt(2.0 * acc) * g, 0.0), 1.0)
        alg.step(g, float(rng.uniform()), float(rng.normal()))
        assert alg.lam == pytest.approx(x, abs=1e-15)
    x0 = rng.normal(size=3) * 5
    alg, x, acc = CostOGD(x0, 4.0, D=10.0, radius=2.0), project_ball(x0, 2.0), 1e-3
    for _ in range(25):
        g = rng.normal(size=3)
        acc += float(g @ g)
        x = project_ball(x - 4.0 * 10.0 / np.sqrt(2.0 * acc) * g, 2.0)
        alg.step(g, 1.0, rng.normal(size=3))
        np.testing.assert_allclose(alg.lam, x, rtol=1e-12, atol=1e-14)


def test_empirical_cvar_is_the_rockafellar_uryasev_minimum():
    rng = np.random.default_rng(1)
    for beta in (0.85, 0.95):
        x = rng.exponential(size=501)
        ru = min(s + np.maximum(x - s, 0.0).mean() / (1.0 - beta) for s in x)   # a minimizer is a data point
        assert empirical_cvar(x, beta) == pytest.approx(ru, rel=1e-12)
        assert empirical_cvar(x, beta) <= empirical_cvar_grid(x, beta) <= empirical_cvar(x, beta) * (1 + 1e-3)


def test_running_cvar_starts_when_the_tail_holds_ten_rounds():
    x = np.random.default_rng(2).uniform(size=2000)
    for beta, t0 in ((0.95, 200), (0.85, 67)):
        rounds, vals = running_cvar(x, beta)
        assert rounds[0] == t0 and rounds[-1] == x.size
        assert vals[-1] == pytest.approx(empirical_cvar(x, beta))
