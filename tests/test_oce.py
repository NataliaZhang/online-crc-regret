"""The OCE reduction (src/oce.py) and OCE Anytime COCO against Section 4.4
and Appendix F of the paper, for the CVaR disutility
phi(u) = [u]_+ / (1 - beta) used in the experiments:

  * the restricted threshold domain
        S_gamma = {s in S : s + phi(alpha - gamma - s) <= alpha},
    which for CVaR is S cap [alpha - gamma/beta, alpha] (Appendix A.1);
  * the threshold update of Algorithm 5: AdaGrad-FTRL over S_gamma started
    at its midpoint s_0, with G_0 = max(1, L_phi - 1) and
        s_{t+1} = argmin_{s in S_gamma} sum_{u<=t} omega(r_u, s) + (G_t / W) (s - s_0)^2;
  * Lemma F.8 (threshold comparison);
  * Algorithm 6 (OCE Anytime COCO).
"""
import numpy as np
import pytest

from src.anytime_coco import OCEAnytimeCOCO, rate
from src.oce import OCEThreshold, cvar_disutility


def omega(phi, r, s):
    return s + phi(np.asarray(r, dtype=float) - s)


def test_cvar_disutility():
    beta = 0.95
    phi, dphi, L_phi = cvar_disutility(beta)
    assert L_phi == pytest.approx(20.0)
    np.testing.assert_allclose(phi(np.array([-1.0, 0.0, 0.5])), [0.0, 0.0, 10.0])
    assert dphi(0.3) == pytest.approx(20.0) and dphi(-0.3) == 0.0
    assert 0.0 <= dphi(0.0) <= L_phi           # a subgradient at the kink


@pytest.mark.parametrize("beta,alpha,gamma,S", [(0.95, 0.05, 0.05 / np.sqrt(2000), (0.0, 1.0)),
                                                (0.85, 0.01, 0.01 / np.sqrt(8742), (-0.5, 0.5)),
                                                (0.5, 0.2, 0.15, (0.0, 1.0))])
def test_s_gamma_is_the_defining_set(beta, alpha, gamma, S):
    phi, _, _ = cvar_disutility(beta)
    th = OCEThreshold(beta, *S, alpha, gamma)
    grid = np.linspace(*S, 2_000_001)
    inside = grid[grid + phi(alpha - gamma - grid) <= alpha + 1e-15]
    step = grid[1] - grid[0]
    assert th.S_lo == pytest.approx(inside.min(), abs=step)
    assert th.S_hi == pytest.approx(inside.max(), abs=step)
    # every threshold in S_gamma keeps a margin-gamma loss surrogate-feasible
    for s in np.linspace(th.S_lo, th.S_hi, 101):
        for L in (alpha - gamma, alpha - 2 * gamma, S[0]):
            assert s + phi(np.asarray(L - s)) - alpha <= 1e-15


def test_threshold_starts_at_the_midpoint_and_follows_the_ftrl_update():
    beta, alpha, gamma = 0.95, 0.05, 0.02
    phi, dphi, L_phi = cvar_disutility(beta)
    th = OCEThreshold(beta, 0.0, 1.0, alpha, gamma)
    assert th.s == pytest.approx(0.5 * (th.S_lo + th.S_hi))
    assert th.G == pytest.approx(max(1.0, L_phi - 1.0))
    rng = np.random.default_rng(2)
    history, G = [], th.G
    grid = np.linspace(th.S_lo, th.S_hi, 200_001)
    for _ in range(30):
        r = float(rng.choice([rng.uniform(0.0, 0.03), rng.uniform(0.04, 0.2)]))
        delta = dphi(r - th.s)
        G = np.sqrt(G ** 2 + (1.0 - delta) ** 2)
        history.append(r)
        th.advance(r, delta)
        objective = (omega(phi, np.array(history)[None, :], grid[:, None]).sum(axis=1)
                     + (G / th.W) * (grid - th.s0) ** 2)
        assert th.G == pytest.approx(G, rel=1e-14)
        assert abs(th.s - grid[np.argmin(objective)]) <= 2 * (grid[1] - grid[0]) + 1e-10
        assert th.S_lo <= th.s <= th.S_hi


@pytest.mark.parametrize("seed", range(4))
def test_threshold_comparison_lemma(seed):
    """min_{s in S_gamma} sum_t omega(r_t, s)
       <= sum_t omega(r_t, s_t) + (W/4)(G_T - G_0) <= ... + (W Lbar_phi / 4) sqrt(T)."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 0.97)
    phi, dphi, L_phi = cvar_disutility(beta)
    th = OCEThreshold(beta, 0.0, 1.0, 0.1, rng.uniform(0.005, 0.1))
    G0, T = th.G, 300
    rs = np.where(rng.uniform(size=T) < 0.2, rng.uniform(0.3, 1.0, T), rng.uniform(0.0, 0.1, T))
    realized = 0.0
    for r in rs:
        realized += float(omega(phi, r, th.s))
        th.advance(r, dphi(r - th.s))
    best = min(float(omega(phi, rs, s).sum()) for s in np.linspace(th.S_lo, th.S_hi, 20001))
    assert best <= realized + 0.25 * th.W * (th.G - G0) + 1e-9
    assert best <= realized + 0.25 * th.W * max(1.0, L_phi - 1.0) * np.sqrt(T) + 1e-9


def kappa(t):
    return 4.0 * np.sqrt(t) * np.sqrt(np.log(t) + 1.0) * (np.log(np.log(t) + 1.0) + 1.0)


def test_oce_anytime_coco_follows_algorithm_6():
    """Algorithm 6 with 2R replaced by D, rate multiplier c and accumulator G0
    (Appendix A.1); its threshold update is the one tested above."""
    beta, alpha, gamma, G_ell, G_L, D, c, G0 = 0.95, 0.05, 0.05 / np.sqrt(2000), 2.0, 3.0, 1.0, 100.0, 0.01
    phi, dphi, L_phi = cvar_disutility(beta)
    box = lambda x: np.clip(x, 0.0, 1.0)  # noqa: E731
    alg = OCEAnytimeCOCO(alpha, OCEThreshold(beta, 0.0, 1.0, alpha, gamma), G_ell=G_ell, G_L=G_L,
                         D=D, project=box, x_init=[0.1], rate_scale=c, grad_sq_init=G0)
    shadow = OCEThreshold(beta, 0.0, 1.0, alpha, gamma)     # the same threshold learner, replayed
    G_phi = max(G_ell, L_phi * G_L)
    x, Q, acc = np.array([0.1]), 0.0, G0
    rng = np.random.default_rng(3)
    for t in range(1, 200):
        p = rng.uniform(1.0, 3.0)
        r, q = x[0] ** p, np.array([p * x[0] ** (p - 1.0)])      # L_t(x_t), grad L_t(x_t)
        zeta = np.array([2.0 * (x[0] - rng.uniform(0.0, 0.1))])  # grad ell_t(x_t)
        s_t = shadow.s
        delta = dphi(r - s_t)
        g_phi = s_t + float(phi(np.asarray(r - s_t))) - alpha
        nu_t, nu_prev = c / kappa(t), c / kappa(max(t - 1, 1))
        Q = (nu_prev / nu_t) * Q + max(g_phi, 0.0) / (2.0 * G_phi * D)
        w = nu_t * np.exp(nu_t * Q)
        zeta_hat = (zeta + w * (delta * q if g_phi > 0 else 0.0)) / (2.0 * G_phi * D)
        acc += float(zeta_hat @ zeta_hat)
        x = box(x - (D / np.sqrt(2.0)) / np.sqrt(acc) * zeta_hat)
        shadow.advance(r, delta)
        alg.step(zeta, r, q)
        np.testing.assert_allclose(alg.lam, x, rtol=1e-10, atol=1e-13)
        assert alg.threshold.s == shadow.s
        assert shadow.S_lo <= alg.threshold.s <= shadow.S_hi
    assert alg.n_exponent_clips == 0
    assert alg._alg.beta == pytest.approx(1.0 / (2.0 * G_phi * D))
    assert rate(1, c) == pytest.approx(c / kappa(1))
