"""Buffered OGD and Buffered OGD-V (src/buffered_ogd.py) against Algorithm 2
of the paper with constant step size and buffer and the known-horizon budget
w(t) = v(T):

    N_t(lambda) = #{s <= t : L_s(lambda) > alpha}
    b_{t+1}     = sup{lambda in [0, D] : N_t(lambda) <= v(T)}
    a_{t+1}     = [b_{t+1} - buffer]_+
    lambda_{t+1} = Proj_[0, a_{t+1}](lambda_t - eta s_t)

(Buffered OGD is v = 0.) The safety losses here include the discontinuous
indicators L_t(lambda) = 1[lambda > c_t] that Algorithm 2 is designed for.
"""
import numpy as np
import pytest

from src.buffered_ogd import BufferedOGD
from src.oce import OCEThreshold, cvar_disutility

D, ALPHA = 1.0, 0.1


def boundary_by_counting(losses, v, grid):
    """sup{lambda in grid : N_t(lambda) <= v}, by direct counting."""
    counts = np.zeros_like(grid)
    for L in losses:
        counts += np.array([L(x) > ALPHA for x in grid])
    return grid[counts <= v].max()


@pytest.mark.parametrize("v", [0, 3])
def test_boundary_and_update_follow_algorithm_2(v):
    rng = np.random.default_rng(v)
    eta, buffer = 0.05, 0.03
    alg = BufferedOGD(D, ALPHA, eta, buffer, budget=v + 0.7, lam_init=0.5)   # budget floor(v + 0.7) = v
    grid = np.linspace(0.0, D, 4001)
    losses, lam = [], 0.5
    for t in range(40):
        if t % 2:
            c_t = rng.uniform(0.2, 1.0)
            L = (lambda x, c=c_t: float(x > c))                        # indicator, threshold c_t
        else:
            p_t = rng.uniform(1.0, 3.0)
            L = (lambda x, p=p_t: (x / D) ** p)                        # continuous, crossing ALPHA^(1/p)
        s_t = rng.normal()
        losses.append(L)
        alg.step(s_t, L)
        b = boundary_by_counting(losses, v, grid)
        assert alg.b == pytest.approx(b, abs=grid[1] - grid[0])
        lam = float(np.clip(lam - eta * s_t, 0.0, max(0.0, alg.b - buffer)))
        assert alg.lam == pytest.approx(lam, abs=1e-12)


def test_initial_decision_must_lie_below_the_first_buffer():
    with pytest.raises(ValueError):
        BufferedOGD(D, ALPHA, 0.1, 0.3, lam_init=0.8)


@pytest.mark.parametrize("v", [0, 4])
def test_known_horizon_safety_bound_of_theorem_4_6(v):
    """sum_t [L_t(lambda_t) - alpha]_+ <= D_alpha (D (v+1)/gamma + v) with
    gamma = D sqrt((v+1)/T), here on indicator losses with D_alpha = 1 - alpha."""
    rng = np.random.default_rng(10 + v)
    T = 2000
    gamma = D * np.sqrt((v + 1) / T)
    alg = BufferedOGD(D, ALPHA, D / np.sqrt(T), gamma, budget=v, lam_init=0.0)
    total = 0.0
    for _ in range(T):
        c_t = rng.uniform(0.0, 1.0)
        L = (lambda x, c=c_t: float(x > c))
        total += max(L(alg.lam) - ALPHA, 0.0)
        alg.step(-1.0, L)                         # the decision loss always pushes lambda up
    assert total <= (1.0 - ALPHA) * (D * (v + 1) / gamma + v)


def test_oce_version_uses_the_surrogate_at_the_current_threshold():
    """Algorithm 7: the boundary counts violations of g_tau^phi with the
    threshold s_tau of round tau, and s_t is updated after the decision."""
    beta, alpha, gamma = 0.9, 0.1, 0.01
    phi, dphi, _ = cvar_disutility(beta)
    th = OCEThreshold(beta, 0.0, 1.0, alpha, gamma)
    shadow = OCEThreshold(beta, 0.0, 1.0, alpha, gamma)
    alg = BufferedOGD(D, alpha, 0.05, 0.02, lam_init=0.3, threshold=th)
    rng = np.random.default_rng(5)
    for _ in range(30):
        p_t = rng.uniform(1.0, 3.0)
        L = (lambda x, p=p_t: (x / D) ** p)
        lam_t, s_t, b_t = alg.lam, shadow.s, alg.b
        alg.step(rng.normal(), L)
        # crossing of round t's surrogate s_t + phi(L(x) - s_t) - alpha, on [0, b_t]
        grid = np.linspace(0.0, b_t, 20001)
        ok = grid[s_t + phi(grid ** p_t - s_t) - alpha <= 0]
        assert alg.b == pytest.approx(ok.max() if ok.size else 0.0, abs=grid[1] - grid[0])
        r = L(lam_t)
        shadow.advance(r, dphi(r - s_t))
        assert th.s == shadow.s
