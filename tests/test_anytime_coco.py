"""Anytime COCO and Tightened Anytime COCO (src/anytime_coco.py) against
Algorithm 1 of the paper, run as Appendix A.1 describes: 2R replaced by the
diameter D, the rate sequence nu_t multiplied by a constant c, and the
AdaGrad accumulator started at a constant G0. Written out:

    Q_t       = (nu_{t-1} / nu_t) Q_{t-1} + [L_t(x_t) - alpha]_+ / (2 G D),   Q_0 = 0
    w_t       = nu_t exp(nu_t Q_t),          nu_t = c / kappa_t
    s_hat_t   = (s_t + w_t r_t^+) / (2 G D), r_t^+ = grad L_t(x_t) if L_t(x_t) > alpha else 0
    eta_t     = (D / sqrt 2) / sqrt(G0 + sum_{tau <= t} ||s_hat_tau||^2)
    x_{t+1}   = Proj_Lambda(x_t - eta_t s_hat_t)
"""
import numpy as np
import pytest

from src.anytime_coco import MAX_EXPONENT, AnytimeCOCO, rate
from src.coco import project_ball


def kappa(t):
    return 4.0 * np.sqrt(t) * np.sqrt(np.log(t) + 1.0) * (np.log(np.log(t) + 1.0) + 1.0)


def algorithm_1(steps, *, alpha, G, D, x1, project, c=1.0, G0=0.0):
    """Algorithm 1 in the paper's own variables (the queue Q_t, not the
    implementation's z_t = nu_t Q_t). `steps` yields (s_t, L_t(x_t), r_t)."""
    x, Q, acc, xs = np.array(x1, dtype=float), 0.0, G0, []
    for t, (s, L, r) in enumerate(steps, start=1):
        nu_t, nu_prev = c / kappa(t), c / kappa(max(t - 1, 1))
        Q = (nu_prev / nu_t) * Q + max(L - alpha, 0.0) / (2.0 * G * D)
        w = nu_t * np.exp(nu_t * Q)
        r_plus = r if L > alpha else np.zeros_like(r)
        s_hat = (s + w * r_plus) / (2.0 * G * D)
        acc += float(s_hat @ s_hat)
        eta = 0.0 if acc <= 0 else (D / np.sqrt(2.0)) / np.sqrt(acc)
        x = project(x - eta * s_hat)
        xs.append(x.copy())
    return xs


def random_rounds(rng, T, d, alpha):
    """Subgradients and safety values, with violating and slack rounds."""
    return [(rng.normal(size=d), float(alpha + rng.uniform(-0.5, 0.5)), rng.normal(size=d))
            for _ in range(T)]


def test_rate_is_the_papers_sequence_times_the_multiplier():
    for t in (1, 2, 7, 100, 12345):
        assert rate(t) == pytest.approx(1.0 / kappa(t), rel=1e-14)
        assert rate(t, 30.0) == pytest.approx(30.0 / kappa(t), rel=1e-14)
    assert rate(1) == pytest.approx(0.25, rel=1e-15)     # log 1 = 0


@pytest.mark.parametrize("c,G0", [(1.0, 0.0), (100.0, 0.1), (300.0, 1.0)])
def test_iterates_follow_algorithm_1(c, G0):
    rng = np.random.default_rng(0)
    d, G, D, alpha, radius = 4, 2.5, 6.0, 0.3, 3.0
    x1 = rng.normal(size=d)
    rounds = random_rounds(rng, 60, d, alpha)
    project = lambda x: project_ball(x, radius)  # noqa: E731
    expected = algorithm_1(rounds, alpha=alpha, G=G, D=D, x1=x1, project=project, c=c, G0=G0)
    alg = AnytimeCOCO(alpha, G, D, project, x1, rate_scale=c, grad_sq_init=G0)
    for (s, L, r), x in zip(rounds, expected):
        alg.step(s, L, r)
        np.testing.assert_allclose(alg.lam, x, rtol=1e-11, atol=1e-12)
    assert alg.n_exponent_clips == 0


def test_slack_round_leaves_the_queue_and_adds_no_constraint_term():
    alg = AnytimeCOCO(1.0, 1.0, 2.0, lambda x: x, np.zeros(2))
    alg.step(np.zeros(2), 0.2, np.array([5.0, -5.0]))     # L - alpha = -0.8
    assert alg.z == 0.0 and alg.grad_sum_sq == 0.0
    np.testing.assert_array_equal(alg.lam, np.zeros(2))   # zero gradient: zero step


def test_tightened_variant_is_the_plain_algorithm_at_target_alpha_minus_gamma():
    rng = np.random.default_rng(1)
    d, alpha, gamma = 3, 0.4, 0.1
    rounds = random_rounds(rng, 80, d, alpha)
    box = lambda x: np.clip(x, -1.0, 1.0)  # noqa: E731
    tight = AnytimeCOCO(alpha, 2.0, 2.0, box, np.zeros(d), rate_scale=5.0, gamma=gamma)
    plain = AnytimeCOCO(alpha - gamma, 2.0, 2.0, box, np.zeros(d), rate_scale=5.0)
    for s, L, r in rounds:
        tight.step(s, L, r)
        plain.step(s, L, r)
        np.testing.assert_allclose(tight.lam, plain.lam, rtol=1e-12, atol=1e-14)


def test_exponent_guard_caps_and_counts():
    alg = AnytimeCOCO(0.0, 1.0, 1.0, lambda x: np.clip(x, 0.0, 1.0), [0.5], rate_scale=1e6)
    for _ in range(20):
        alg.step(np.array([1.0]), 10.0, np.array([1.0]))
    assert alg.z == MAX_EXPONENT and alg.n_exponent_clips > 0
    assert np.all(np.isfinite(alg.lam))
