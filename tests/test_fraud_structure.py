"""The properties of the fraud-detection environment stated in Appendix A.3,
checked on the stream of seed 13 (needs data/creditcard.csv):

  * the split: 56,961 pretraining transactions and T = 227,846 online ones,
    with 88-109 and 383-404 frauds respectively over the ten seeds;
  * the features (phi(z_t), 1) lie in (0, 1)^10 x {1}, so both losses
    are convex in lambda and their gradients are bounded by sqrt(11);
  * lambda_safe = (0, ..., 0, logit(e^{-alpha})) scores e^{-alpha} on every
    transaction, so L_t(lambda_safe) <= alpha for all t;
  * lambda_1 lies in [0, 1]^11 and violates the target on its own.
"""
import numpy as np
import pytest

from experiments.fraud import config as C
from experiments.fraud.data import CSV_PATH, build_stream, load_csv
from experiments.fraud.network import frozen_features, train_hidden_layer

pytestmark = pytest.mark.skipif(not CSV_PATH.exists(), reason="needs data/creditcard.csv")


@pytest.fixture(scope="module")
def stream():
    z_pre, y_pre, z, y, lam_init = build_stream(load_csv(), 13)
    W, b = train_hidden_layer(z_pre, y_pre)
    return y_pre, frozen_features(z, W, b), y, lam_init


def losses(U, y, lam):
    a = U @ lam
    return (1.0 - y) * np.logaddexp(0.0, a), y * np.logaddexp(0.0, -a)


def test_split(stream):
    y_pre, U, y, _ = stream
    assert y_pre.size == 56_961 and y.size == 227_846
    assert 88 <= y_pre.sum() <= 109 and 383 <= y.sum() <= 404


def test_features_and_gradient_bound(stream):
    _, U, _, _ = stream
    assert U.shape[1] == C.N_HIDDEN + 1 and np.all(U[:, -1] == 1.0)
    assert np.all((U[:, :-1] > 0.0) & (U[:, :-1] < 1.0))
    # |d/da softplus(+-a)| < 1, so ||grad ell_t||, ||grad L_t|| <= ||u_t|| < sqrt(11)
    assert np.linalg.norm(U, axis=1).max() < np.sqrt(11.0)


def test_losses_are_convex_in_lambda(stream):
    _, U, y, _ = stream
    rng = np.random.default_rng(0)
    idx = rng.choice(y.size, 5000, replace=False)
    for _ in range(20):
        l1, l2 = rng.normal(scale=5.0, size=(2, C.N_HIDDEN + 1))
        for f1, f2, fm in zip(losses(U[idx], y[idx], l1), losses(U[idx], y[idx], l2),
                              losses(U[idx], y[idx], 0.5 * (l1 + l2))):
            assert np.all(fm <= 0.5 * (f1 + f2) + 1e-12)


def test_safe_decision_and_initial_decision(stream):
    _, U, y, lam_init = stream
    p = np.exp(-C.ALPHA)
    lam_safe = np.zeros(C.N_HIDDEN + 1)
    lam_safe[-1] = np.log(p / (1.0 - p))
    _, L_safe = losses(U, y, lam_safe)
    assert L_safe.max() <= C.ALPHA * (1.0 + 1e-9)
    assert np.all((lam_init >= 0.0) & (lam_init <= 1.0))
    _, L_init = losses(U, y, lam_init)
    assert L_init.mean() > C.ALPHA
