"""The 29-10-1 sigmoid network trained on the pretraining split, whose
hidden layer phi(z) = sigmoid(W z + b) is then frozen."""
import numpy as np

from . import config as C


def sigmoid(a):
    a = np.asarray(a, dtype=float)
    out = np.empty_like(a)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def train_hidden_layer(z, y):
    """Minibatch Adam on the binary cross-entropy of the full network;
    returns the hidden layer (W, b). Deterministic given C.TRAIN_SEED."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    n, d = z.shape
    rng = np.random.default_rng(C.TRAIN_SEED)
    W = rng.normal(scale=np.sqrt(1.0 / d), size=(d, C.N_HIDDEN))
    b = np.zeros(C.N_HIDDEN)
    w_out = rng.normal(scale=np.sqrt(1.0 / C.N_HIDDEN), size=C.N_HIDDEN)
    params = [W, b, w_out, np.array([0.0])]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for _ in range(C.EPOCHS):
        order = rng.permutation(n)
        for lo in range(0, n, C.BATCH):
            idx = order[lo:lo + C.BATCH]
            zb, yb, nb = z[idx], y[idx], len(idx)
            h = sigmoid(zb @ params[0] + params[1])
            a = h @ params[2] + params[3][0]
            da = (sigmoid(a) - yb) / nb
            dh = np.outer(da, params[2]) * h * (1.0 - h)
            grads = (zb.T @ dh, dh.sum(axis=0), h.T @ da, np.array([da.sum()]))
            step += 1
            for p, g, mi, vi in zip(params, grads, m, v):
                mi *= beta1
                mi += (1 - beta1) * g
                vi *= beta2
                vi += (1 - beta2) * g * g
                mhat = mi / (1 - beta1 ** step)
                vhat = vi / (1 - beta2 ** step)
                p -= C.LR * mhat / (np.sqrt(vhat) + eps)
    return params[0], params[1]


def frozen_features(z, W, b):
    """u_t = (phi(z_t), 1) for every row of z."""
    p = sigmoid(np.asarray(z, dtype=np.float64) @ W + b)
    return np.ascontiguousarray(np.concatenate([p, np.ones((p.shape[0], 1))], axis=1))
