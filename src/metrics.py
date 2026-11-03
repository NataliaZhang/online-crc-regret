"""Empirical CVaR of a loss trajectory."""
import numpy as np


def empirical_cvar(losses, beta):
    """CVaR_beta of `losses`, exactly: the Rockafellar-Uryasev objective
    s + mean([x - s]_+) / (1 - beta) evaluated at its minimizer, the
    empirical beta-quantile (the ceil(beta n)-th smallest loss)."""
    x = np.asarray(losses, dtype=float)
    n = x.shape[0]
    k = min(max(int(np.ceil(beta * n)), 1), n)
    var = float(np.partition(x, k - 1)[k - 1])
    return var + float(np.maximum(x - var, 0.0).mean()) / (1.0 - beta)


def empirical_cvar_grid(losses, beta):
    """The same objective minimized over a 4001-point grid of s spanning
    [min(losses), max(losses)]. Used only to calibrate the Fixed lambda-hat
    baseline in the portfolio experiment."""
    losses = np.asarray(losses, dtype=float)
    s_grid = np.linspace(losses.min(), losses.max(), 4001)
    vals = s_grid + np.maximum(losses[:, None] - s_grid[None, :], 0.0).mean(axis=0) / (1 - beta)
    return vals.min()


def running_cvar(losses, beta, step=10):
    """(rounds, values): CVaR_beta of the first t losses for t = t_0, t_0 +
    step, ..., T, starting at t_0 = ceil(10 / (1 - beta)) so that the tail
    holds at least ten rounds."""
    x = np.asarray(losses, dtype=float)
    T = x.shape[0]
    t0 = int(np.ceil(round(10 / (1.0 - beta), 9)))
    rounds = np.arange(t0, T + 1, step)
    if rounds[-1] != T:
        rounds = np.append(rounds, T)
    return rounds, np.array([empirical_cvar(x[:t], beta) for t in rounds])
