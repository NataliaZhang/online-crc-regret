"""Portfolio allocation under a CVaR_0.85 target: one run over 1991-2025.

    python -m experiments.portfolio.run

Each day the investor holds a share lambda_t in [0, 1] of wealth in the
S&P 500 total-return index and the rest in a 10-year Treasury position:

    ell_t(lambda) = -(lambda r_t^eq + (1 - lambda) r_t^rf) + (A/2) lambda^2 sigma_t^2
    L_t(lambda)   = lambda sigma_t

where sigma_t is the standard deviation of the previous 20 daily equity
returns. Writes results/portfolio.npz.
"""
import time
from pathlib import Path

import numpy as np

from src.anytime_coco import AnytimeCOCO, OCEAnytimeCOCO
from src.buffered_ogd import BufferedOGD
from src.cost_ogd import CostOGD
from src.metrics import empirical_cvar, empirical_cvar_grid, running_cvar
from src.oce import OCEThreshold
from src.rucc import RUCC

from . import config as C

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "portfolio_returns.npz"
RESULTS_DIR = ROOT / "results"


def load_window():
    """(dates, r_eq, r_rf) restricted to the evaluation window."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Build it with "
                                "`python -m scripts.fetch_portfolio_data` (see README.md).")
    with np.load(DATA_PATH) as d:
        dates = d["dates"].astype("datetime64[D]")
        r_eq = d["r_risky"].astype(np.float64)
        r_rf = d["r_riskfree"].astype(np.float64)
    mask = (dates >= np.datetime64(C.WINDOW[0], "D")) & (dates <= np.datetime64(C.WINDOW[1], "D"))
    return dates[mask], r_eq[mask], r_rf[mask]


def trailing_vol(r, lookback):
    """sigma_t = population std of r[max(0, t - lookback) : t] (0 for t = 0),
    computed from the evaluation window's own returns."""
    T = r.shape[0]
    t = np.arange(T)
    start = np.maximum(t - lookback, 0)
    width = t - start
    s1 = np.concatenate(([0.0], np.cumsum(r)))
    s2 = np.concatenate(([0.0], np.cumsum(r ** 2)))
    n = np.maximum(width, 1)
    mean = (s1[t] - s1[start]) / n
    var = (s2[t] - s2[start]) / n - mean ** 2
    return np.sqrt(np.maximum(var, 0.0)) * (width > 0)


class Environment:
    def __init__(self, r_eq, r_rf):
        self.r_eq, self.r_rf = r_eq, r_rf
        self.sigma = trailing_vol(r_eq, C.VOL_LOOKBACK)
        self.sigma2 = self.sigma ** 2
        self.T = r_eq.shape[0]

    def safety_loss(self, t, lam):
        return self.sigma[t] * np.asarray(lam, dtype=float)

    def safety_fn(self, t):
        c_t = float(self.sigma[t])
        return lambda x: c_t * np.asarray(x, dtype=float)

    def decision_loss(self, t, lam):
        lam = np.asarray(lam, dtype=float)
        return (-(lam * self.r_eq[t] + (1.0 - lam) * self.r_rf[t])
                + 0.5 * C.RISK_AVERSION * self.sigma2[t] * lam ** 2)

    def decision_grad(self, t, lam):
        lam = np.asarray(lam, dtype=float)
        return (self.r_rf[t] - self.r_eq[t]) + C.RISK_AVERSION * self.sigma2[t] * lam

    def lipschitz(self):
        """(G_ell, G_L): max_t of |d ell_t / d lambda| over [0, 1] and of sigma_t."""
        G_ell = float((np.abs(self.r_rf - self.r_eq) + C.RISK_AVERSION * self.sigma2 * 1.0).max())
        return G_ell, float(self.sigma.max())


def rollout(env, alg, kind):
    """Play `alg` over the window; returns (L_t, played lambda_t). The played
    decision is the iterate clipped to [0, 1] (only RUCC leaves it)."""
    T = env.T
    L, lam_played = np.zeros(T), np.zeros(T)
    for t in range(T):
        lam = min(max(float(np.ravel(alg.lam)[0]), 0.0), 1.0)
        loss = float(env.safety_loss(t, lam))
        L[t], lam_played[t] = loss, lam
        if kind == "safety_only":
            alg.step(loss)
        elif kind == "cost_only":
            alg.step(env.decision_grad(t, lam))
        elif kind == "buffered":
            alg.step(env.decision_grad(t, lam), env.safety_fn(t))
        else:
            alg.step(np.array([env.decision_grad(t, lam)]), loss, np.array([env.sigma[t]]))
    return L, lam_played


def fixed_lambda(env):
    """Largest lambda on the grid whose CVaR over the first calibration days
    meets ALPHA."""
    rounds = np.arange(C.FIXED_CALIBRATION_DAYS)
    best = 0.0
    for lam in np.linspace(0.0, 1.0, C.FIXED_GRID_SIZE):
        if empirical_cvar_grid(env.safety_loss(rounds, lam), C.BETA) <= C.ALPHA:
            best = lam
    return float(best)


def methods(env):
    T = env.T
    eta = C.ETA_MULT / np.sqrt(T)
    buffer = 1.0 * T ** (-C.BUFFER_EXP)
    budget = C.BUDGET_SCALE * T ** C.BUDGET_EXP
    buffer_v = 1.0 * float(np.sqrt((np.floor(budget) + 1.0) / T))
    # Threshold domain S_gamma with margin gamma = gamma_bar / sqrt(T), where
    # gamma_bar = ALPHA since L_t(0) = 0 for every t.
    gamma = C.ALPHA * T ** (-0.5)

    def threshold():
        return OCEThreshold(C.BETA, *C.THRESHOLD_S, C.ALPHA, gamma)

    G_ell, G_L = env.lipschitz()
    anytime = dict(D=1.0, project=lambda x: np.clip(x, 0.0, 1.0), x_init=[C.LAM_INIT],
                   rate_scale=C.ANYTIME_RATE_SCALE, grad_sq_init=C.ANYTIME_GRAD_SQ_INIT)
    return {
        # base algorithms at their OCE versions' settings, on the raw constraint L_t <= alpha
        "buffered_ogd": ("buffered", BufferedOGD(
            1.0, C.ALPHA, eta, buffer, lam_init=min(C.LAM_INIT, 1.0 - buffer))),
        "anytime_coco": ("coco", AnytimeCOCO(C.ALPHA, max(G_ell, G_L), **anytime)),
        "oce_buffered_ogd": ("buffered", BufferedOGD(
            1.0, C.ALPHA, eta, buffer, lam_init=min(C.LAM_INIT, 1.0 - buffer),
            threshold=threshold())),
        "oce_buffered_ogd_v": ("buffered", BufferedOGD(
            1.0, C.ALPHA, eta, buffer_v, budget=budget, lam_init=min(C.LAM_INIT, 1.0 - buffer_v),
            threshold=threshold())),
        "oce_anytime_coco": ("coco", OCEAnytimeCOCO(C.ALPHA, threshold(), G_ell=G_ell, G_L=G_L,
                                                    **anytime)),
        "rucc": ("safety_only", RUCC(0.0, 1.0, *C.RUCC_RANGE, C.ALPHA, C.BETA, C.RUCC_STEP,
                                     C.LAM_INIT)),
        "cost_ogd": ("cost_only", CostOGD(C.LAM_INIT, C.COST_OGD_STEP_MULT,
                                          grad_sq_init=C.COST_OGD_GRAD_SQ_INIT)),
    }


def main():
    t0 = time.perf_counter()
    dates, r_eq, r_rf = load_window()
    env = Environment(r_eq, r_rf)
    T, t = env.T, np.arange(1, env.T + 1)
    rounds = np.arange(T)
    out = {"T": T, "alpha": C.ALPHA, "beta": C.BETA,
           "dates": dates.astype("datetime64[D]").astype(np.int64)}

    trajectories, clips = {}, {}
    for key, (kind, alg) in methods(env).items():
        trajectories[key] = rollout(env, alg, kind)
        clips[key] = getattr(alg, "n_exponent_clips", 0)
    lam_hat = fixed_lambda(env)
    trajectories["fixed"] = (env.safety_loss(rounds, np.full(T, lam_hat)), np.full(T, lam_hat))

    for key, (L, lam) in trajectories.items():
        ell = env.decision_loss(rounds, lam)
        cvar_rounds, cvar_vals = running_cvar(L, C.BETA, step=10)
        out.update({f"{key}/risk": np.array([empirical_cvar(L, C.BETA)]),
                    f"{key}/cum_decision": np.array([ell.sum()]),
                    f"{key}/avg_decision": np.cumsum(ell) / t,
                    f"{key}/running_cvar": cvar_vals,
                    f"{key}/lambda_run0": lam,
                    f"{key}/mean_share": lam.mean(),
                    f"{key}/mean_share_decision": env.decision_loss(rounds, lam.mean()).sum(),
                    f"{key}/exponent_clips": np.array([clips.get(key, 0)])})
    out["cvar_rounds"] = cvar_rounds

    # Constant shares in hindsight: sum_t ell_t(lambda) is quadratic in lambda,
    # and CVaR_beta(L_1(lambda), ..., L_T(lambda)) = lambda CVaR_beta(sigma).
    best = np.sum(r_eq - r_rf) / (C.RISK_AVERSION * np.sum(env.sigma2))
    out["best_constant_share"] = best
    out["best_constant_decision"] = env.decision_loss(rounds, best).sum()
    out["largest_safe_constant_share"] = C.ALPHA / empirical_cvar(env.sigma, C.BETA)
    out["fixed_lambda_hat"] = lam_hat

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "portfolio.npz"
    np.savez_compressed(path, **out)
    print(f"[portfolio] T = {T} in {time.perf_counter() - t0:.0f} s -> {path}")
    for key in trajectories:
        print(f"  {key:24s} CVaR {out[key + '/risk'][0]:.4g}   "
              f"sum ell {out[key + '/cum_decision'][0]:.4g}   mean share {out[key + '/mean_share']:.2f}")


if __name__ == "__main__":
    main()
