"""Manufacturing experiment under the mean and CVaR_0.95 targets.

    python -m experiments.manufacturing.run [--target {mean,cvar,both}] [--workers 8]

Writes results/manufacturing_mean.npz and results/manufacturing_cvar.npz:
per-realization empirical risk and cumulative decision loss for every
method, the per-round curves averaged over realizations, the played
lambda_t of realization 0, and per realization the number of rounds on which
the Anytime COCO variants hit their exponent guard (0 for other methods).
"""
import argparse
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from src.anytime_coco import AnytimeCOCO, OCEAnytimeCOCO
from src.buffered_ogd import BufferedOGD
from src.cc import CC
from src.cost_ogd import CostOGD
from src.metrics import empirical_cvar, running_cvar
from src.oce import OCEThreshold
from src.rucc import RUCC

from . import config as C

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
#: Realizations are processed in this many fixed batches; per-round curves
#: are summed within a batch, then across batches in order.
N_BATCHES = 32


# --- environment ------------------------------------------------------------

def sample_sequences(run):
    """Demand r_t and condition p_t of one realization (t = 0, ..., T-1)."""
    np.random.seed(C.SEED + run)
    t = np.arange(C.T)
    zeta = np.random.normal(0.0, C.SIGMA_R, size=C.T)
    nu = np.random.normal(0.0, C.SIGMA_P, size=C.T)
    r = np.clip(C.R0 + C.A_R * np.sin(2 * np.pi * t / C.P_R) + zeta, 0.0, C.LAM_MAX)
    p = np.clip(C.P0 + C.A_P * np.sin(2 * np.pi * t / C.P_P) + nu, C.P_MIN, C.P_MAX)
    return r, p


def safety_loss(lam, p_t):
    return (lam / C.LAM_MAX) ** p_t


def safety_grad(lam, p_t):
    return (p_t / C.LAM_MAX) * (lam / C.LAM_MAX) ** (p_t - 1.0)


def decision_loss(lam, r_t):
    return (lam - r_t) ** 2


def decision_grad(lam, r_t):
    return 2.0 * (lam - r_t)


def rollout(alg, kind, r, p):
    """Play `alg` for T rounds; returns (L_t, ell_t, played lambda_t). The
    played decision is the iterate clipped to [0, LAM_MAX] (only CC and RUCC
    leave that interval)."""
    L, ell, lam_played = np.zeros(C.T), np.zeros(C.T), np.zeros(C.T)
    for t in range(C.T):
        lam = min(max(float(np.ravel(alg.lam)[0]), 0.0), C.LAM_MAX)
        loss = safety_loss(lam, p[t])
        L[t], ell[t], lam_played[t] = loss, decision_loss(lam, r[t]), lam
        if kind == "safety_only":
            alg.step(loss)
        elif kind == "cost_only":
            alg.step(decision_grad(lam, r[t]))
        elif kind == "buffered":
            alg.step(decision_grad(lam, r[t]), lambda x, p_t=p[t]: safety_loss(x, p_t))
        else:
            alg.step(np.array([decision_grad(lam, r[t])]), loss,
                     np.array([safety_grad(lam, p[t])]))
    return L, ell, lam_played


def project_unit_box(x):
    return np.clip(x, 0.0, C.LAM_MAX)


def uniform_init(rng, upper):
    """lambda_1 ~ U[0, upper] (upper = a_1 for the buffered methods)."""
    return float(rng.uniform(0.0, upper)) if upper > 0.0 else 0.0


# --- methods ----------------------------------------------------------------

def cost_ogd():
    s = C.COST_OGD
    return ("cost_only", CostOGD(s["lam_init"], s["step_mult"], D=C.LAM_MAX,
                                 grad_sq_init=s["grad_sq_init"]))


def mean_target_methods(run):
    s = C.MEAN
    eta = s["buffered_eta_mult"] * (1.0 / np.sqrt(C.T))
    buffer = C.LAM_MAX * C.T ** (-s["buffered_buffer_exp"])
    budget = s["budget_scale"] * C.T ** s["budget_exp"]
    rng = np.random.default_rng([C.SEED, run])      # lambda_1 draws: CC, Buffered OGD, Buffered OGD-V
    cc_init = uniform_init(rng, C.LAM_MAX)
    buf_init = uniform_init(rng, C.LAM_MAX - buffer)
    buf_v_init = uniform_init(rng, C.LAM_MAX - buffer)
    G = max(C.G_ELL, C.G_L)
    anytime = dict(alpha=C.ALPHA, G=G, D=C.LAM_MAX, project=project_unit_box,
                   x_init=[s["anytime_lam_init"]], grad_sq_init=s["anytime_grad_sq_init"])
    return {
        "buffered_ogd": ("buffered", BufferedOGD(C.LAM_MAX, C.ALPHA, eta, buffer,
                                                 lam_init=buf_init)),
        "buffered_ogd_v": ("buffered", BufferedOGD(C.LAM_MAX, C.ALPHA, eta, buffer,
                                                   budget=budget, lam_init=buf_v_init)),
        "anytime_coco": ("coco", AnytimeCOCO(rate_scale=s["anytime_rate_scale"], **anytime)),
        "tightened_anytime_coco": ("coco", AnytimeCOCO(rate_scale=s["tightened_rate_scale"],
                                                       gamma=s["tightened_gamma"], **anytime)),
        "cc": ("safety_only", CC(C.ALPHA, s["cc_eta"], cc_init)),
        "cost_ogd": cost_ogd(),
    }


def cvar_target_methods(run):
    s = C.CVAR
    eta = s["buffered_eta_mult"] * (1.0 / np.sqrt(C.T))
    buffer = C.LAM_MAX * C.T ** (-s["buffered_buffer_exp"])
    budget = s["budget_scale"] * C.T ** s["budget_exp"]
    buffer_v = C.LAM_MAX * float(np.sqrt((np.floor(budget) + 1.0) / C.T))
    # Threshold domain S_gamma with margin gamma = gamma_bar / sqrt(T), where
    # gamma_bar = ALPHA since L_t(0) = 0 for every t.
    gamma = C.ALPHA * C.T ** (-0.5)

    def threshold():
        return OCEThreshold(C.BETA, *s["threshold_S"], C.ALPHA, gamma)

    # lambda_1 draws, in stream order: (unused), CC, OCE Buffered OGD, OCE Buffered OGD-V
    rng = np.random.default_rng([C.SEED, run])
    rng.uniform(0.0, C.LAM_MAX)
    cc_init = uniform_init(rng, C.LAM_MAX)
    buf_init = uniform_init(rng, C.LAM_MAX - buffer)
    buf_v_init = uniform_init(rng, C.LAM_MAX - buffer_v)
    anytime = dict(D=C.LAM_MAX, project=project_unit_box, x_init=[s["anytime_lam_init"]],
                   rate_scale=s["anytime_rate_scale"], grad_sq_init=s["anytime_grad_sq_init"])
    return {
        # base algorithms at their OCE versions' settings, on the raw constraint L_t <= alpha
        "buffered_ogd": ("buffered", BufferedOGD(C.LAM_MAX, C.ALPHA, eta, buffer,
                                                 lam_init=buf_init)),
        "anytime_coco": ("coco", AnytimeCOCO(C.ALPHA, max(C.G_ELL, C.G_L), **anytime)),
        "oce_buffered_ogd": ("buffered", BufferedOGD(C.LAM_MAX, C.ALPHA, eta, buffer,
                                                     lam_init=buf_init, threshold=threshold())),
        "oce_buffered_ogd_v": ("buffered", BufferedOGD(C.LAM_MAX, C.ALPHA, eta, buffer_v,
                                                       budget=budget, lam_init=buf_v_init,
                                                       threshold=threshold())),
        "oce_anytime_coco": ("coco", OCEAnytimeCOCO(C.ALPHA, threshold(), G_ell=C.G_ELL,
                                                    G_L=C.G_L, **anytime)),
        "rucc": ("safety_only", RUCC(0.0, C.LAM_MAX, 0.0, 1.0, C.ALPHA, C.BETA, s["rucc_step"],
                                     s["rucc_lam_init"])),
        "cc": ("safety_only", CC(C.ALPHA, s["cc_eta"], cc_init)),
        "cost_ogd": cost_ogd(),
    }


# --- aggregation ------------------------------------------------------------

def run_batch(runs, target):
    """Per-realization endpoints and the SUM over `runs` of the per-round
    curves, plus realization 0's trajectories."""
    t = np.arange(1, C.T + 1)
    ends, sums, run0 = {}, {}, {}
    for run in runs:
        r, p = sample_sequences(run)
        methods = mean_target_methods(run) if target == "mean" else cvar_target_methods(run)
        for key, (kind, alg) in methods.items():
            L, ell, lam = rollout(alg, kind, r, p)
            risk = L.mean() if target == "mean" else empirical_cvar(L, C.BETA)
            e = ends.setdefault(key, {"risk": [], "cum_decision": [], "exponent_clips": []})
            e["risk"].append(risk)
            e["cum_decision"].append(ell.sum())
            e["exponent_clips"].append(getattr(alg, "n_exponent_clips", 0))
            s = sums.setdefault(key, {})
            s["avg_decision"] = s.get("avg_decision", 0.0) + np.cumsum(ell) / t
            if target == "mean":
                s["avg_safety"] = s.get("avg_safety", 0.0) + np.cumsum(L) / t
            else:
                rounds, vals = running_cvar(L, C.BETA, step=10)
                s["running_cvar"] = s.get("running_cvar", 0.0) + vals
                run0["cvar_rounds"] = rounds
            if run == 0:
                run0[f"{key}/lambda_run0"] = lam
                run0["demand_run0"] = r
    return ends, sums, run0


def run_target(target, workers):
    t0 = time.perf_counter()
    batches = [list(map(int, b)) for b in np.array_split(np.arange(C.N_RUNS), N_BATCHES)]
    parts = Parallel(n_jobs=workers)(delayed(run_batch)(b, target) for b in batches)
    out = {"T": C.T, "alpha": C.ALPHA, "beta": C.BETA if target == "cvar" else 0.0,
           "n_runs": C.N_RUNS}
    ends, sums = {}, {}
    for e_part, s_part, run0 in parts:
        out.update(run0)
        for key, e in e_part.items():
            for name, vals in e.items():
                ends.setdefault(key, {}).setdefault(name, []).extend(vals)
        for key, s in s_part.items():
            for name, val in s.items():
                sums.setdefault(key, {})[name] = sums.get(key, {}).get(name, 0.0) + val
    for key in ends:
        for name, vals in ends[key].items():
            out[f"{key}/{name}"] = np.asarray(vals, dtype=float)
        for name, val in sums[key].items():
            out[f"{key}/{name}"] = val / C.N_RUNS
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"manufacturing_{target}.npz"
    np.savez_compressed(path, **out)
    print(f"[manufacturing, {target} target] {C.N_RUNS} realizations in "
          f"{time.perf_counter() - t0:.0f} s -> {path}")
    for key in ends:
        risk, dec = out[f"{key}/risk"], out[f"{key}/cum_decision"]
        print(f"  {key:24s} risk {risk.mean():.4g}   sum ell {dec.mean():.4g}   "
              f"meets alpha in {np.mean(risk <= C.ALPHA):.0%} of realizations")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=("mean", "cvar", "both"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    for target in (("mean", "cvar") if args.target == "both" else (args.target,)):
        run_target(target, args.workers)


if __name__ == "__main__":
    main()
