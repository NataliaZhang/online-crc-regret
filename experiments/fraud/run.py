"""Credit-card fraud detection under a mean target, over ten orderings.

    python -m experiments.fraud.run [--workers 8]

The decision lambda_t in R^11 is the final layer on top of the frozen
features u_t = (phi(z_t), 1); with a_t(lambda) = <lambda, u_t>,

    ell_t(lambda) = (1 - y_t) log(1 + exp(a_t(lambda)))     (false alarms)
    L_t(lambda)   = y_t log(1 + exp(-a_t(lambda)))          (missed frauds)

Writes results/fraud.npz: per-seed empirical risk (1/T) sum_t L_t and
cumulative decision loss, the per-round averages (mean over seeds), the
ROC of the prequential scores, the false- and true-positive rates of
flagging score >= 1/2, and per seed the number of rounds on which the
Anytime COCO variants hit their exponent guard (0 for other methods).
"""
import argparse
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from src.anytime_coco import AnytimeCOCO
from src.cc import CC
from src.coco import COCO, project_ball
from src.cost_ogd import CostOGD

from . import config as C
from .data import build_stream, load_csv
from .network import frozen_features, train_hidden_layer

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
METHODS = ("anytime_coco", "tightened_anytime_coco", "coco", "cc", "cost_ogd")
#: false-positive rates at which the ROC curves are averaged over seeds
FPR_GRID = np.concatenate([[0.0], np.logspace(-5, 0, 400)])


def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a)) if a >= 0 else np.exp(a) / (1.0 + np.exp(a))


def round_losses(u, y, lam):
    """(score, ell_t, L_t, grad ell_t, grad L_t) at decision `lam`."""
    a = float(u @ lam)
    yhat = _sigmoid(a)
    if y == 0.0:
        return yhat, float(np.logaddexp(0.0, a)), 0.0, yhat * u, np.zeros_like(u)
    return yhat, 0.0, float(np.logaddexp(0.0, -a)), np.zeros_like(u), -(1.0 - yhat) * u


class CCOnSegment:
    """CC on the segment from lambda_1 to lambda_safe = (0, ..., 0, logit(p_safe)):
    plays c_t lambda_1 + (1 - c_t) lambda_safe with c_t = clip(w_t, 0, 1), and
    updates w_t by CC on the realized safety loss."""

    def __init__(self, lam_1):
        p = float(np.exp(-C.ALPHA))
        self.lam_safe = np.zeros(lam_1.shape[0])
        self.lam_safe[-1] = float(np.log(p) - np.log1p(-p))
        self.lam_1 = lam_1.copy()
        self.cc = CC(C.ALPHA, C.CC_ETA, C.CC_W_INIT)

    @property
    def lam(self):
        w = float(np.clip(self.cc.lam, 0.0, 1.0))
        return w * self.lam_1 + (1.0 - w) * self.lam_safe

    def step(self, grad_f, L_value, L_grad):
        self.cc.step(L_value)


def build_method(key, lam_1):
    def project(x):
        return project_ball(x, C.RADIUS)

    G = float(np.sqrt(C.N_HIDDEN + 1))
    if key == "coco":
        return COCO(C.ALPHA, C.COCO_RATE, C.COCO_D, C.RADIUS, lam_1, C.COCO_GRAD_SQ_INIT)
    if key == "anytime_coco":
        return AnytimeCOCO(C.ALPHA, G, C.ANYTIME_D, project, lam_1,
                           rate_scale=C.ANYTIME_RATE_SCALE, grad_sq_init=C.ANYTIME_GRAD_SQ_INIT)
    if key == "tightened_anytime_coco":
        return AnytimeCOCO(C.ALPHA, G, C.ANYTIME_D, project, lam_1,
                           rate_scale=C.TIGHTENED_RATE_SCALE,
                           grad_sq_init=C.ANYTIME_GRAD_SQ_INIT, gamma=C.TIGHTENED_GAMMA)
    if key == "cost_ogd":
        return CostOGD(lam_1, C.COST_OGD_STEP_MULT, D=C.COST_OGD_D, radius=C.RADIUS,
                       grad_sq_init=C.COST_OGD_GRAD_SQ_INIT)
    return CCOnSegment(lam_1)


def roc(scores, labels):
    """Empirical ROC curve (ties as one step) and its AUC."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order].astype(float)
    distinct = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(1.0 - y)[distinct]
    tpr = np.r_[0.0, tp / y.sum()]
    fpr = np.r_[0.0, fp / (1.0 - y).sum()]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def run_seed(seed):
    z_pre, y_pre, z, y, lam_init = build_stream(load_csv(), seed)
    W, b = train_hidden_layer(z_pre, y_pre)
    U = frozen_features(z, W, b)
    T = U.shape[0]
    lam_1 = project_ball(lam_init, C.RADIUS)
    out = {}
    for key in METHODS:
        alg = build_method(key, lam_1)
        scores = np.zeros(T)
        cum_ell = cum_L = 0.0
        rounds, cost_curve, safety_curve = [], [], []
        for t in range(T):
            yhat, ell, L, g_ell, g_L = round_losses(U[t], y[t], alg.lam)
            scores[t] = yhat
            cum_ell += ell
            cum_L += L
            alg.step(g_ell, L, g_L)
            if t % C.RECORD_STRIDE == 0 or t == T - 1:
                rounds.append(t + 1)
                cost_curve.append(cum_ell)
                safety_curve.append(cum_L)
        fpr, tpr, auc = roc(scores, y)
        flagged = scores >= C.FLAG_THRESHOLD
        out[key] = {"risk": cum_L / T, "cum_decision": cum_ell,
                    "rounds": np.asarray(rounds, dtype=float),
                    "avg_decision": np.asarray(cost_curve) / np.asarray(rounds),
                    "avg_safety": np.asarray(safety_curve) / np.asarray(rounds),
                    "roc_tpr": np.interp(FPR_GRID, fpr, tpr), "auc": auc,
                    "fpr": flagged[y == 0].mean(), "tpr": flagged[y == 1].mean(),
                    "exponent_clips": getattr(alg, "n_exponent_clips", 0)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    per_seed = Parallel(n_jobs=args.workers)(delayed(run_seed)(s) for s in C.SEEDS)
    out = {"alpha": C.ALPHA, "seeds": np.asarray(C.SEEDS), "fpr_grid": FPR_GRID}
    for key in METHODS:
        runs = [res[key] for res in per_seed]
        out[f"{key}/rounds"] = runs[0]["rounds"]
        out["T"] = int(runs[0]["rounds"][-1])
        for name in ("risk", "cum_decision", "auc", "fpr", "tpr", "exponent_clips"):
            out[f"{key}/{name}"] = np.array([r[name] for r in runs])
        for name in ("avg_decision", "avg_safety"):
            out[f"{key}/{name}"] = np.mean([r[name] for r in runs], axis=0)
        out[f"{key}/tpr_mean"] = np.mean([r["roc_tpr"] for r in runs], axis=0)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "fraud.npz"
    np.savez_compressed(path, **out)
    print(f"[fraud] {len(C.SEEDS)} orderings x {len(METHODS)} methods in "
          f"{time.perf_counter() - t0:.0f} s -> {path}")
    for key in METHODS:
        risk = out[f"{key}/risk"]
        print(f"  {key:24s} risk {risk.mean():.4g}   sum ell {out[key + '/cum_decision'].mean():.6g}"
              f"   meets alpha on {int(np.sum(risk <= C.ALPHA))}/{len(risk)} orderings")


if __name__ == "__main__":
    main()
