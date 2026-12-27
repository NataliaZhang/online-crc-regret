"""Print the numbers reported in the paper's tables from the saved results.

    python -m scripts.print_tables

  * Table 3, the coordinates of the points of Figure 1;
  * Table 6, the fraud-detection metrics;
  * the share of replications meeting the target and, for the portfolio,
    the average equity shares and constant-share comparisons;
  * how often the Anytime COCO variants reached their exponent guard.
"""
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

NAMES = {"buffered_ogd": "Buffered OGD", "buffered_ogd_v": "Buffered OGD-V",
         "anytime_coco": "A-COCO", "tightened_anytime_coco": "Tightened A-COCO",
         "coco": "COCO", "cc": "CC", "rucc": "RUCC", "fixed": "Fixed-lambda-hat",
         "cost_ogd": "Cost-only OGD"}
#: (results file, title, Table 3 rows in the paper's order)
PANELS = [
    ("manufacturing_mean", "(a) Manufacturing, mean (alpha = 0.05)",
     ["buffered_ogd", "buffered_ogd_v", "anytime_coco", "tightened_anytime_coco", "cc",
      "cost_ogd"]),
    ("manufacturing_cvar", "(b) Manufacturing, CVaR_0.95 (alpha = 0.05)",
     ["buffered_ogd", "oce_buffered_ogd", "oce_buffered_ogd_v", "anytime_coco",
      "oce_anytime_coco", "rucc", "cc", "cost_ogd"]),
    ("fraud", "(c) Fraud detection, mean (alpha = 5e-4)",
     ["anytime_coco", "tightened_anytime_coco", "coco", "cc", "cost_ogd"]),
    ("portfolio", "(d) Portfolio, CVaR_0.85 (alpha = 0.01)",
     ["buffered_ogd", "oce_buffered_ogd", "oce_buffered_ogd_v", "anytime_coco",
      "oce_anytime_coco", "rucc", "fixed", "cost_ogd"]),
]
FRAUD_METHODS = ["anytime_coco", "tightened_anytime_coco", "coco", "cc", "cost_ogd"]


def label(key):
    return ("OCE " if key.startswith("oce_") else "") + NAMES[key.removeprefix("oce_")]


def fmt(v):
    """Four significant digits; whole numbers above 10^4."""
    return f"{v:.0f}" if abs(v) >= 1e4 else f"{v:#.4g}"


def se(v):
    """Standard error of the mean over replications."""
    return v.std(ddof=1) / np.sqrt(v.size)


def mean_se(v, decimals):
    return f"{v.mean():.{decimals}f} ({se(v):.{decimals}f})"


def load(stem):
    path = RESULTS_DIR / f"{stem}.npz"
    return np.load(path) if path.exists() else None


def main():
    print("Table 3 / Figure 1: empirical risk R_T and cumulative decision loss "
          "(means over replications)\n")
    for stem, title, methods in PANELS:
        d = load(stem)
        if d is None:
            print(f"{title}: no results/{stem}.npz\n")
            continue
        alpha = float(d["alpha"])
        print(title)
        print(f"  {'method':28s}{'R_T':>12s}{'sum ell':>14s}{'meets alpha':>14s}")
        for key in methods:
            risk, dec = d[f"{key}/risk"], d[f"{key}/cum_decision"]
            print(f"  {label(key):28s}{fmt(risk.mean()):>12s}{fmt(dec.mean()):>14s}"
                  f"{np.sum(risk <= alpha):>9d}/{risk.size}")
        print()

    d = load("fraud")
    if d is not None:
        n = d["seeds"].size
        print(f"Table 6: fraud detection, means over {n} orderings "
              "(standard errors in parentheses); FPR and TPR flag score >= 1/2")
        print(f"  {'method':18s}{'sum ell':>22s}{'(1/T) sum L (x1e-4)':>22s}"
              f"{'FPR':>16s}{'TPR':>16s}{'AUC':>16s}")
        for key in FRAUD_METHODS:
            dec, risk = d[f"{key}/cum_decision"], d[f"{key}/risk"] * 1e4
            print(f"  {label(key):18s}{mean_se(dec, 0 if dec.mean() >= 1e4 else 3):>22s}"
                  f"{mean_se(risk, 2):>22s}" + "".join(
                      f"{mean_se(d[f'{key}/{m}'], 3):>16s}" for m in ("fpr", "tpr", "auc")))
        print()

    d = load("portfolio")
    if d is not None:
        print("Portfolio, average equity share and the same share held constant")
        print(f"  {'method':28s}{'mean share':>12s}{'its sum ell':>14s}{'constant':>12s}")
        for key in ["oce_buffered_ogd", "oce_buffered_ogd_v", "oce_anytime_coco", "rucc",
                    "cost_ogd"]:
            print(f"  {label(key):28s}{float(d[key + '/mean_share']):>12.2f}"
                  f"{d[key + '/cum_decision'][0]:>14.3f}"
                  f"{float(d[key + '/mean_share_decision']):>12.3f}")
        print(f"  best constant share for the decision loss: "
              f"{float(d['best_constant_share']):.2f} "
              f"(sum ell {float(d['best_constant_decision']):.2f})")
        print(f"  largest constant share meeting the CVaR target: "
              f"{float(d['largest_safe_constant_share']):.2f}")
        print(f"  Fixed lambda-hat: {float(d['fixed_lambda_hat']):.2f}")

    print("\nRounds on which Anytime COCO's exponent guard (src/anytime_coco.py) was "
          "reached, summed over replications")
    for stem, title, methods in PANELS:
        d = load(stem)
        if d is None:
            continue
        for key in methods:
            if "anytime_coco" in key and f"{key}/exponent_clips" in d:
                print(f"  {title.split(' (alpha')[0]:34s}{label(key):28s}"
                      f"{int(d[key + '/exponent_clips'].sum()):>6d}")


if __name__ == "__main__":
    main()
