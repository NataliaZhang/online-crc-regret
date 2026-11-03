"""Checks that the reproduction pipeline has not changed.

  * Rerunning a few manufacturing realizations, and one portfolio method,
    gives the values in `reference_values.json`. These are the outputs of
    `scripts/reproduce_all.sh` at the paper's configuration, i.e. the runs
    behind the paper's figures and tables.
  * The saved results in results/ (written by reproduce_all.sh) give the
    numbers printed in Tables 3 and 6 of the paper, never reach Anytime
    COCO's exponent guard, and agree with the selection records in
    docs/selection_records/.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.manufacturing.run import run_batch
from experiments.portfolio import run as portfolio_run
from scripts.print_tables import fmt
from src.metrics import empirical_cvar

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RECORDS = ROOT / "docs" / "selection_records" / "tightened_anytime_coco"
REFERENCE = json.loads((Path(__file__).with_name("reference_values.json")).read_text())

#: Table 3 of the paper: (empirical risk, cumulative decision cost) as printed.
TABLE_3 = {
    "manufacturing_mean": {"buffered_ogd": ("0.002459", "0.3384"), "buffered_ogd_v": ("0.002456", "0.3311"),
                           "anytime_coco": ("0.002289", "0.01959"),
                           "tightened_anytime_coco": ("0.0008234", "0.1238"), "cc": ("0.05149", "95.61")},
    "manufacturing_cvar": {"oce_buffered_ogd": ("0.003330", "1.012"), "oce_buffered_ogd_v": ("0.04212", "5.283"),
                           "oce_anytime_coco": ("0.01342", "0.03825"), "rucc": ("0.04989", "26.94"),
                           "cc": ("0.09420", "95.85")},
    "fraud": {"anytime_coco": ("0.0002895", "166940"), "tightened_anytime_coco": ("0.0001255", "722421"),
              "coco": ("0.0003603", "470472"), "cc": ("0.0004894", "1001163")},
    "portfolio": {"oce_buffered_ogd": ("0.004440", "-1.772"), "oce_buffered_ogd_v": ("0.007656", "-1.453"),
                  "oce_anytime_coco": ("0.006621", "-1.723"), "rucc": ("0.009976", "-1.166"),
                  "fixed": ("0.01987", "1.883")},
}
#: Table 6: sum ell (s.e.), (1/T) sum L x 1e4 (s.e.), soft FPR, soft TPR, AUC.
TABLE_6 = {"anytime_coco": ("166940", "39631", "2.90", "0.42", "0.330", "0.928", "0.947"),
           "tightened_anytime_coco": ("722421", "242703", "1.25", "0.32", "0.672", "0.966", "0.811"),
           "coco": ("470472", "184087", "3.60", "0.54", "0.390", "0.919", "0.794"),
           "cc": ("1001163", "61838", "4.89", "0.01", "0.980", "0.765", "0.034")}


@pytest.mark.parametrize("target,runs", [("mean", [0, 1, 2, 3]), ("cvar", [0])])
def test_manufacturing_realizations_rerun(target, runs):
    ends, _, _ = run_batch(runs, target)
    ref = REFERENCE[f"manufacturing_{target}"]
    for key, vals in ref.items():
        for name in ("risk", "cum_decision"):
            np.testing.assert_allclose(ends[key][name], vals[name][:len(runs)], rtol=1e-10, atol=0)


@pytest.mark.skipif(not portfolio_run.DATA_PATH.exists(), reason="needs data/portfolio_returns.npz")
def test_portfolio_oce_buffered_ogd_rerun():
    env = portfolio_run.Environment(*portfolio_run.load_window()[1:])
    kind, alg = portfolio_run.methods(env)["oce_buffered_ogd"]
    L, lam = portfolio_run.rollout(env, alg, kind)
    ref = REFERENCE["portfolio"]["oce_buffered_ogd"]
    assert empirical_cvar(L, portfolio_run.C.BETA) == pytest.approx(ref["risk"], rel=1e-10)
    assert env.decision_loss(np.arange(env.T), lam).sum() == pytest.approx(ref["cum_decision"], rel=1e-10)


def load(stem):
    path = RESULTS / f"{stem}.npz"
    if not path.exists():
        pytest.skip(f"results/{stem}.npz missing (run scripts/reproduce_all.sh)")
    return np.load(path)


@pytest.mark.parametrize("stem", list(TABLE_3))
def test_saved_results_give_table_3(stem):
    d = load(stem)
    for key, (risk, dec) in TABLE_3[stem].items():
        assert (fmt(d[f"{key}/risk"].mean()), fmt(d[f"{key}/cum_decision"].mean())) == (risk, dec)
        assert d[f"{key}/exponent_clips"].sum() == 0


def test_saved_results_give_table_6():
    d = load("fraud")
    se = lambda v: v.std(ddof=1) / np.sqrt(v.size)  # noqa: E731
    for key, expected in TABLE_6.items():
        dec, risk = d[f"{key}/cum_decision"], d[f"{key}/risk"] * 1e4
        got = (f"{dec.mean():.0f}", f"{se(dec):.0f}", f"{risk.mean():.2f}", f"{se(risk):.2f}",
               f"{d[key + '/soft_fpr'].mean():.3f}", f"{d[key + '/soft_tpr'].mean():.3f}",
               f"{d[key + '/auc'].mean():.3f}")
        assert got == expected


def test_selection_records_agree_with_the_reported_runs():
    mean = load("manufacturing_mean")
    rows = np.genfromtxt(RECORDS / "tuning_manufacturing.csv", delimiter=",", names=True, dtype=None,
                         encoding=None)
    selected = rows[rows["scale"] == 100.0][0]
    assert mean["tightened_anytime_coco/risk"][:60].mean() == pytest.approx(selected["risk"], rel=1e-12)
    assert mean["tightened_anytime_coco/cum_decision"][:60].mean() == pytest.approx(selected["decision"],
                                                                                   rel=1e-12)
    summary = json.loads((RECORDS / "selection_summary.json").read_text())
    assert mean["anytime_coco/risk"][:60].mean() == pytest.approx(summary["manufacturing"]["R_AC"], rel=1e-12)

    fraud = load("fraud")
    runs = np.genfromtxt(RECORDS / "tuning_fraud_gamma_runs.csv", delimiter=",", names=True)
    final = runs[(runs["frac"] == 0.4) & (runs["scale"] == summary["fraud_final"]["selected_scale"])]
    seeds = list(fraud["seeds"])
    assert sorted(final["seed"].astype(int)) == [16, 17, 18, 19, 20]
    for row in final:
        i = seeds.index(int(row["seed"]))
        assert fraud["tightened_anytime_coco/risk"][i] == pytest.approx(row["risk"], rel=1e-9)
        assert fraud["tightened_anytime_coco/cum_decision"][i] == pytest.approx(row["decision"], rel=1e-9)
