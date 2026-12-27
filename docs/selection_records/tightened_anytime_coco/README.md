# Selection record: Tightened Anytime COCO

These files are the surviving record of how the margin γ and the rate multiplier of Tightened Anytime COCO were selected (see `docs/HYPERPARAMETERS.md`). They were written by the selection script of the development code, which is not part of this repository; the runs it made use the same algorithm implementation and environments as this repository. Nothing in the reproduction pipeline reads these files.

| File | Content |
|---|---|
| `tuning_manufacturing.csv` | Manufacturing, mean target: the multiplier grid on realizations 0 to 59 at the tightened target α − γ = 1.14·10⁻³. Columns: `scale` (rate multiplier), `risk` and `decision` (means of the average safety loss and of Σℓ over the 60 realizations), `feasible` (risk ≤ α − γ). The selected multiplier is the cheapest feasible one, 100. The reported runs use this multiplier at γ = 0.04 (not re-selected; see `docs/HYPERPARAMETERS.md`). |
| `tuning_fraud_gamma.csv` | Fraud detection: for each candidate γ/α (`frac`) in {0.30, 0.35, 0.40, 0.45}, the multiplier grid on seeds 16 to 20. Columns: `scale`, `risk_worst` (largest average safety loss over the five seeds), `risk` and `decision` (means over the five seeds), `clips` (rounds on which the exponent guard was reached), `tau` = α − γ, `feasible` (the rule of `docs/HYPERPARAMETERS.md` with α − γ in place of α). |
| `tuning_fraud_gamma_runs.csv` | The per-seed runs behind `tuning_fraud_gamma.csv`. `csl` is the cumulative safety gap Σ_t (L_t(λ_t) − α). |
| `selection_summary.json` | The selected values, extracted from the script's summary file with its free-text notes omitted: `manufacturing` (the rule γ = α − R_AC/2, with R_AC Anytime COCO's mean risk on realizations 0 to 59, and the selected multiplier); `fraud_gamma_scan_tuning_seeds` (the selected multiplier for each candidate γ, with its decision cost and worst-seed risk on seeds 16 to 20); `fraud_gamma_scan_reported_seeds` (the four candidates run on the ten reported orderings); `fraud_final` (γ = 0.4α, multiplier 60565.52). |

The records can be checked against the reported runs: R_AC equals Anytime COCO's mean risk over realizations 0 to 59 in `results/manufacturing_mean.npz`, and the fraud rows with γ = 0.4α and multiplier 60565.52 equal seeds 16 to 20 in `results/fraud.npz` (`tests/test_reproduction.py`).
