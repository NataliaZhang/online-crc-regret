# Online Conformal Risk Control with Regret Guarantees via Constrained Online Optimization

Code for the paper by Christopher Yeh, Natalia Zhang, Yisong Yue and Adam Wierman, [arXiv:2612.35662](https://arxiv.org/abs/2612.35662).

It reproduces the paper's three experiments (adaptive manufacturing, credit-card fraud detection and portfolio allocation) as reported in version v1: Figure 1 (main text), and Figures 2 to 6 and Tables 3 and 6 (Appendix A).

## Algorithms

| Paper | Code |
|---|---|
| A-COCO, Anytime COCO for online CRC (Algorithm 1) | `src/anytime_coco.py`, `AnytimeCOCO` |
| Tightened A-COCO (A-COCO at the tightened target α − γ of Theorem 4.4, with γ set per environment) | `AnytimeCOCO(..., gamma=...)` |
| Buffered OGD and Buffered OGD-V (Algorithm 2, constant step size and buffer, budget w(t) = v(T)) | `src/buffered_ogd.py`, `BufferedOGD` |
| OCE threshold learner (Algorithm 5) with the CVaR disutility | `src/oce.py`, `OCEThreshold` |
| OCE A-COCO (Algorithm 6) | `src/anytime_coco.py`, `OCEAnytimeCOCO` |
| OCE Buffered OGD(-V) (Algorithm 7) | `BufferedOGD(..., threshold=OCEThreshold(...))` |
| CC (Lekeufack et al.), RUCC (Chen et al.), COCO (Sinha and Vaze) | `src/cc.py`, `src/rucc.py`, `src/coco.py` |
| Cost-only OGD (projected OGD on the decision cost alone) | `src/cost_ogd.py`, `CostOGD` |
| Fixed-λ̂ (portfolio baseline) | `experiments/portfolio/run.py`, `fixed_lambda` |
| Empirical and running CVaR | `src/metrics.py` |

In the two CVaR settings, Figure 1(b) and (d) also show the base algorithms Buffered OGD and A-COCO, run at the settings of their OCE versions against the raw constraint L_t ≤ α and scored by CVaR (result keys `buffered_ogd`, `anytime_coco`; the OCE versions are `oce_*`).

Appendix A.1 describes how the algorithms are run (normalization, rate multiplier, initial accumulator, OCE threshold domain).

## Installation

Python 3.12 and the pinned packages:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The figures typeset their text with LaTeX (matplotlib `text.usetex`), so drawing them also needs a TeX installation providing `latex`, `dvipng` and the EC fonts (for example TeX Live or MacTeX). The experiments and tests do not need LaTeX. All commands below are run from the repository root.

## Data

- **Manufacturing** is synthetic.
- **Credit-card fraud detection:** download `creditcard.csv` (284,807 transactions, 492 frauds) from <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> (free Kaggle account; Database Contents License v1.0) and place it at `data/creditcard.csv`. The experiment does all preprocessing itself (orderings, the 20% pretraining split, standardization, network training).
- **Portfolio allocation:** build `data/portfolio_returns.npz` from Yahoo Finance (`^SP500TR`) and FRED (`DGS10`). This needs network access and `yfinance`:

  ```bash
  pip install yfinance
  python -m scripts.fetch_portfolio_data
  ```

  The script never overwrites an existing file unless you pass `--force`. The returns are not distributed with the code; the price data are subject to the terms of use of Yahoo Finance. The providers can revise their series, so a download need not match the paper's data. The paper used a snapshot taken on 2026-09-07; a download on 2026-10-28 (yfinance 1.7.0) reproduced its evaluation window exactly.

To check that your data files are the ones used in the paper, run:

```bash
python -m scripts.check_data
```

This compares `creditcard.csv` with the SHA-256 of the paper's file. For the portfolio returns, it compares the content of the evaluation window (1991 to 2025) with the paper's and lists any years that differ.

## Reproducing the paper

With both data files in place:

```bash
bash scripts/reproduce_all.sh
```

This runs the three experiments, draws all six figures into `figures/` and prints the tables. It takes about 7 minutes on a 10-core laptop. The files in `figures/` were produced by this command and are byte-identical to the figures in the paper.

### Individual experiments

Runs are seeded and deterministic. Each writes to `results/`. `--workers N` sets the number of processes (default 8; fraud detection needs about 0.6 GB per worker).

| Experiment | Command | Output | Runtime |
|---|---|---|---|
| Manufacturing, mean and CVaR targets (N = 1000 realizations each) | `python -m experiments.manufacturing.run` (`--target mean` or `--target cvar` for one) | `results/manufacturing_{mean,cvar}.npz` | 6 min |
| Credit-card fraud detection (10 orderings) | `python -m experiments.fraud.run` | `results/fraud.npz` | 25 s |
| Portfolio allocation (one run, T = 8742) | `python -m experiments.portfolio.run` | `results/portfolio.npz` | 15 s |

### Figures and tables

```bash
python -m scripts.make_figures    # Figures 1-6 -> figures/ (skips any whose results are missing)
python -m scripts.print_tables    # Tables 3 and 6, and the portfolio equity shares of Appendix A.4
```

| Paper | File |
|---|---|
| Figure 1: decision cost versus empirical risk, panels (a) to (d) | `figures/main_experiments.png` |
| Figure 2: manufacturing, mean target | `figures/appendix_manufacturing_trajectories.png` |
| Figure 3: manufacturing, CVaR target | `figures/appendix_manufacturing_oce_trajectories.png` |
| Figure 4: fraud detection, per-round averages | `figures/appendix_fraud_trajectories.png` |
| Figure 5: fraud detection, ROC curves | `figures/appendix_fraud_roc.png` |
| Figure 6: portfolio allocation | `figures/appendix_portfolio_vol_target_trajectories.png` |

`print_tables` prints Table 3 (the coordinates of the points of Figure 1), Table 6 (fraud metrics, means with standard errors over the ten orderings), the portfolio's average equity shares and constant-share comparisons, and how often A-COCO's exponent guard was reached (never, in the paper's runs). In Figure 1 and Table 6, error bars and parentheses are ±1 standard error over replications (manufacturing: 1000 realizations; fraud detection: ten orderings); the portfolio is a single run.

## Settings and where they come from

Every setting of the experiments is in the `config.py` of its environment:

- `experiments/manufacturing/config.py` (Tables 4 and 5);
- `experiments/fraud/config.py`;
- `experiments/portfolio/config.py`.

The step sizes, buffers, budgets v(T) and threshold domains that the paper states as formulas in T are computed from these values in each `run.py`.

[`docs/HYPERPARAMETERS.md`](docs/HYPERPARAMETERS.md) records, for every setting, whether it is prescribed by the theory, fixed by design, inherited, or selected on runs. For the selected settings it gives how they were selected, on which runs, whether those runs overlap the reported ones, and whether the selection can be rerun today. The selection records for Tightened A-COCO are in `docs/selection_records/`.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests check the implementations against the updates in the paper:
- Algorithms 1, 2 and 5 to 7;
- CC, RUCC, COCO and cost-only OGD;
- the threshold comparison lemma, and the safety bound of Theorem 4.6.

They also check:
- the properties of the fraud environment stated in Appendix A.3;
- that rerunning a few realizations reproduces the reported numbers;
- that the saved results reproduce Tables 3 and 6.

Tests that need data or saved results are skipped when those are missing.

## Repository layout

```
src/                    the online algorithms and baselines, and the empirical CVaR
experiments/            one package per environment: config.py (settings), run.py
  manufacturing/
  fraud/                also data.py (orderings, split) and network.py (frozen features)
  portfolio/
scripts/                figures, tables, data download and check, reproduce_all.sh
docs/                   HYPERPARAMETERS.md and the selection records
tests/
figures/                the paper's experiment figures
data/                   place the data files here (not distributed)
results/                written by the experiments
```

## Citation

See `CITATION.cff`.

```bibtex
@misc{yeh2026onlineconformalriskcontrol,
  title         = {Online Conformal Risk Control with Regret Guarantees via Constrained Online Optimization},
  author        = {Christopher Yeh and Natalia Zhang and Yisong Yue and Adam Wierman},
  year          = {2026},
  eprint        = {2612.35662},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.35662}
}
```

## License

MIT (see `LICENSE`).
