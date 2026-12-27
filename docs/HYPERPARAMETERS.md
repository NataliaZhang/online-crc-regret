# Where the experimental settings come from

This document records the origin of every setting of the experiments in the paper (Section 5 and Appendix A). The values themselves are set in `experiments/*/config.py`; settings that the paper states as formulas in T (step sizes, buffers, budgets, threshold domains) are computed from those values in each `run.py`. The account below agrees with Appendix A of the arXiv version, which summarizes it.

Each setting is in one of the following categories:

| Category | Meaning |
|---|---|
| **Theory** | Prescribed by a result in the paper. |
| **Design** | Fixed by the design of the experiment, not compared against alternatives on method performance. |
| **Inherited / default** | Taken from prior work or its code, or the algorithm's own default, and not tuned. |
| **Selected** | Chosen by comparing values on runs of the experiment. |
| **Set by the authors** | A value set by the authors in place of an earlier selected value. |

For selected settings, the tables give the procedure, the runs it used, whether those runs overlap the reported ones, and whether the selection can be rerun today. "Rerunnable" means the procedure ran on an implementation that gives the same numbers as this repository, so it could be redone with this code (no selection script is included). "Not rerunnable" means it depended on code, an environment version or a threshold domain that no longer exists, so only its description survives. No selection was rerun with the code in this repository.

## Summary: selection and the reported runs

Most selections used runs that are also reported:

- **Manufacturing:** the selections used the first 60 or 100 of the N = 1000 reported realizations, or all 1000 of them for the mean-target buffer of Buffered OGD-V, except the step-size multipliers, CVaR buffer and budget scale of the buffered methods, which were selected on an earlier version of the environment.
- **Fraud detection:** the tuned settings were selected on seeds 16 to 20, which are five of the ten reported orderings (seeds 13 to 22).
- **Portfolio allocation:** the one selected setting (the rate multiplier and accumulator of OCE Anytime COCO) used three windows, one of which is the evaluation window. The risk aversion and the Lipschitz constants were computed from the data in hindsight.
- **Cost-only OGD** is the exception: its step-size multiplier was selected on development data not used in the reported runs, namely other manufacturing realizations, a portfolio window before the evaluation window, and in fraud detection other orderings (seeds 0 to 4) of the same transactions (below).

## Conventions shared by all environments

| Setting | Value | Category | Notes |
|---|---|---|---|
| Anytime COCO normalization | D in the loss scaling 2DG and the AdaGrad step of Algorithm 1 | Design | D = diam(Λ) = 1 in the scalar environments. In fraud detection D = 10 is a fixed constant (Appendix A.1), not the diameter of Λ: the ball of radius 100 has diameter 200. |
| Anytime COCO rate multiplier and initial AdaGrad accumulator | per environment, below | Selected (except where noted) | Theorem 4.3 is stated for multiplier 1 and accumulator 0. |
| Exponent guard in Anytime COCO | ν_t Q_t capped at 100 | Design | A guard against overflow. It is never reached in the reported runs: `python -m scripts.print_tables` prints the count, 0 for every run. |
| Tightened Anytime COCO | Anytime COCO at target α − γ | Design; γ and the multiplier set per environment (below) | The runs follow the tightening construction but not the parameter choice of Theorem 4.4: its margin γ = B_T/T is about 9·10²α in manufacturing and 2·10⁵α in fraud detection, which would give a negative tightened target. The theorem's zero-safety-gap guarantee is not claimed for these runs. |
| OCE threshold domain | S_γ = S ∩ [α − γ/β, α] with γ = γ̄/√T, γ̄ = α; start at the midpoint of S_γ | Theory | Appendix A.1; L_t(0) = 0 gives γ̄ = α. |
| Buffered OGD-V budget | w(t) = v(T) | Theory | The known-horizon choice of Theorem F.5. |
| Base algorithms in Figure 1(b), (d) | Buffered OGD and Anytime COCO at the settings of their OCE versions, against the raw constraint L_t ≤ α (Anytime COCO with G = max(G_ℓ, G_L)), scored by CVaR | Design | Not selected separately. |
| Cost-only OGD | projected OGD on ℓ_t with η_t = c D / √(2(g₀ + Σ_{s≤t} ‖∇ℓ_s‖²)), g₀ = 10⁻³; D = 1 on [0, 1]; in fraud detection, projection onto the ball of radius 100 with the constant D = 10 of COCO and Anytime COCO; starts at the shared λ₁ (0.1 in manufacturing, 0.5 in portfolio, the random λ₁ in fraud detection) | Design; c Selected (below) | |
| CC, RUCC | iterate not projected; the played decision is the iterate clipped to Λ; RUCC uses the end of its loss range in place of the realized loss while its iterate is outside Λ | Inherited | As in Lekeufack et al. and Chen et al. |

## Manufacturing (`experiments/manufacturing/config.py`)

Reported runs: N = 1000 realizations, realization i drawn with seed 42 + i, shared by all methods and both targets.

| Setting | Value | Method / target | Category | How obtained | Selection runs | Overlap with reported runs | Rerunnable |
|---|---|---|---|---|---|---|---|
| Environment (T, λ_max, α, r₀, A_r, σ_r, P_r, p₀, A_p, σ_p, P_p, p range) | Table 4 | all | Design | Demand was placed inside the safe region; an earlier version of the environment had higher demand (r₀ = 0.5, A_r = 0.3). | n/a | n/a | n/a |
| N, seeds | 1000; 42 + i | all | Design | | | | |
| CVaR level β | 0.95 | CVaR target | Design | | | | |
| Step-size multiplier c | 16 (η = 16/√T) | Buffered OGD(-V), mean | Selected | Grid c ∈ {0.5, 1, 2, 4, 8, 16, 32} × buffer exponent ∈ {0.25, 0.5, 1}; highest average utility (−Σℓ) among settings with mean risk ≤ 1.2α. Not re-selected after the environment was revised. | 20 realizations (seeds 0 to 19) of the earlier environment | No (different environment and seeds) | No (script removed; earlier environment and algorithm versions) |
| Buffer | T^(−1/2) | Buffered OGD, mean | Theory | The balanced buffer D/√T of Theorem 4.6 with v ≡ 0. The earlier grid's best exponent was 1; it was replaced by the theory's 1/2. | | | |
| Buffer | T^(−1/2), not the theorem's √((v+1)/T) ≈ 0.084 | Buffered OGD-V, mean | Selected | Both meet the target; the theorem's buffer triples the decision cost (Σℓ 1.018 vs 0.331), so the Buffered OGD buffer was kept. | all 1000 reported realizations | Yes | Rerunnable |
| Budget v(T) | ⌊2T^(1/4)⌋ = 13 | Buffered OGD-V, mean | Scale Selected; exponent Design | Scale 2 from the earlier grid (scales {0, 0.5, 1, 2}, exponent 1/2 there); exponent 1/4 is a design choice (Theorem 4.6 needs v(T) = o(T)). | as the c grid | No | No |
| Step-size multiplier c | 0.5 (η = 0.5/√T) | OCE Buffered OGD(-V), CVaR | Selected | The same earlier grid for the OCE versions, with CVaR ≤ 1.2α. The value equals the step D/(G_ℓ√T) of Theorem 4.6 (G_ℓ = 2). | 20 realizations of the earlier environment | No | No |
| Buffer | T^(−1/4) | OCE Buffered OGD, CVaR | Selected | Same earlier grid. | as above | No | No |
| Buffer | √((v+1)/T) ≈ 0.212 | OCE Buffered OGD-V, CVaR | Theory | Theorem 4.6, Corollary G.7. | | | |
| Budget v(T) | ⌊2√T⌋ = 89 | OCE Buffered OGD-V, CVaR | Scale Selected; exponent Design | Scale 2 from the earlier grid. | as the c grid | No | No |
| λ₁ | uniform on [0, a₁] | buffered methods | Design | | | | |
| Rate multiplier | 1 | Anytime COCO, mean | Selected (equals the default) | Grid {1, 3, 10, 30, 100, 300, 1000, 3000, 10⁴}, lowest average Σℓ among values with mean risk ≤ α. At α = 0.05 the decision cost is flat in the multiplier, and the selection returns Algorithm 2's own value 1 (Sarkar and Sinha). | realizations 0 to 59 | Yes | Rerunnable |
| Initial accumulator | 0.1 | Anytime COCO, mean | Selected | Grid {0, 10⁻³, 10⁻², 0.1, 1}, jointly with the multiplier, same rule (at multiplier 1: Σℓ 0.194, 0.185, 0.105, 0.020, 0.025). | realizations 0 to 59 | Yes | Rerunnable |
| Rate multiplier, accumulator | 100, 0.01 | OCE Anytime COCO, CVaR | Selected | Grid of multipliers {1, 3, 10, 30, 100, 300, 1000, 10⁴} × accumulators {0, 10⁻², 0.1, 1}: lowest average Σℓ with mean CVaR ≤ α. **Selected at the stricter target α = 0.003** (at α = 0.05 every cell meets the target), **with an earlier threshold domain** (the full S = [0, 1], starting at 0.5) that predates S_γ. Not re-selected. | realizations 0 to 59 | Yes | No (threshold domain changed) |
| λ₁ | 0.1 | Anytime COCO, OCE Anytime COCO, RUCC | Inherited / default | Default of the earlier experiment code. | | | |
| Margin γ | 0.04 (target α − γ = 0.01) | Tightened Anytime COCO, mean | Set by the authors | It replaced an earlier selected margin, 0.04886 (target ≈ 1.14·10⁻³, half of Anytime COCO's average safety loss on realizations 0 to 59), at which the multiplier below was selected. | | | |
| Rate multiplier | 100 | Tightened Anytime COCO, mean | Selected | Lowest average Σℓ on the grid {1, 3, 10, …, 10⁴} among multipliers whose mean risk meets α − γ, **at the earlier margin γ = 0.04886**. Not re-selected for γ = 0.04. | realizations 0 to 59 | Yes | Rerunnable at γ = 0.04886; record in `docs/selection_records/` |
| Step size η, λ₁ | 0.1; uniform on [0, 1] | CC | Inherited / default; Design | Default of the earlier experiment code. | | | |
| Outer step size | 0.15 | RUCC, CVaR | Selected | Grid {0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1}: smallest step at which at least 95% of the selection realizations meet CVaR ≤ α (CVaR on a 4001-point threshold grid). Chen et al. use 0.05. | realizations 0 to 99 | Yes | Rerunnable |
| RUCC loss range, OCE domain S | [0, 1] | CVaR | Design | The range of L_t. | | | |
| Step-size multiplier c | 0.25 | Cost-only OGD, both targets | Selected | Grid {0.25, 1, 4}: lowest mean decision cost on the development runs (risk not used). | realizations 1000 to 1199 | No | Rerunnable |

## Credit-card fraud detection (`experiments/fraud/config.py`)

Reported runs: ten random orderings of the transactions, seeds 13 to 22.

| Setting | Value | Method | Category | How obtained | Selection runs | Overlap with reported runs | Rerunnable |
|---|---|---|---|---|---|---|---|
| Orderings | seeds 13 to 22 | all | Design | Seed 16 is the one in the code of Sinha and Vaze; seeds 16 to 20 were used first, and 13 to 15, 21 and 22 were added later. | | | |
| Pretraining split and standardization | first 20% of each ordering | all | Design | | | | |
| Network | 29-10-1, sigmoid, Adam, 10 epochs, batch 256, learning rate 3·10⁻³, initialization seed 0 | all | Design | Set by hand and not tuned. Before the schedule was fixed, 5 and 40 epochs were compared on seed 16 (cross-validated and online AUC); no value was selected from that comparison. | | | |
| Target | α = 5·10⁻⁴ | all | Design | Moved from 10⁻³, at which the shared random start λ₁ already met the target on the reported orderings, so CC never moved; at 5·10⁻⁴ λ₁ violates the target and CC has to act. All selected settings below were re-selected at 5·10⁻⁴. | | | |
| λ₁ | uniform on [0, 1]¹¹, shared | all | Design | | | | |
| Decision set | ball of radius 100 | COCO, Anytime COCO | Inherited | Code of Sinha and Vaze. | | | |
| D | 10 | COCO, Anytime COCO | Inherited (COCO); Design (Anytime COCO) | COCO's step numerator from the code of Sinha and Vaze; Anytime COCO uses the same D so that both share a step-size scale (the ball's diameter is 200). | | | |
| Accumulator, queue, loss scaling | 10⁻³; signed queue; unscaled losses | COCO | Inherited | Code of Sinha and Vaze. | | | |
| Rate | 1.30566 | COCO | Selected | Rule for all fraud selections: lowest average Σℓ over the selection seeds among grid values whose cumulative safety gap Σ_t(L_t(λ_t) − α) is ≤ 0 on **each** selection seed. Grid: 54 points on [10⁻², 30], refined with about 50 points on [0.9, 2.4]. Feasibility is not monotone in the rate (1.31 and 1.40 meet the rule, 1.48 and 1.57 do not). | seeds 16 to 20 | Yes (5 of 10) | No (selection scripts not kept; grid and rule documented here) |
| Rate multiplier | 37814.1 | Anytime COCO | Selected | Same rule; 54 points on [10², 10⁷], refined with 30 points on [3.4·10⁴, 4.5·10⁴]. | seeds 16 to 20 | Yes | No (as above) |
| Initial accumulator | 0 | Anytime COCO | Inherited / default | Algorithm 2's own value. | | | |
| Margin γ | 2·10⁻⁴ = 0.4α | Tightened Anytime COCO | Selected | Chosen by hand from {0.30, 0.35, 0.40, 0.45}α using the results on the selection seeds (0.30 had the lowest decision cost there). All four candidates were also run on the ten reported orderings. An earlier pass with the manufacturing rule (target = half of Anytime COCO's safety loss) gave 0.504α and was replaced by this choice. | seeds 16 to 20 (+ all ten for the candidates) | Yes | Record in `docs/selection_records/` |
| Rate multiplier | 60565.52 | Tightened Anytime COCO | Selected | For each candidate γ: 14 multipliers on [4·10⁴, 6.86·10⁴], same rule with α − γ in place of α. Multipliers ≥ 7.4·10⁵ were excluded because the exponent guard is reached there. | seeds 16 to 20 | Yes | Record in `docs/selection_records/` |
| Step size η, initialization w₁ | 0.184774, 0.5 | CC | Selected | Same rule; 54 values of η on [2.5·10⁻⁴, 10⁴] for each w₁ ∈ {0, 0.25, 0.5, 1}. | seeds 16 to 20 | Yes | No (as for COCO) |
| CC on the segment | λ_t = c_t λ₁ + (1 − c_t) λ_safe | CC | Design | CC receives no decision-cost information. | | | |
| Step-size multiplier c | 4 | Cost-only OGD | Selected | Grid {0.25, 1, 4}: lowest mean decision cost on the development orderings (risk not used). | seeds 0 to 4 | No (other orderings of the same transactions) | Rerunnable |

## Portfolio allocation (`experiments/portfolio/config.py`)

Reported run: a single pass over the evaluation window 1991-01-01 to 2025-12-31 (T = 8742).

| Setting | Value | Method | Category | How obtained | Selection data | Overlap with reported run | Rerunnable |
|---|---|---|---|---|---|---|---|
| β, α | 0.85, 0.01 | all | Inherited | Chen et al. | | | |
| Outer step size | 0.05 | RUCC | Inherited | Chen et al. | | | |
| Evaluation window | 1991-01-01 to 2025-12-31 | all | Design | | | | |
| Safety loss | L_t(λ) = λ σ̂_t | all | Design | A second safety loss (a return-shortfall loss, not reported) entered the selections of A and of the OCE Anytime COCO settings below. | | | |
| Volatility lookback | 20 trading days | all | Design | | | | |
| Risk aversion A | 10 (the coefficient 5 = A/2 of the paper) | all | Design, computed in hindsight | Smallest of the conventional values {1, 2, 3, 5, 10} for which the best constant share for the decision cost lies below the largest constant share meeting the target, in each of the windows 1991 to 2001, 2009 to 2018 and 1991 to 2025 (checked under both safety losses; 2009 to 2018 is the binding window). No method's performance enters the rule. | the three windows | Includes the evaluation window | Rerunnable |
| Step-size multiplier c, buffer | 1, T^(−1/4) | OCE Buffered OGD(-V) | Inherited / default | First values used, not tuned. A coarse check of larger step sizes in an earlier version of the experiment did not improve on them. | | | |
| Budget v(T) | ⌊2√T⌋ = 186 | OCE Buffered OGD-V | Design | Scale shared with manufacturing. | | | |
| Buffer | √((v+1)/T) ≈ 0.146 | OCE Buffered OGD-V | Theory | Theorem 4.6, Corollary G.7. | | | |
| OCE domain S, RUCC range | [−0.5, 0.5] | OCE methods, RUCC | Design | A unit-width range containing the losses. | | | |
| λ₁ | 0.5 | all online methods | Design | | | | |
| Rate multiplier, accumulator | 30, 0.1 | OCE Anytime COCO | Selected | Grid of multipliers {1, 3, 10, 30, 100, 300, 1000} × accumulators {0, 10⁻⁴, 10⁻³, 10⁻², 0.1}: keep cells meeting the CVaR target in every one of the three windows under both safety losses, then take the lowest decision cost summed over windows and losses. **Run with an earlier threshold domain** that predates S_γ; not re-selected. | the three windows | Includes the evaluation window | No (threshold domain changed) |
| G_ℓ, G_L | max_t (\|r_t^rf − r_t^eq\| + 10 σ̂_t²) and max_t σ̂_t over the evaluation window | OCE Anytime COCO | Design, computed in hindsight | The Lipschitz constants Algorithm 1 takes as input. | evaluation window | Yes | Yes (`experiments/portfolio/run.py`, `Environment.lipschitz`) |
| Step-size multiplier c | 0.25 | Cost-only OGD | Selected | Grid {0.25, 1, 4}: lowest decision cost on the development window (risk not used). | 1988-01-05 to 1990-12-31 (T = 749) | No (precedes the evaluation window) | Rerunnable |
| Fixed λ̂ | grid of 1001 values of λ; CVaR over the first 1000 days, minimized over a 4001-point threshold grid | Fixed λ̂ | Design | Its calibration days are part of the evaluation window. | | | |
