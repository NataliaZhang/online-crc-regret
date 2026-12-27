"""Manufacturing: environment parameters and method settings.

Values from the appendix tables "Manufacturing environment parameters" and
"Manufacturing hyperparameters". Step sizes, buffers and budgets are
derived from these in `run.py`.
"""

# --- environment ------------------------------------------------------------
T = 2000            # horizon
N_RUNS = 1000       # independent realizations
SEED = 42           # realization i uses seeds derived from SEED and i
ALPHA = 0.05        # risk target
BETA = 0.95         # CVaR level (CVaR target)
LAM_MAX = 1.0       # decision set [0, LAM_MAX]

# demand r_t = clip(R0 + A_R sin(2 pi t / P_R) + N(0, SIGMA_R^2), 0, LAM_MAX)
R0, A_R, SIGMA_R, P_R = 0.02, 0.01, 0.002, 400.0
# condition p_t = clip(P0 + A_P sin(2 pi t / P_P) + N(0, SIGMA_P^2), P_MIN, P_MAX)
P0, A_P, SIGMA_P, P_P = 2.0, 0.8, 0.05, 500.0
P_MIN, P_MAX = 1.0, 3.0

# Lipschitz constants of ell_t(lambda) = (lambda - r_t)^2 and
# L_t(lambda) = (lambda / LAM_MAX)^p_t on [0, LAM_MAX]
G_ELL = 2.0 * LAM_MAX
G_L = P_MAX / LAM_MAX

# --- cost-only OGD (both targets; the same runs, scored by mean risk and by CVaR) ---
COST_OGD = dict(lam_init=0.1,       # lambda_1
                step_mult=0.25,     # eta_t = 0.25 / sqrt(2 sum_{s<=t} ell_s'(lambda_s)^2),
                grad_sq_init=1e-3)  #   the sum initialized at 1e-3

# --- mean target -----------------------------------------------------------
MEAN = dict(
    cc_eta=0.1,                      # CC, lambda_1 ~ U[0, 1]
    buffered_eta_mult=16.0,          # Buffered OGD(-V): eta = 16 / sqrt(T)
    buffered_buffer_exp=0.5,         # buffer T^(-1/2)
    budget_scale=2.0,                # Buffered OGD-V: v(T) = floor(2 T^(1/4)) = 13
    budget_exp=0.25,
    anytime_lam_init=0.1,            # Anytime COCO
    anytime_rate_scale=1.0,
    anytime_grad_sq_init=0.1,
    tightened_gamma=0.04,                  # Tightened Anytime COCO: margin gamma (target alpha - gamma = 0.01)
    tightened_rate_scale=100.0,            #   other settings as Anytime COCO
)

# --- CVaR_0.95 target -------------------------------------------------------
CVAR = dict(
    cc_eta=0.1,                      # CC, lambda_1 ~ U[0, 1]
    rucc_lam_init=0.1,               # RUCC
    rucc_step=0.15,
    buffered_eta_mult=0.5,           # OCE Buffered OGD(-V): eta = 0.5 / sqrt(T)
    buffered_buffer_exp=0.25,        # OCE Buffered OGD: buffer T^(-1/4)
    budget_scale=2.0,                # OCE Buffered OGD-V: v(T) = floor(2 sqrt(T)) = 89,
    budget_exp=0.5,                  #   buffer sqrt((v(T) + 1) / T)
    anytime_lam_init=0.1,            # OCE Anytime COCO (and Anytime COCO, below)
    anytime_rate_scale=100.0,
    anytime_grad_sq_init=0.01,
    threshold_S=(0.0, 1.0),          # OCE threshold domain S; margin gamma = ALPHA / sqrt(T)
)
# Figure 1(b) also shows the base algorithms Buffered OGD and Anytime COCO, run
# at the settings of their OCE versions above against the raw constraint
# L_t <= ALPHA (Anytime COCO with G = max(G_ELL, G_L)), scored by CVaR.
