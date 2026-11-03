"""Portfolio allocation: environment and method settings (Section
"Portfolio allocation" and its appendix). Step sizes, buffers and budgets
are derived from these in `run.py`."""

WINDOW = ("1991-01-01", "2025-12-31")   # evaluation window (T = 8742 trading days)
ALPHA = 0.01                            # CVaR target
BETA = 0.85                             # CVaR level
RISK_AVERSION = 10.0                    # A in the mean-variance decision loss
VOL_LOOKBACK = 20                       # trailing window of sigma_hat_t, in trading days
LAM_INIT = 0.5                          # lambda_1 of every online method

# Our methods (OCE Buffered OGD, OCE Buffered OGD-V)
ETA_MULT = 1.0           # eta = 1 / sqrt(T)
BUFFER_EXP = 0.25        # OCE Buffered OGD: buffer T^(-1/4)
BUDGET_SCALE = 2.0       # OCE Buffered OGD-V: v(T) = floor(2 sqrt(T)) = 186,
BUDGET_EXP = 0.5         #   buffer sqrt((v(T) + 1) / T)
THRESHOLD_S = (-0.5, 0.5)   # OCE threshold domain S; margin gamma = ALPHA / sqrt(T)

# OCE Anytime COCO
ANYTIME_RATE_SCALE = 30.0
ANYTIME_GRAD_SQ_INIT = 0.1

# RUCC
RUCC_STEP = 0.05
RUCC_RANGE = (-0.5, 0.5)    # domain of its Rockafellar-Uryasev threshold

# Fixed lambda-hat: largest grid point whose CVaR over the first days meets ALPHA
FIXED_GRID_SIZE = 1001
FIXED_CALIBRATION_DAYS = 1000
