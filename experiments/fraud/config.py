"""Credit-card fraud detection: data split, frozen features and method
settings (Section "Credit-card fraud detection" and its appendix)."""
import numpy as np

SEEDS = tuple(range(13, 23))   # one random ordering of the transactions per seed
PRETRAIN_FRAC = 0.2            # first 20% of the ordering: standardization + network training

# 29-10-1 sigmoid network, trained once per seed on the pretraining split;
# its hidden layer is then frozen. Not tuned.
N_HIDDEN = 10
EPOCHS = 10
BATCH = 256
LR = 3e-3
TRAIN_SEED = 0

# Safety target L_t <= alpha with alpha = -log(p_safe) = 5e-4: on a fraud,
# the score must be at least p_safe.
P_SAFE = float(np.exp(-5e-4))
ALPHA = float(-np.log(P_SAFE))

RADIUS = 100.0                 # decision set: the L2 ball of radius 100 in R^11
RECORD_STRIDE = 100            # the per-round curves are stored every 100 rounds

# COCO
COCO_RATE = 1.30566
COCO_D = 10.0                  # numerator of the AdaGrad step size
COCO_GRAD_SQ_INIT = 1e-3

# Anytime COCO (G = sqrt(11) bounds both gradients)
ANYTIME_D = 10.0               # normalization constant D of Algorithm 1 (the ball's diameter is 200)
ANYTIME_RATE_SCALE = 37814.1
ANYTIME_GRAD_SQ_INIT = 0.0

# Tightened Anytime COCO: Anytime COCO at margin gamma with its own rate multiplier
TIGHTENED_GAMMA = 2e-4
TIGHTENED_RATE_SCALE = 60565.521984798586

# Cost-only OGD: projected OGD on ell_t over the same ball, from the shared lambda_1,
# eta_t = 4 * D / sqrt(2 (1e-3 + sum_{s<=t} ||grad ell_s||^2)) with the constant D = 10 above
COST_OGD_STEP_MULT = 4.0
COST_OGD_D = 10.0
COST_OGD_GRAD_SQ_INIT = 1e-3

# Classification metrics: a transaction is flagged when its score is >= 1/2
FLAG_THRESHOLD = 0.5

# CC on the segment from lambda_1 to the safe decision lambda_safe
CC_ETA = 0.184774
CC_W_INIT = 0.5
