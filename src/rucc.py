"""RUCC (Algorithm 1 of Chen et al., "Adversarially Robust Control of
Conditional Value-at-Risk via Rockafellar-Uryasev Conformal Inference"), a
CVaR controller that does not use the decision loss.

With the Rockafellar-Uryasev threshold c_t learned by AdaGrad-FTRL over
[R_min, R_max]:

    lambda_{t+1} = lambda_t - step * (c_t + [r_t - c_t]_+ / (1 - beta) - alpha)
    q_t          = q_{t-1} + (1 - 1{r_t > c_t} / (1 - beta))^2,   q_0 = max(1, beta/(1-beta))^2
    c_{t+1}      = argmin_{c in [R_min, R_max]} sqrt(q_t) (c - c_0)^2
                       + sum_{s<=t} (c + [r_s - c]_+ / (1 - beta))

with c_1 = c_0 = (R_min + R_max) / 2 and step = step0 (lam_max - lam_min).
lambda_t is not projected; when it lies outside [lam_min, lam_max] the
observed loss is taken to be R_min or R_max.
"""
import numpy as np
from scipy.optimize import minimize_scalar


class RUCC:
    def __init__(self, lam_min, lam_max, R_min, R_max, alpha, beta, step0, lam_init):
        self.lam_min, self.lam_max = lam_min, lam_max
        self.R_min, self.R_max = R_min, R_max
        self.alpha = alpha
        self.scale = 1.0 / (1.0 - beta)
        self.step_size = step0 * (lam_max - lam_min)
        self.lam = float(lam_init)
        self.c0 = 0.5 * (R_min + R_max)
        self.c = self.c0
        self.q = max(1.0, beta / (1.0 - beta)) ** 2
        self._history = []

    def step(self, loss):
        if self.lam < self.lam_min:
            r_t = self.R_min
        elif self.lam > self.lam_max:
            r_t = self.R_max
        else:
            r_t = float(loss)
        c_t = self.c
        ell_ru = c_t + self.scale * max(r_t - c_t, 0.0)
        self.lam = float(self.lam - self.step_size * (ell_ru - self.alpha))

        g_t = 1.0 - (self.scale if r_t > c_t else 0.0)
        self.q = self.q + g_t ** 2
        eta_t = 1.0 / (2.0 * np.sqrt(self.q))
        self._history.append(r_t)
        hist = np.asarray(self._history)

        def objective(c):
            return (1.0 / (2.0 * eta_t) * (c - self.c0) ** 2
                    + np.sum(c + self.scale * np.maximum(hist - c, 0.0)))

        self.c = float(minimize_scalar(objective, bounds=(self.R_min, self.R_max),
                                       method="bounded").x)
        return self.lam
