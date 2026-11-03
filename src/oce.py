"""The OCE reduction for a CVaR target.

The OCE algorithms run their base algorithm on the surrogate constraint

    g_t^phi(lambda) = s_t + phi(L_t(lambda) - s_t) - alpha,

with the CVaR disutility phi(u) = [u]_+ / (1 - beta), and learn the
threshold s_t by AdaGrad-FTRL over the restricted domain
S_gamma = S cap [alpha - gamma/beta, alpha], starting at its midpoint.
Thresholds are in the units of L_t (alpha is not subtracted).
"""
import numpy as np
from scipy.optimize import minimize_scalar


def cvar_disutility(beta):
    """(phi, dphi, L_phi) for phi(u) = [u]_+ / (1 - beta). `phi` is
    vectorized; `dphi` returns a subgradient, 1 at the kink u = 0."""
    scale = 1.0 / (1.0 - beta)

    def phi(u):
        return np.maximum(u, 0.0) * scale

    def dphi(u):
        if u > 0:
            return scale
        if u < 0:
            return 0.0
        return 1.0

    return phi, dphi, scale


class OCEThreshold:
    """AdaGrad-FTRL threshold s_t over S_gamma.

    `S = [C_min, C_max]` bounds the safety loss and `gamma` is the margin of
    the restricted domain. With omega(r, s) = s + phi(r - s), W the width of
    S_gamma, s_0 its midpoint and G_0 = max(1, L_phi - 1):

        z_t     = 1 - dphi(r_t - s_t)
        G_t     = sqrt(G_{t-1}^2 + z_t^2)
        s_{t+1} = argmin_{s in S_gamma} sum_{u<=t} omega(r_u, s) + (G_t / W) (s - s_0)^2
    """

    def __init__(self, beta, C_min, C_max, alpha, gamma):
        self.phi, self.dphi, self.L_phi = cvar_disutility(beta)
        self.alpha = float(alpha)
        self.S_lo = float(max(C_min, alpha - gamma / beta))
        self.S_hi = float(min(C_max, alpha))
        self.W = self.S_hi - self.S_lo
        self.s0 = 0.5 * (self.S_lo + self.S_hi)
        self.s = float(self.s0)
        self.G = float(max(1.0, self.L_phi - 1.0))
        self._history = []

    def advance(self, r, dphi_val):
        """Update s_t -> s_{t+1} after observing r_t = L_t(lambda_t), where
        `dphi_val` is dphi(r_t - s_t)."""
        z = 1.0 - dphi_val
        G_next = float(np.sqrt(self.G ** 2 + z ** 2))
        self._history.append(float(r))
        hist = np.asarray(self._history, dtype=float)

        def objective(s):
            return np.sum(s + self.phi(hist - s)) + (G_next / self.W) * (s - self.s0) ** 2

        res = minimize_scalar(objective, bounds=(self.S_lo, self.S_hi), method="bounded",
                              options={"xatol": 1e-10 * self.W})
        self.s = float(min(max(res.x, self.S_lo), self.S_hi))
        self.G = G_next
