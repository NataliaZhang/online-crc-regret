"""Buffered OGD and Buffered OGD-V for a scalar decision lambda in [0, D].

Both track the boundary b_t of the safe region of a nondecreasing safety
loss and run projected gradient descent on the decision loss below it, at a
constant buffer:

    a_{t+1}      = max(0, b_{t+1} - buffer)
    lambda_{t+1} = clip(lambda_t - eta * d ell_t(lambda_t), 0, a_{t+1})

with b_1 = D and lambda_1 in [0, a_1]. Writing g_t(lambda) = L_t(lambda) - alpha:

    Buffered OGD    (budget v = 0):  b_{t+1} = sup{lambda in [0, b_t] : g_t(lambda) <= 0}
    Buffered OGD-V  (budget v > 0):  b_{t+1} = sup{lambda in [0, D] :
                                             #{s <= t : g_s(lambda) > 0} <= v}

With an `OCEThreshold`, g_t is the OCE surrogate
s_t + phi(L_t(lambda) - s_t) - alpha at the current threshold s_t, and the
threshold is advanced after the decision update.
"""
import bisect

import numpy as np


class BufferedOGD:
    def __init__(self, D, alpha, eta, buffer, budget=0.0, lam_init=0.0, threshold=None,
                 bisection_iters=60):
        self.D = D
        self.alpha = alpha
        self.eta = eta
        self.buffer = buffer
        self.k = int(np.floor(budget))      # the boundary uses floor(v)
        self.threshold = threshold
        self.bisection_iters = bisection_iters
        self.b = float(D)
        self.a = max(0.0, self.b - buffer)
        if not 0.0 <= lam_init <= self.a:
            raise ValueError(f"lam_init={lam_init} must lie in [0, a_1] = [0, {self.a}]")
        self.lam = float(lam_init)
        self._crossings = []                 # sorted crossing points, Buffered OGD-V only

    def _gap(self, lam, safety_fn):
        r = safety_fn(lam)
        if self.threshold is None:
            return r - self.alpha
        s = self.threshold.s
        return s + float(self.threshold.phi(np.asarray(r - s, dtype=float))) - self.alpha

    def _crossing(self, safety_fn, hi):
        """sup{lambda in [0, hi] : g_t(lambda) <= 0}, by bisection."""
        lo = 0.0
        if self._gap(hi, safety_fn) <= 0:
            return hi
        if self._gap(lo, safety_fn) > 0:
            return lo
        for _ in range(self.bisection_iters):
            mid = 0.5 * (lo + hi)
            if self._gap(mid, safety_fn) <= 0:
                lo = mid
            else:
                hi = mid
        return lo

    def step(self, grad_ell, safety_fn):
        """One round: `grad_ell` is d ell_t(lambda_t) and `safety_fn` is the
        function lambda -> L_t(lambda). Returns lambda_{t+1}."""
        lam_t = self.lam
        if self.k == 0:
            self.b = self._crossing(safety_fn, self.b)
        else:
            # g_s(lambda) > 0 iff lambda exceeds round s's crossing point, so
            # b_{t+1} is the (k+1)-st smallest crossing point (or D).
            bisect.insort(self._crossings, self._crossing(safety_fn, self.D))
            self.b = (min(self.D, self._crossings[self.k]) if self.k < len(self._crossings)
                      else self.D)
        self.a = max(0.0, self.b - self.buffer)
        self.lam = float(np.clip(lam_t - self.eta * grad_ell, 0.0, self.a))
        if self.threshold is not None:
            r = safety_fn(lam_t)
            self.threshold.advance(r, self.threshold.dphi(float(r) - self.threshold.s))
        return self.lam
