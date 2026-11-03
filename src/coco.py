"""COCO (Algorithm 1 of Sinha & Vaze, "Optimal Algorithms for Online Convex
Optimization with Adversarial Constraints", NeurIPS 2024), as run in the
fraud-detection experiment of that paper's accompanying code.

    Q_t      = Q_{t-1} + (L_t(x_t) - alpha)
    grad_t   = grad f_t(x_t) + rate * exp(rate * Q_t) * grad L_t(x_t)
    eta_t    = D / sqrt(2 (G0 + sum_{s<=t} ||grad_s||^2))
    x_{t+1}  = Proj_X(x_t - eta_t grad_t)

As in that code, the queue accumulates the signed violation and the losses
are not rescaled.
"""
import numpy as np


def project_ball(x, radius):
    """Euclidean projection onto {x : ||x|| <= radius}."""
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x)
    if norm <= radius or norm == 0.0:
        return x
    return x * (radius / norm)


class COCO:
    def __init__(self, alpha, rate, D, radius, x_init, grad_sq_init):
        self.alpha = alpha
        self.rate = float(rate)
        self.D = float(D)
        self.radius = radius
        self.x = project_ball(np.array(x_init, dtype=float).reshape(-1), radius)
        self.Q = 0.0
        self.grad_sum_sq = float(grad_sq_init)

    @property
    def lam(self):
        return self.x

    def step(self, grad_f, L_value, L_grad):
        self.Q = self.Q + (float(L_value) - self.alpha)
        grad = grad_f + self.rate * np.exp(self.rate * self.Q) * L_grad
        self.grad_sum_sq = self.grad_sum_sq + np.linalg.norm(grad) ** 2
        eta = self.D / np.sqrt(2.0 * self.grad_sum_sq)
        self.x = project_ball(self.x - eta * grad, self.radius)
        return self.x
