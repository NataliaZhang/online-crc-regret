"""Cost-only OGD: projected online gradient descent on the decision cost
ell_t alone, ignoring the safety loss, with the AdaGrad step size

    eta_t    = c D / sqrt(2 (g0 + sum_{s<=t} ||grad ell_s(x_s)||^2))
    x_{t+1}  = Proj_X(x_t - eta_t grad ell_t(x_t))

X = [0, 1] (D = 1) for a scalar decision, or the Euclidean ball of `radius`
for a vector decision; there D is a step-size constant (10 in fraud
detection, as for COCO and Anytime COCO), not the ball's diameter.
"""
import numpy as np

from .coco import project_ball


class CostOGD:
    def __init__(self, x_init, step_mult, D=1.0, radius=None, grad_sq_init=1e-3):
        self.c, self.D, self.radius = float(step_mult), float(D), radius
        self.grad_sum_sq = float(grad_sq_init)
        if radius is None:
            self.x = min(max(float(x_init), 0.0), 1.0)
        else:
            self.x = project_ball(x_init, radius)

    @property
    def lam(self):
        return self.x

    def step(self, grad_f, *safety_feedback):
        """One round on `grad_f` = grad ell_t(x_t); any safety feedback is ignored."""
        if self.radius is None:
            g = float(grad_f)
            self.grad_sum_sq += g * g
            eta = self.c * (self.D / np.sqrt(2.0 * self.grad_sum_sq))
            self.x = min(max(self.x - eta * g, 0.0), 1.0)
        else:
            self.grad_sum_sq += float(np.linalg.norm(grad_f)) ** 2
            eta = self.c * (self.D / np.sqrt(2.0 * self.grad_sum_sq))
            self.x = project_ball(self.x - eta * grad_f, self.radius)
