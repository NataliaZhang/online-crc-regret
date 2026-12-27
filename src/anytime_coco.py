"""Anytime COCO (Algorithm 2 of Sarkar & Sinha, "Optimal Anytime Algorithms
for Online Convex Optimization with Adversarial Constraints"), its tightened
version, and its OCE version.

One round, with beta = 1 / (2 G D), Lambda_t the rate sequence below and
g_t = L_t - alpha (+ gamma for the tightened version):

    gtilde_t = beta * max(0, g_t(x_t))
    Q(t)     = (Lambda_{t-1} / Lambda_t) Q(t-1) + gtilde_t
    grad_t   = beta * grad f_t(x_t) + Lambda_t exp(Lambda_t Q(t)) * grad gtilde_t(x_t)
    eta_t    = sqrt(2) D / (2 sqrt(G0 + sum_{s<=t} ||grad_s||^2))
    x_{t+1}  = Proj_X(x_t - eta_t grad_t)

Lambda_t is the rate sequence mu_t of Algorithm 1 in the paper. The queue is
carried as z_t = Lambda_t Q(t), which satisfies
z_t = z_{t-1} + Lambda_t gtilde_t. `rate_scale` multiplies Lambda_t
(1 is the paper's sequence) and `grad_sq_init` is the initial value G0 of
the AdaGrad accumulator (0 in the paper).
"""
import numpy as np

#: Cap on the exponent z_t, a guard against overflow only.
MAX_EXPONENT = 100.0


def rate(t, scale=1.0):
    """Lambda_t = scale / (4 sqrt(t) sqrt(log t + 1) (log(log t + 1) + 1))."""
    t = np.asarray(t, dtype=float)
    log_t = np.log(t)
    return scale / (4.0 * np.sqrt(t) * np.sqrt(log_t + 1.0) * (np.log(log_t + 1.0) + 1.0))


class AnytimeCOCO:
    """`project` is the Euclidean projection onto the decision set X; `D` is
    the normalization constant of Algorithm 1 (the diameter of X in the
    scalar experiments, a fixed 10 in fraud detection, where X is a ball of
    radius 100); `G` bounds the gradients of both f_t and g_t. `gamma > 0`
    gives Tightened Anytime COCO, which runs the same update on g_t + gamma."""

    def __init__(self, alpha, G, D, project, x_init, rate_scale=1.0, grad_sq_init=0.0,
                 gamma=0.0):
        self.alpha = alpha
        self.D = float(D)
        self.beta = 1.0 / (2.0 * float(G) * self.D)
        self.project = project
        self.rate_scale = float(rate_scale)
        self.gamma = float(gamma)
        x = np.array(x_init, dtype=float).reshape(-1)
        self.x = project(x)
        self.z = 0.0
        self.grad_sum_sq = float(grad_sq_init)
        self.eta = 0.0
        self.t = 1
        self.n_exponent_clips = 0

    @property
    def lam(self):
        return self.x

    def step(self, grad_f, L_value, L_grad):
        """One round: `grad_f` = grad f_t(x_t), `L_value` = L_t(x_t) and
        `L_grad` = grad L_t(x_t)."""
        grad_f = np.asarray(grad_f, dtype=float).reshape(-1)
        L_grad = np.asarray(L_grad, dtype=float).reshape(-1)
        g = float(L_value) - self.alpha
        g = g + self.gamma
        Lambda_t = float(rate(self.t, self.rate_scale))

        g_pos = max(0.0, g)
        g_pos_grad = L_grad if g > 0.0 else np.zeros_like(grad_f)
        self.z = self.z + Lambda_t * (self.beta * g_pos)
        if self.z > MAX_EXPONENT:
            self.z = MAX_EXPONENT
            self.n_exponent_clips += 1

        grad = self.beta * (grad_f + Lambda_t * np.exp(self.z) * g_pos_grad)
        self.grad_sum_sq = self.grad_sum_sq + float(np.linalg.norm(grad)) ** 2
        self.eta = (0.0 if self.grad_sum_sq <= 0.0
                    else np.sqrt(2.0) * self.D / (2.0 * np.sqrt(self.grad_sum_sq)))
        self.x = self.project(self.x - self.eta * grad)
        self.t += 1
        return self.x


class OCEAnytimeCOCO:
    """Anytime COCO on the OCE surrogate g_t^phi(lambda) = s_t + phi(L_t(lambda)
    - s_t) - alpha, with the threshold s_t learned by `threshold` (an
    `OCEThreshold`). The constants are G = max(G_ell, G_phi G_L) and D."""

    def __init__(self, alpha, threshold, G_ell, G_L, D, project, x_init, rate_scale=1.0,
                 grad_sq_init=0.0):
        self.alpha = alpha
        self.threshold = threshold
        G = max(float(G_ell), float(threshold.G_phi * G_L))
        self._alg = AnytimeCOCO(alpha, G, D, project, x_init, rate_scale=rate_scale,
                                grad_sq_init=grad_sq_init)

    @property
    def lam(self):
        return self._alg.x

    @property
    def n_exponent_clips(self):
        return self._alg.n_exponent_clips

    def step(self, grad_f, L_value, L_grad):
        th = self.threshold
        r = float(L_value)
        s_t = float(th.s)
        u = r - s_t
        g_phi = s_t + float(th.phi(np.asarray(u, dtype=float))) - self.alpha
        dphi_val = float(th.dphi(u))
        # The base algorithm subtracts alpha from the value it is given.
        self._alg.step(grad_f, g_phi + self.alpha, dphi_val * np.asarray(L_grad, dtype=float))
        th.advance(r, dphi_val)
        return self._alg.x
