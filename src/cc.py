"""CC, the conformal controller of Lekeufack et al. (Conformal Decision
Theory): lambda_{t+1} = lambda_t + eta (alpha - L_t(lambda_t)), unprojected.
It does not use the decision loss."""


class CC:
    def __init__(self, alpha, eta, lam_init):
        self.alpha = alpha
        self.eta = eta
        self.lam = float(lam_init)

    def step(self, loss):
        self.lam = self.lam + self.eta * (self.alpha - loss)
        return self.lam
