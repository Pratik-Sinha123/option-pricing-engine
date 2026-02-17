import numpy as np


class BinomialOption:
    def __init__(self, S0, K, T, r, sigma, steps, option_type="call"):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.steps = steps
        self.option_type = option_type

    def price(self):
        dt = self.T / self.steps
        u = np.exp(self.sigma * np.sqrt(dt))
        d = 1 / u
        p = (np.exp(self.r * dt) - d) / (u - d)

        # Terminal stock prices
        ST = np.array([
            self.S0 * (u**j) * (d**(self.steps - j))
            for j in range(self.steps + 1)
        ])

        # Payoff at maturity
        if self.option_type == "call":
            option_values = np.maximum(ST - self.K, 0)
        else:
            option_values = np.maximum(self.K - ST, 0)

        # Backward induction
        for i in range(self.steps - 1, -1, -1):
            option_values = np.exp(-self.r * dt) * (
                p * option_values[1:] +
                (1 - p) * option_values[:-1]
            )

        return option_values[0]
