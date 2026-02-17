import numpy as np


class BarrierOptionMC:
    def __init__(self, S0, K, T, r, sigma,
                 barrier,
                 simulations=10000,
                 steps=100,
                 option_type="call",
                 barrier_type="up-and-out"):

        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.barrier = barrier
        self.simulations = simulations
        self.steps = steps
        self.option_type = option_type
        self.barrier_type = barrier_type

    def price(self):
        dt = self.T / self.steps
        paths = np.zeros((self.simulations, self.steps))
        paths[:, 0] = self.S0

        for t in range(1, self.steps):
            Z = np.random.standard_normal(self.simulations)
            paths[:, t] = paths[:, t - 1] * np.exp(
                (self.r - 0.5 * self.sigma**2) * dt +
                self.sigma * np.sqrt(dt) * Z
            )

        if "up-and-out" in self.barrier_type:
            knocked = np.any(paths >= self.barrier, axis=1)
        else:
            knocked = np.any(paths <= self.barrier, axis=1)

        ST = paths[:, -1]

        if self.option_type == "call":
            payoff = np.maximum(ST - self.K, 0)
        else:
            payoff = np.maximum(self.K - ST, 0)

        payoff[knocked] = 0

        return np.exp(-self.r * self.T) * np.mean(payoff)
