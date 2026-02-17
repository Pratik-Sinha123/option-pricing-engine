import numpy as np


class MonteCarloOption:
    def __init__(self, S0, K, T, r, sigma,
                 simulations=100000,
                 option_type="call",
                 antithetic=False):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.simulations = simulations
        self.option_type = option_type
        self.antithetic = antithetic

    def price(self):

        if self.antithetic:
            half_sim = self.simulations // 2
            Z = np.random.standard_normal(half_sim)
            Z = np.concatenate([Z, -Z])
        else:
            Z = np.random.standard_normal(self.simulations)

        ST = self.S0 * np.exp(
            (self.r - 0.5 * self.sigma**2) * self.T +
            self.sigma * np.sqrt(self.T) * Z
        )

        if self.option_type == "call":
            payoff = np.maximum(ST - self.K, 0)
        else:
            payoff = np.maximum(self.K - ST, 0)

        discounted = np.exp(-self.r * self.T) * payoff

        price = np.mean(discounted)
        std_error = np.std(discounted) / np.sqrt(len(discounted))

        return price, std_error
    def price_control_variate(self):
        Z = np.random.standard_normal(self.simulations)

        ST = self.S0 * np.exp(
            (self.r - 0.5 * self.sigma**2) * self.T +
            self.sigma * np.sqrt(self.T) * Z
        )

        # Monte Carlo payoff
        if self.option_type == "call":
            payoff = np.maximum(ST - self.K, 0)
        else:
            payoff = np.maximum(self.K - ST, 0)

        discounted_payoff = np.exp(-self.r * self.T) * payoff

        # Control variate: underlying stock
        discounted_ST = np.exp(-self.r * self.T) * ST

        # True expected discounted stock price
        expected_ST = self.S0

        cov = np.cov(discounted_payoff, discounted_ST)[0, 1]
        var_control = np.var(discounted_ST)

        beta = cov / var_control

        adjusted = discounted_payoff - beta * (discounted_ST - expected_ST)

        price = np.mean(adjusted)
        std_error = np.std(adjusted) / np.sqrt(self.simulations)

        return price, std_error
