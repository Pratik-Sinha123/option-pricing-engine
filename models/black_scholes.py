import numpy as np
from scipy.stats import norm


class BlackScholes:
    def __init__(self, S0, K, T, r, sigma):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def _d1_d2(self):
        d1 = (np.log(self.S0 / self.K) +
              (self.r + 0.5 * self.sigma**2) * self.T) / \
             (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        return d1, d2

    def call_price(self):
        d1, d2 = self._d1_d2()
        return self.S0 * norm.cdf(d1) - \
               self.K * np.exp(-self.r * self.T) * norm.cdf(d2)

    def put_price(self):
        d1, d2 = self._d1_d2()
        return self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) - \
               self.S0 * norm.cdf(-d1)
