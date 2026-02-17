import numpy as np
from scipy.stats import norm


def greeks_call(S0, K, T, r, sigma):
    d1 = (np.log(S0 / K) +
          (r + 0.5 * sigma**2) * T) / \
         (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
    vega = S0 * norm.pdf(d1) * np.sqrt(T)
    theta = (-S0 * norm.pdf(d1) * sigma /
             (2 * np.sqrt(T)) -
             r * K * np.exp(-r * T) * norm.cdf(d2))
    rho = K * T * np.exp(-r * T) * norm.cdf(d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho
    }
