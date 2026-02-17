import numpy as np
from models.black_scholes import BlackScholes


def implied_volatility(
    market_price,
    S0,
    K,
    T,
    r,
    initial_guess=0.2,
    tolerance=1e-6,
    max_iterations=100
):
    """
    Computes implied volatility using Newton-Raphson method.
    """

    sigma = initial_guess

    for _ in range(max_iterations):
        bs = BlackScholes(S0, K, T, r, sigma)
        price = bs.call_price()

        # Compute Vega (derivative wrt sigma)
        d1 = (np.log(S0 / K) +
              (r + 0.5 * sigma**2) * T) / \
             (sigma * np.sqrt(T))

        vega = S0 * np.sqrt(T) * \
               (1 / np.sqrt(2 * np.pi)) * \
               np.exp(-0.5 * d1**2)

        price_diff = price - market_price

        if abs(price_diff) < tolerance:
            return sigma

        sigma = sigma - price_diff / vega

    raise ValueError("Implied volatility did not converge")
