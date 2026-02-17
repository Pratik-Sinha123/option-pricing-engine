from models.black_scholes import BlackScholes
from models.binomial import BinomialOption
from models.monte_carlo import MonteCarloOption
from utils.implied_volatility import implied_volatility
from models.american_lsm import AmericanPutLSM
import numpy as np
import matplotlib.pyplot as plt


if __name__ == "__main__":

    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2

    # -----------------------------
    # Black-Scholes
    # -----------------------------
    bs = BlackScholes(S0, K, T, r, sigma)
    print("Black-Scholes Call:", bs.call_price())

    # -----------------------------
    # Binomial
    # -----------------------------
    binomial = BinomialOption(S0, K, T, r, sigma, steps=1000)
    print("Binomial Call:", binomial.price())

    # -----------------------------
    # Monte Carlo
    # -----------------------------
    mc = MonteCarloOption(S0, K, T, r, sigma)
    price, error = mc.price()
    print("Monte Carlo Call:", price)
    print("MC Std Error:", error)

    # -----------------------------
    # Implied Volatility
    # -----------------------------
    market_price = 10.45
    iv = implied_volatility(market_price, S0, K, T, r)
    print("Implied Volatility:", iv)

    # -----------------------------
    # Variance Reduction Tests
    # -----------------------------
    mc_standard = MonteCarloOption(
        S0, K, T, r, sigma, simulations=100000
    )
    price_std, err_std = mc_standard.price()
    print("Standard MC Price:", price_std)
    print("Standard MC Std Error:", err_std)

    mc_anti = MonteCarloOption(
        S0, K, T, r, sigma,
        simulations=100000,
        antithetic=True
    )
    price_anti, err_anti = mc_anti.price()
    print("Antithetic MC Price:", price_anti)
    print("Antithetic MC Std Error:", err_anti)

    price_cv, err_cv = mc_standard.price_control_variate()
    print("Control Variate MC Price:", price_cv)
    print("Control Variate Std Error:", err_cv)

    # -----------------------------
    # American LSM
    # -----------------------------
    lsm = AmericanPutLSM(
        S0=S0,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        simulations=100000,
        steps=75
    )

    american_price, boundary = lsm.price_and_boundary()
    print("American Put (LSM):", american_price)

    # -----------------------------
    # Plot Exercise Boundary
    # -----------------------------
    times = np.linspace(0, T, lsm.steps)

    plt.plot(times, boundary)
    plt.xlabel("Time")
    plt.ylabel("Exercise Boundary Stock Price")
    plt.title("Early Exercise Boundary (American Put)")
    plt.show()
