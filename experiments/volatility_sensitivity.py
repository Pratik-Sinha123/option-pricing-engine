import numpy as np
import matplotlib.pyplot as plt
from models.black_scholes import BlackScholes


def volatility_study():
    S0, K, T, r = 100, 100, 1, 0.05
    sigmas = np.linspace(0.05, 0.5, 50)
    prices = []

    for sigma in sigmas:
        price = BlackScholes(
            S0, K, T, r, sigma
        ).call_price()
        prices.append(price)

    plt.plot(sigmas, prices)
    plt.title("Option Price vs Volatility")
    plt.xlabel("Volatility")
    plt.ylabel("Call Price")
    plt.show()
