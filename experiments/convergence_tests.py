import numpy as np
import matplotlib.pyplot as plt
from models.binomial import BinomialOption
from models.black_scholes import BlackScholes


def convergence_test():
    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
    bs_price = BlackScholes(S0, K, T, r, sigma).call_price()

    steps_list = range(5, 200, 5)
    errors = []

    for steps in steps_list:
        price = BinomialOption(
            S0, K, T, r, sigma, steps
        ).price()
        errors.append(abs(price - bs_price))

    plt.plot(steps_list, errors)
    plt.title("Binomial Convergence")
    plt.xlabel("Steps")
    plt.ylabel("Absolute Error")
    plt.show()
