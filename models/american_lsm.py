import numpy as np


class AmericanPutLSM:
    def __init__(self, S0, K, T, r, sigma,
                 simulations=100000,
                 steps=75):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.simulations = simulations
        self.steps = steps

    def price_and_boundary(self):

        dt = self.T / self.steps
        discount = np.exp(-self.r * dt)

        # -----------------------------
        # 1. Simulate GBM Paths
        # -----------------------------
        paths = np.zeros((self.simulations, self.steps + 1))
        paths[:, 0] = self.S0

        for t in range(1, self.steps + 1):
            Z = np.random.standard_normal(self.simulations)
            paths[:, t] = paths[:, t - 1] * np.exp(
                (self.r - 0.5 * self.sigma**2) * dt +
                self.sigma * np.sqrt(dt) * Z
            )

        # -----------------------------
        # 2. Initialize cashflows
        # -----------------------------
        cashflows = np.maximum(self.K - paths[:, -1], 0)

        exercise_boundary = np.full(self.steps, np.nan)

        # -----------------------------
        # 3. Backward induction (LSM)
        # -----------------------------
        for t in reversed(range(1, self.steps)):

            in_money = np.where(paths[:, t] < self.K)[0]
            if len(in_money) == 0:
                continue

            discounted_cf = cashflows[in_money] * discount
            X = paths[in_money, t]

            # Normalize stock price
            x = X / self.K

            # Laguerre basis (L0, L1, L2, L3)
            L0 = np.ones_like(x)
            L1 = 1 - x
            L2 = 1 - 2*x + 0.5*x**2
            L3 = 1 - 3*x + 1.5*x**2 - (1/6)*x**3

            A = np.vstack([L0, L1, L2, L3]).T

            beta = np.linalg.lstsq(A, discounted_cf, rcond=None)[0]
            continuation_value = A @ beta

            immediate_exercise = self.K - X
            exercise = immediate_exercise > continuation_value

            if np.any(exercise):
                exercise_boundary[t] = np.percentile(X[exercise], 90)

            # Update cashflows
            cashflows[in_money] = np.where(
                exercise,
                immediate_exercise,
                discounted_cf
            )

        # -----------------------------
        # 4. Final Price (NO extra discount)
        # -----------------------------
        price = np.mean(cashflows)

        return price, exercise_boundary
