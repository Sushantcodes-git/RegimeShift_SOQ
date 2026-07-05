import cvxpy as cp
import numpy as np
import pandas as pd


class PortfolioOptimizer:

    def __init__(self):

        self.target_weights = {
            "Bull": np.array([0.70, 0.15, 0.15]),
            "Bear": np.array([0.35, 0.35, 0.30]),
            "Crisis": np.array([0.10, 0.45, 0.45])
        }

        self.transaction_cost = 0.0005

    def optimize(self,
                 expected_returns,
                 covariance,
                 regime,
                 previous_weights=None):

        n_assets = len(expected_returns)

        w = cp.Variable(n_assets)

        target = self.target_weights[regime]

        if previous_weights is None:
            previous_weights = target

        risk = cp.quad_form(w, covariance)

        turnover = cp.norm1(w - previous_weights)

        objective = cp.Maximize(
            expected_returns @ w
            - 5 * risk
            - self.transaction_cost * turnover
            - 0.20 * cp.sum_squares(w - target)
        )

        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            w <= 1
        ]

        problem = cp.Problem(objective, constraints)

        problem.solve(solver=cp.SCS, verbose=False)

        if w.value is None:
            return previous_weights

        return np.array(w.value).flatten()