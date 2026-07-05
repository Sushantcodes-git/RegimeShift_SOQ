import pandas as pd
import numpy as np


class Benchmark:

    def __init__(self, initial_capital=100000):

        self.initial_capital = initial_capital

    # -------------------------------------------------------
    # Equal Weight Portfolio
    # -------------------------------------------------------

    def equal_weight(self, prices):

        returns = prices[
            ["NIFTY", "GOLD", "BOND"]
        ].pct_change().dropna()

        weights = np.array([1/3, 1/3, 1/3])

        portfolio_returns = returns.dot(weights)

        value = self.initial_capital

        history = []

        for date, r in portfolio_returns.items():

            value *= (1 + r)

            history.append([date, value])

        df = pd.DataFrame(
            history,
            columns=["Date", "EqualWeight"]
        )

        df.set_index("Date", inplace=True)

        return df

    # -------------------------------------------------------
    # 60 / 40 Portfolio
    # -------------------------------------------------------

    def sixty_forty(self, prices):

        returns = prices[
            ["NIFTY", "GOLD", "BOND"]
        ].pct_change().dropna()

        # 60% Equity
        # 20% Gold
        # 20% Bond

        weights = np.array([0.60, 0.20, 0.20])

        portfolio_returns = returns.dot(weights)

        value = self.initial_capital

        history = []

        for date, r in portfolio_returns.items():

            value *= (1 + r)

            history.append([date, value])

        df = pd.DataFrame(
            history,
            columns=["Date", "SixtyForty"]
        )

        df.set_index("Date", inplace=True)

        return df