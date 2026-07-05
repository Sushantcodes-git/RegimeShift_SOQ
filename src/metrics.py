import numpy as np
import pandas as pd


class PerformanceMetrics:

    def __init__(self, risk_free_rate=0.06):

        self.rf = risk_free_rate

    # -------------------------------------------------------

    def CAGR(self, equity):

        years = len(equity) / 252

        return (
            equity.iloc[-1] / equity.iloc[0]
        ) ** (1 / years) - 1

    # -------------------------------------------------------

    def annual_return(self, returns):

        return returns.mean() * 252

    # -------------------------------------------------------

    def annual_volatility(self, returns):

        return returns.std() * np.sqrt(252)

    # -------------------------------------------------------

    def sharpe_ratio(self, returns):

        ann_return = self.annual_return(returns)

        ann_vol = self.annual_volatility(returns)

        return (ann_return - self.rf) / ann_vol

    # -------------------------------------------------------

    def sortino_ratio(self, returns):

        downside = returns.copy()

        downside[downside > 0] = 0

        downside_std = downside.std() * np.sqrt(252)

        ann_return = self.annual_return(returns)

        return (ann_return - self.rf) / downside_std

    # -------------------------------------------------------

    def max_drawdown(self, equity):

        running_max = equity.cummax()

        drawdown = (equity - running_max) / running_max

        return drawdown.min()

    # -------------------------------------------------------

    def calmar_ratio(self, equity):

        cagr = self.CAGR(equity)

        mdd = abs(self.max_drawdown(equity))

        return cagr / mdd

    # -------------------------------------------------------

    def win_rate(self, returns):

        return (returns > 0).mean()

    # -------------------------------------------------------

    def summary(self, equity):

        returns = equity.pct_change().dropna()

        metrics = {

            "CAGR": self.CAGR(equity),

            "Annual Return": self.annual_return(returns),

            "Annual Volatility": self.annual_volatility(returns),

            "Sharpe Ratio": self.sharpe_ratio(returns),

            "Sortino Ratio": self.sortino_ratio(returns),

            "Max Drawdown": self.max_drawdown(equity),

            "Calmar Ratio": self.calmar_ratio(equity),

            "Win Rate": self.win_rate(returns)

        }

        return pd.Series(metrics)