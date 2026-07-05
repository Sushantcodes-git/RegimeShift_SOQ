import pandas as pd
import numpy as np


class Backtester:

    def __init__(self,
                 initial_capital=100000,
                 transaction_cost=0.0005):

        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

    def run(self,
            prices,
            weights_df):

        # Daily returns of portfolio assets
        returns = prices[
            ["NIFTY", "GOLD", "BOND"]
        ].pct_change().dropna()

        common_dates = weights_df.index.intersection(
            returns.index
        )

        returns = returns.loc[common_dates]
        weights = weights_df.loc[common_dates]

        portfolio_value = self.initial_capital

        previous_weights = np.array([0.0, 0.0, 0.0])

        history = []

        for date in common_dates:

            current_weights = weights.loc[
                date,
                ["NIFTY", "GOLD", "BOND"]
            ].values.astype(float)

            asset_returns = returns.loc[
                date,
                ["NIFTY", "GOLD", "BOND"]
            ].values.astype(float)

            # Portfolio return
            daily_return = np.dot(
                current_weights,
                asset_returns
            )

            # Turnover
            turnover = np.sum(
                np.abs(
                    current_weights -
                    previous_weights
                )
            )

            cost = turnover * self.transaction_cost

            portfolio_value *= (
                1 + daily_return - cost
            )

            history.append([
                date,
                portfolio_value,
                daily_return,
                cost
            ])

            previous_weights = current_weights

        result = pd.DataFrame(
            history,
            columns=[
                "Date",
                "PortfolioValue",
                "DailyReturn",
                "TransactionCost"
            ]
        )

        result.set_index(
            "Date",
            inplace=True
        )

        return result