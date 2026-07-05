import pandas as pd
import numpy as np


class FeatureEngineer:

    def __init__(self, close_prices):

        self.close = close_prices.copy()

    def create_features(self):

        features = pd.DataFrame(index=self.close.index)

        market = self.close["MARKET"]

        # -----------------------------
        # Log Returns
        # -----------------------------

        features["return"] = np.log(
            market / market.shift(1)
        )

        # -----------------------------
        # Momentum
        # -----------------------------

        features["momentum_5"] = np.log(
            market / market.shift(5)
        )

        features["momentum_20"] = np.log(
            market / market.shift(20)
        )

        # -----------------------------
        # Rolling Volatility
        # -----------------------------

        features["volatility_20"] = (
            features["return"]
            .rolling(20)
            .std()
        )

        # -----------------------------
        # Moving Average Ratio
        # -----------------------------

        ma50 = market.rolling(50).mean()

        features["ma_ratio"] = (
            market / ma50
        )

        # -----------------------------
        # Drawdown
        # -----------------------------

        rolling_max = market.cummax()

        features["drawdown"] = (
            market - rolling_max
        ) / rolling_max

        # -----------------------------
        # VIX Returns
        # -----------------------------

        features["vix"] = np.log(
            self.close["VIX"] /
            self.close["VIX"].shift(1)
        )

        features.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        features.dropna(inplace=True)

        return features