import pandas as pd

from src.hmm_model import HMMModel


class WalkForwardValidator:

    def __init__(self, train_years=5):

        self.train_years = train_years

    def run(self, features):

        predictions = []

        years = sorted(features.index.year.unique())

        # We need at least train_years before testing
        for i in range(self.train_years, len(years)):

            train_years = years[:i]
            test_year = years[i]

            train_data = features[
                features.index.year.isin(train_years)
            ].copy()

            test_data = features[
                features.index.year == test_year
            ].copy()

            # Don't use previous labels if they exist
            train_X = train_data.drop(
                columns=["State", "Regime"],
                errors="ignore"
            )

            test_X = test_data.drop(
                columns=["State", "Regime"],
                errors="ignore"
            )

            hmm = HMMModel()

            # Train scaler + HMM
            states_train, _ = hmm.fit(train_X)

            # Scale test data using TRAIN scaler
            X_test = hmm.scaler.transform(test_X)

            # Predict hidden states
            states_test = hmm.model.predict(X_test)

            test_data["State"] = states_test

            predictions.append(test_data)

            print(
                f"✓ Train: {train_years[0]}-{train_years[-1]} | Test: {test_year}"
            )

        return pd.concat(predictions)
    