import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM


class HMMModel:

    def __init__(self, n_states=3):

        self.n_states = n_states

        self.scaler = StandardScaler()

        self.model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=1000,
            tol=1e-4,
            random_state=42
        )

    # ---------------------------------------------------
    # Train HMM
    # ---------------------------------------------------

    def fit(self, features):

        X = self.scaler.fit_transform(features)

        self.model.fit(X)

        states = self.model.predict(X)

        probabilities = self.model.predict_proba(X)

        log_likelihood = self.model.score(X)

        print("\nModel Log-Likelihood :", round(log_likelihood, 2))

        return states, probabilities

    # ---------------------------------------------------
    # Transition Matrix
    # ---------------------------------------------------

    def transition_matrix(self):

        matrix = pd.DataFrame(
            self.model.transmat_,
            columns=[f"To_{i}" for i in range(self.n_states)],
            index=[f"From_{i}" for i in range(self.n_states)]
        )

        return matrix

    # ---------------------------------------------------
    # State Statistics
    # ---------------------------------------------------

    def analyze_states(self, features):

        summary = features.groupby("State").agg(
            observations=("State", "count"),
            mean_return=("return", "mean"),
            volatility=("volatility_20", "mean"),
            drawdown=("drawdown", "mean"),
            mean_vix=("vix", "mean")
        )

        summary = summary.sort_values("mean_return")

        print("\n========== STATE SUMMARY ==========\n")

        print(summary)

        return summary

    # ---------------------------------------------------
    # Assign Human Labels
    # ---------------------------------------------------

    def label_states(self, summary):

        labels = {}

        crisis = summary["volatility"].idxmax()

        bull = summary["mean_return"].idxmax()

        remaining = list(summary.index)

        remaining.remove(crisis)

        if bull in remaining:
            remaining.remove(bull)

        bear = remaining[0]

        labels[bull] = "Bull"

        labels[bear] = "Bear"

        labels[crisis] = "Crisis"

        print("\n========== REGIME LABELS ==========")

        for k, v in labels.items():
            print(f"State {k}  -->  {v}")

        return labels