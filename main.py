import os
import pandas as pd
import sys
from src.data_loader import DataLoader, extract_close_prices
from src.feature_engineering import FeatureEngineer
from src.hmm_model import HMMModel
from src.walk_forward import WalkForwardValidator
from src.optimizer import PortfolioOptimizer
from src.backtester import Backtester
from src.benchmark import Benchmark
from src.benchmark_plots import plot_benchmark_comparison
from src.metrics import PerformanceMetrics

from src.plots import (
    plot_prices,
    plot_regimes
)

from src.backtest_plots import (
    plot_equity_curve
)


def main():

    print("=" * 60)
    print("        RegimeShift - Summer of Quant 2026")
    print("=" * 60)

    # ==========================================================
    # Create Required Directories
    # ==========================================================

    folders = [
        "data",
        "data/raw",
        "data/processed",
        "results",
        "results/figures",
        "results/reports"
    ]

    for folder in folders:

        os.makedirs(folder, exist_ok=True)

    # ==========================================================
    # STEP 1 : Download Data
    # ==========================================================

    loader = DataLoader()

    if len(sys.argv) > 1:

        raw_data = loader.load_csv(sys.argv[1])

    else:

        raw_data = loader.download_data()

    # ==========================================================
    # STEP 2 : Extract Close Prices
    # ==========================================================

    print("\n[2] Extracting Close Prices...")

    close_prices = extract_close_prices(raw_data)

    print("\nDownloaded Assets")

    print(close_prices.columns)

    print(close_prices.head())

    close_prices.to_csv(
        "data/processed/close_prices.csv"
    )

    # ==========================================================
    # STEP 3 : Daily Returns
    # ==========================================================

    print("\n[3] Calculating Daily Returns...")

    daily_returns = close_prices.pct_change().dropna()

    daily_returns.to_csv(
        "data/processed/daily_returns.csv"
    )

    # ==========================================================
    # STEP 4 : Plot Prices
    # ==========================================================

    print("\n[4] Plotting Asset Performance...")

    plot_prices(close_prices)

    # ==========================================================
    # STEP 5 : Feature Engineering
    # ==========================================================

    print("\n[5] Creating Features...")

    engineer = FeatureEngineer(close_prices)

    features = engineer.create_features()

    print("\nFeature Shape :", features.shape)

    print("\nFeature Columns")

    print(features.columns)

    print("\nFirst Five Rows")

    print(features.head())

    print("\nMaximum Feature Values")

    print(features.max())

    print("\nMinimum Feature Values")

    print(features.min())

    features.to_csv(
        "data/processed/features.csv"
    )
        # ==========================================================
    # STEP 6 : Hidden Markov Model
    # ==========================================================

    print("\n[6] Training Hidden Markov Model...")

    hmm = HMMModel()

    states, probabilities = hmm.fit(features)

    features["State"] = states

    # Analyze Hidden States
    summary = hmm.analyze_states(features)

    # Assign Bull / Bear / Crisis Labels
    labels = hmm.label_states(summary)

    features["Regime"] = features["State"].map(labels)

    print("\nDetected States")

    print(features["State"].value_counts())

    print("\nTransition Matrix")

    print(hmm.transition_matrix())

    # Save Outputs
    features.to_csv(
        "data/processed/features_with_states.csv",
        index=True
    )

    summary.to_csv(
        "results/reports/state_summary.csv"
    )

    # ==========================================================
    # STEP 7 : Plot Hidden Market Regimes
    # ==========================================================

    print("\n[7] Plotting Hidden Market Regimes...")

    plot_regimes(
        close_prices,
        features
    )

    # ==========================================================
    # STEP 8 : Walk-Forward Validation
    # ==========================================================

    print("\n[8] Running Walk-Forward Validation...")

    validator = WalkForwardValidator(
        train_years=5
    )

    wf_results = validator.run(features)

    # ----------------------------------------------------------
    # Convert State -> Regime
    # ----------------------------------------------------------

    if "Regime" not in wf_results.columns:

        wf_results["Regime"] = (
            wf_results["State"]
            .map(labels)
        )

    wf_results.to_csv(
        "data/processed/walk_forward_states.csv"
    )

    print("\nWalk-Forward Results")

    print(wf_results.head())

    print("\nShape :", wf_results.shape)

    print("\nRegime Distribution")

    print(
        wf_results["Regime"]
        .value_counts()
    )
        # ==========================================================
    # STEP 9 : Portfolio Optimization
    # ==========================================================

    print("\n[9] Optimizing Portfolio...")

    asset_returns = close_prices[
        ["NIFTY", "GOLD", "BOND"]
    ].pct_change().dropna()

    optimizer = PortfolioOptimizer()

    weights_history = []

    previous_weights = None

    for date in wf_results.index:

        if date not in asset_returns.index:
            continue

        end_loc = asset_returns.index.get_loc(date)

        # Need at least 60 trading days
        if end_loc < 60:
            continue

        window = asset_returns.iloc[end_loc-60:end_loc]

        expected_returns = window.mean().values

        covariance = window.cov().values

        regime = wf_results.loc[date, "Regime"]

        try:

            weights = optimizer.optimize(
                expected_returns,
                covariance,
                regime,
                previous_weights
            )

            previous_weights = weights

            weights_history.append([
                date,
                regime,
                weights[0],
                weights[1],
                weights[2]
            ])

        except Exception as e:

            print(f"Optimization failed on {date}: {e}")

            continue

    # ==========================================================
    # Save Portfolio Weights
    # ==========================================================

    weights_df = pd.DataFrame(
        weights_history,
        columns=[
            "Date",
            "Regime",
            "NIFTY",
            "GOLD",
            "BOND"
        ]
    )

    if weights_df.empty:

        print("\n❌ No portfolio weights generated.")
        return

    weights_df.set_index("Date", inplace=True)

    weights_df.to_csv(
        "results/reports/portfolio_weights.csv"
    )

    print(f"\nGenerated {len(weights_df)} portfolio allocations.")

    print("\nPortfolio Weights (First 5 Rows)\n")

    print(weights_df.head())

    print("\nAverage Allocation by Regime\n")

    print(
        weights_df.groupby("Regime")[
            ["NIFTY", "GOLD", "BOND"]
        ].mean()
    )
        # ==========================================================
    # STEP 10 : Backtesting
    # ==========================================================

    print("\n[10] Running Backtest...")

    backtester = Backtester(
        initial_capital=100000,
        transaction_cost=0.0005
    )

    backtest = backtester.run(
        close_prices,
        weights_df
    )

    backtest.to_csv(
        "results/reports/backtest_results.csv"
    )

    print("\nBacktest Results\n")

    print(backtest.head())

    print("\nFinal Portfolio Value")

    print(
        f"₹ {backtest['PortfolioValue'].iloc[-1]:,.2f}"
    )

    plot_equity_curve(backtest)
    # ==========================================================
# STEP 11 : Benchmark Comparison
# ==========================================================

    print("\n[11] Running Benchmark Comparison...")

    benchmark = Benchmark(
        initial_capital=100000
    )

    equal_weight = benchmark.equal_weight(
    close_prices
    )

    sixty_forty = benchmark.sixty_forty(
        close_prices
    )

    equal_weight.to_csv(
    "results/reports/equal_weight.csv"
    )

    sixty_forty.to_csv(
        "results/reports/sixty_forty.csv"
    )

    print("\nFinal Portfolio Values\n")

    print(
        "Regime Strategy :",
        round(
            backtest["PortfolioValue"].iloc[-1],
            2
            )
        )

    print(
        "Equal Weight   :",
        round(
            equal_weight["EqualWeight"].iloc[-1],
            2
        )
    )

    print(
        "60/40 Portfolio:",
        round(
            sixty_forty["SixtyForty"].iloc[-1],
            2
        )
    )

    plot_benchmark_comparison(
        backtest,
        equal_weight,
        sixty_forty
        )
        # ==========================================================
    # STEP 12 : Performance Metrics
    # ==========================================================

    print("\n[12] Calculating Performance Metrics...")

    metrics = PerformanceMetrics()

    regime_metrics = metrics.summary(
        backtest["PortfolioValue"]
    )

    equal_metrics = metrics.summary(
        equal_weight["EqualWeight"]
    )

    sixty_metrics = metrics.summary(
        sixty_forty["SixtyForty"]
    )

    performance = pd.DataFrame({
        "Regime Strategy": regime_metrics,
        "Equal Weight": equal_metrics,
        "60/40 Portfolio": sixty_metrics
    })

    performance.to_csv(
        "results/reports/performance_metrics.csv"
    )

    print("\nPerformance Metrics\n")

    print(performance.round(4))


    # ==========================================================
    # FINAL SUMMARY
    # ==========================================================

    print("\n" + "=" * 60)
    print("RegimeShift Pipeline Completed")
    print("=" * 60)

    print("\nGenerated Files")

    files = [
        "close_prices.csv",
        "daily_returns.csv",
        "features.csv",
        "features_with_states.csv",
        "walk_forward_states.csv",
        "portfolio_weights.csv",
        "backtest_results.csv",
        "state_summary.csv",
        "asset_performance.png",
        "hidden_market_regimes.png",
        "equity_curve.png"
    ]

    for file in files:
        print(f"✓ {file}")

    print("\nCompleted Phases")

    phases = [
        "Phase 1 : Data Collection",
        "Phase 2 : Feature Engineering",
        "Phase 3 : Hidden Markov Model",
        "Phase 4 : Walk-Forward Validation",
        "Phase 5 : Portfolio Optimization",
        "Phase 6 : Backtesting"
    ]

    for phase in phases:
        print(f"✓ {phase}")

    print("\nRemaining Work")

    print("→ Phase 7 : Benchmark Comparison")
    print("→ Phase 8 : Performance Metrics")
    print("→ Phase 9 : README & Report")


if __name__ == "__main__":
    main()