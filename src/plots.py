import os
import matplotlib.pyplot as plt

# Create output directory
os.makedirs("results/figures", exist_ok=True)


def plot_prices(close_prices):
    """
    Plot normalized asset prices.
    """

    normalized = close_prices / close_prices.iloc[0] * 100

    plt.figure(figsize=(15, 6))

    for col in normalized.columns:
        plt.plot(
            normalized.index,
            normalized[col],
            linewidth=2,
            label=col
        )

    plt.title("Normalized Asset Performance (Base = 100)")
    plt.xlabel("Date")
    plt.ylabel("Normalized Price")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/figures/asset_performance.png", dpi=300)
    plt.close()

    print("✔ Asset Performance plot saved.")


def plot_regimes(close_prices, features):
    """
    Plot detected HMM regimes on the market index.
    """

    plt.figure(figsize=(16, 6))

    plt.plot(
        close_prices.loc[features.index].index,
        close_prices.loc[features.index]["MARKET"],
        color="black",
        linewidth=1.8,
        label="Market Index"
    )

    colors = {
        0: "green",
        1: "orange",
        2: "red"
    }

    for state, color in colors.items():

        mask = features["State"] == state

        plt.scatter(
            features.index[mask],
            close_prices.loc[features.index[mask], "MARKET"],
            color=color,
            s=10,
            label=f"State {state}"
        )

    plt.title("Hidden Market Regimes")
    plt.xlabel("Date")
    plt.ylabel("Market Index")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/figures/hidden_market_regimes.png", dpi=300)
    plt.close()

    print("✔ Hidden Market Regimes plot saved.")