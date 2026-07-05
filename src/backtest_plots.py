import matplotlib.pyplot as plt


def plot_equity_curve(backtest):

    plt.figure(figsize=(14,6))

    plt.plot(
        backtest.index,
        backtest["PortfolioValue"],
        linewidth=2
    )

    plt.title("Portfolio Equity Curve")

    plt.xlabel("Date")

    plt.ylabel("Portfolio Value")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "results/figures/equity_curve.png",
        dpi=300
    )

    plt.close()

    print("✔ Equity Curve saved.")