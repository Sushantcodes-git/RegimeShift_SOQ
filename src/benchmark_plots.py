import matplotlib.pyplot as plt


def plot_benchmark_comparison(
    strategy,
    equal_weight,
    sixty_forty
):

    plt.figure(figsize=(16,7))

    plt.plot(
        strategy.index,
        strategy["PortfolioValue"],
        linewidth=2,
        label="RegimeShift Strategy"
    )

    plt.plot(
        equal_weight.index,
        equal_weight["EqualWeight"],
        linewidth=2,
        label="Equal Weight"
    )

    plt.plot(
        sixty_forty.index,
        sixty_forty["SixtyForty"],
        linewidth=2,
        label="60/40 Portfolio"
    )

    plt.title("Strategy vs Benchmarks")

    plt.xlabel("Date")

    plt.ylabel("Portfolio Value")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "results/figures/benchmark_comparison.png",
        dpi=300
    )

    plt.close()

    print("✔ Benchmark comparison saved.")