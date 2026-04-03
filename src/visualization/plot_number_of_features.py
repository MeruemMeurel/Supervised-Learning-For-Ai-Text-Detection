import matplotlib.pyplot as plt
from src.config.paths import RESULTS_DIR
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    experiments = [
        "NB\nCount",
        "NB\nWord TF-IDF",
        "NB\nN-gram TF-IDF",
        "NB\nChar TF-IDF",
        "Perceptron\nCount",
        "Perceptron\nWord TF-IDF",
        "Perceptron\nN-gram TF-IDF",
        "Perceptron\nChar TF-IDF",
    ]

    num_features = [
        445051,
        445051,
        37050824,
        1720292,
        445051,
        445051,
        37050824,
        1720292,
    ]

    plt.figure(figsize=(11, 6))
    bars = plt.bar(experiments, num_features)

    plt.title("Number of Features by Experiment")
    plt.xlabel("Experiment")
    plt.ylabel("Number of Features (log scale)")
    plt.yscale("log")
    plt.xticks(rotation=20)

    for bar, value in zip(bars, num_features):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.05,
            f"{value:,}".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    output_path = PLOTS_DIR / "num_features_barplot.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()