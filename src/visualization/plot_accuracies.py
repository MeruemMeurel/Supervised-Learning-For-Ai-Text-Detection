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

    accuracies = [
        0.5064,
        0.5428,
        0.5738,
        0.5932,
        0.6120,
        0.5856,
        0.6686,
        0.6700,
    ]

    plt.figure(figsize=(11, 6))
    bars = plt.bar(experiments, accuracies)

    plt.title("Accuracy on Subtask A (Monolingual) Development Set")
    plt.xlabel("Experiment")
    plt.ylabel("Accuracy")
    plt.ylim(0.45, 0.72)
    plt.xticks(rotation=20)

    for bar, value in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.005,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    output_path = PLOTS_DIR / "accuracy_barplot.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()