import matplotlib.pyplot as plt
from src.config.paths import RESULTS_DIR
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    nb_points = [
        ("NB Count", 445051, 0.5064),
        ("NB Word", 445051, 0.5428),
        ("NB N-gram", 37050824, 0.5738),
        ("NB Char", 1720292, 0.5932),
    ]

    perceptron_points = [
        ("Perceptron Count", 445051, 0.6120),
        ("Perceptron Word", 445051, 0.5856),
        ("Perceptron N-gram", 37050824, 0.6686),
        ("Perceptron Char", 1720292, 0.6700),
    ]

    plt.figure(figsize=(10, 6))

    # Naive Bayes
    nb_x = [x for _, x, _ in nb_points]
    nb_y = [y for _, _, y in nb_points]
    plt.scatter(nb_x, nb_y, marker="o", s=70, label="Naive Bayes")

    # Perceptron
    perc_x = [x for _, x, _ in perceptron_points]
    perc_y = [y for _, _, y in perceptron_points]
    plt.scatter(perc_x, perc_y, marker="^", s=80, label="Perceptron")

    # Labels
    for label, x, y in nb_points + perceptron_points:
        plt.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(5, 5),
            ha="left",
            fontsize=9,
        )

    plt.xscale("log")
    plt.xlabel("Number of Features (log scale)")
    plt.ylabel("Accuracy")
    plt.title("Development Accuracy vs Number of Features")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = PLOTS_DIR / "accuracy_vs_features.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()