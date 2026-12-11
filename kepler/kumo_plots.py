"""Draws the confusion matrix and ROC curve for Kumo from kumo_test_predictions.csv.

Run on its own:  python kumo_plots.py
kumo_reference.py also calls save_charts() right after it saves the CSV.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def save_charts(y_true, prob, path="kumo_test_results.png"):
    pred = (prob >= 0.5).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, pred, display_labels=["False positive", "Planet"],
        cmap="Blues", colorbar=False, ax=ax[0])
    ax[0].set_title("Confusion matrix, test set (Kumo Tabular)")
    RocCurveDisplay.from_predictions(y_true, prob, name="Kumo Tabular", ax=ax[1])
    ax[1].plot([0, 1], [0, 1], "--", color="grey")
    ax[1].set_title("ROC curve, test set")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv("kumo_test_predictions.csv")
    save_charts(data["y_true"], data["probability"].to_numpy())
    print("saved kumo_test_results.png")
