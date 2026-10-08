"""Evaluate the trained classifier on the held-out test set."""

import argparse
import csv
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from ai_detect.data import AI, HUMAN, split
from ai_detect.embed import embed
from ai_detect.train import MODEL_PATH

REPORT_DIR = Path("reports")
LABELS = [HUMAN, AI]
NAMES = ["human", "AI"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="save plots without opening a window")
    args = parser.parse_args()

    _, x_test, _, y_test = split()
    clf = joblib.load(MODEL_PATH)
    features = embed(x_test)
    pred = clf.predict(features)
    score = clf.predict_proba(features)[:, list(clf.classes_).index(AI)]

    print(f"Test set: {len(y_test)} examples")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}\n")
    print(classification_report(y_test, pred, labels=LABELS, target_names=NAMES, digits=4))
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(f"{'':>8}{'human':>8}{'AI':>8}")
    for name, row in zip(NAMES, cm, strict=True):
        print(f"{name:>8}{row[0]:>8}{row[1]:>8}")

    REPORT_DIR.mkdir(exist_ok=True)
    roc = RocCurveDisplay.from_predictions(y_test, score, pos_label=AI, name="Qwen3-Embedding + LogReg")
    roc.ax_.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    roc.ax_.set_title("ROC curve: AI vs. human shell commands")
    roc.figure_.savefig(REPORT_DIR / "roc.png", dpi=150, bbox_inches="tight")

    cmd = ConfusionMatrixDisplay(cm, display_labels=NAMES)
    cmd.plot(cmap="Blues", values_format="d")
    cmd.ax_.set_title("Confusion matrix (test set)")
    cmd.figure_.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    misclassified = [(y, p, x) for x, y, p in zip(x_test, y_test, pred, strict=True) if y != p]
    with (REPORT_DIR / "misclassified.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["expected", "actual", "command"])
        writer.writerows((NAMES[LABELS.index(y)], NAMES[LABELS.index(p)], x) for y, p, x in misclassified)

    print(f"\nSaved {REPORT_DIR}/roc.png and {REPORT_DIR}/confusion_matrix.png")
    print(f"Saved {len(misclassified)} misclassified commands to {REPORT_DIR}/misclassified.tsv")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
