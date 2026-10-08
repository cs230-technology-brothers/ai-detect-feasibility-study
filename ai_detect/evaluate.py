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

from ai_detect.data import AI, EXPERIMENTS, HUMAN, load_prepared
from ai_detect.embed import embed
from ai_detect.train import model_path

REPORT_DIR = Path("reports")
LABELS = [HUMAN, AI]
NAMES = ["human", "AI"]


def write_tsv(path: Path, rows: list[tuple[int, int, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["y", "y_hat", "command"])
        writer.writerows((NAMES[LABELS.index(y)], NAMES[LABELS.index(p)], x) for y, p, x in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--no-show", action="store_true", help="save plots without opening a window")
    args = parser.parse_args()

    x_test, y_test = load_prepared(args.experiment, "test")
    clf = joblib.load(model_path(args.experiment))
    roc_path = REPORT_DIR / f"roc_{args.experiment}.png"
    cm_path = REPORT_DIR / f"confusion_matrix_{args.experiment}.png"
    misclassified_path = REPORT_DIR / f"misclassified_{args.experiment}.tsv"
    all_path = REPORT_DIR / f"all_{args.experiment}.tsv"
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
    roc.figure_.savefig(roc_path, dpi=150, bbox_inches="tight")

    cmd = ConfusionMatrixDisplay(cm, display_labels=NAMES)
    cmd.plot(cmap="Blues", values_format="d")
    cmd.ax_.set_title("Confusion matrix (test set)")
    cmd.figure_.savefig(cm_path, dpi=150, bbox_inches="tight")
    classified = [(y, p, x) for x, y, p in zip(x_test, y_test, pred, strict=True)]
    misclassified = [(y, p, x) for y, p, x in classified if y != p]
    write_tsv(misclassified_path, misclassified)
    write_tsv(all_path, classified)

    print(f"\nSaved {roc_path} and {cm_path}")
    print(f"Saved {len(misclassified)} misclassified commands to {misclassified_path}")
    print(f"Saved all {len(classified)} classified commands to {all_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
