"""Score shell commands: print P(AI) for each argument."""

import sys

import joblib

from ai_detect.data import AI
from ai_detect.embed import embed
from ai_detect.train import MODEL_PATH


def main() -> None:
    commands = sys.argv[1:]
    clf = joblib.load(MODEL_PATH)
    probs = clf.predict_proba(embed(commands))[:, list(clf.classes_).index(AI)]
    for command, p in zip(commands, probs, strict=True):
        print(f"P(AI)={p:.3f}  {command}")


if __name__ == "__main__":
    main()
