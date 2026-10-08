"""Score shell commands with an experiment's model: print P(AI) for each argument."""

import argparse

import joblib

from ai_detect.data import AI, EXPERIMENTS
from ai_detect.embed import embed
from ai_detect.train import model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("commands", nargs="+")
    args = parser.parse_args()

    commands = args.commands
    clf = joblib.load(model_path(args.experiment))
    probs = clf.predict_proba(embed(commands))[:, list(clf.classes_).index(AI)]
    for command, p in zip(commands, probs, strict=True):
        print(f"P(AI)={p:.3f}  {command}")


if __name__ == "__main__":
    main()
