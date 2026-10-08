"""Score shell commands with an experiment's model: print P(AI) for each argument, or start a REPL if none are given."""

import argparse
import readline  # noqa: F401  (enables line editing and history for input())

import joblib
from sklearn.pipeline import Pipeline

from ai_detect.data import AI, EXPERIMENTS
from ai_detect.embed import _model, embed
from ai_detect.train import model_path


def score(clf: Pipeline, commands: list[str], progress: bool = True) -> None:
    probs = clf.predict_proba(embed(commands, progress))[:, list(clf.classes_).index(AI)]
    for command, p in zip(commands, probs, strict=True):
        print(f"P(AI)={p:.3f}  {command}")


def repl(clf: Pipeline) -> None:
    _model()  # load the weights up front so the first command is fast
    print("Enter a shell command per line; Ctrl-D to quit.")
    while True:
        try:
            command = input("> ").strip()
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print()
            continue
        if command:
            score(clf, [command], progress=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("commands", nargs="*")
    args = parser.parse_args()

    clf = joblib.load(model_path(args.experiment))
    if args.commands:
        score(clf, args.commands)
    else:
        repl(clf)


if __name__ == "__main__":
    main()
