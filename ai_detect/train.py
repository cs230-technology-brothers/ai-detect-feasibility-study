"""Train a linear classifier on command embeddings."""

import argparse
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ai_detect.data import EXPERIMENTS, SEED, load_prepared
from ai_detect.embed import embed


def model_path(experiment: str) -> Path:
    return Path(f"models/clf_{experiment}.joblib")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    args = parser.parse_args()

    x_train, y_train = load_prepared(args.experiment, "train")
    features = embed(x_train)
    clf: Pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=10, cv=5, class_weight="balanced", max_iter=5000, random_state=SEED),
    )
    clf.fit(features, y_train)
    print(f"Trained on {len(y_train)} examples, chosen C={clf[-1].C_[0]:.4g}")
    path = model_path(args.experiment)
    path.parent.mkdir(exist_ok=True)
    joblib.dump(clf, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
