"""Train a linear classifier on command embeddings."""

from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ai_detect.data import SEED, split
from ai_detect.embed import embed

MODEL_PATH = Path("models/clf.joblib")


def main() -> None:
    x_train, _, y_train, _ = split()
    features = embed(x_train)
    clf: Pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=10, cv=5, class_weight="balanced", max_iter=5000, random_state=SEED),
    )
    clf.fit(features, y_train)
    print(f"Trained on {len(y_train)} examples, chosen C={clf[-1].C_[0]:.4g}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
