"""Load, deduplicate and split the AI vs. human shell-command dataset for each experiment."""

import argparse
import csv
from pathlib import Path

from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
PREPARED_DIR = Path("prepared")
AI_FILES = ["haiku_1644.cm"]
HUMAN_FILES = ["zsh_history_chesed.cm", "zsh_history_ice-cracker.cm"]
AI, HUMAN = 1, 0
LABEL_NAMES = {AI: "ai", HUMAN: "human"}
TEST_SIZE = 0.2
SEED = 42
EXPERIMENTS = ["exp1", "exp2"]

Split = tuple[list[str], list[str], list[int], list[int]]


def _read_lines(files: list[str]) -> list[str]:
    lines = []
    for name in files:
        text = (DATA_DIR / name).read_text(encoding="utf-8", errors="replace")
        lines.extend(line.strip() for line in text.splitlines())
    return [line for line in lines if line]


def _dedup(lines: list[str]) -> list[str]:
    return list(dict.fromkeys(lines))


def load_exp1(verbose: bool = False) -> tuple[list[str], list[int]]:
    """Return (texts, labels) with duplicates and cross-class collisions removed."""
    ai_raw, human_raw = _read_lines(AI_FILES), _read_lines(HUMAN_FILES)
    ai, human = _dedup(ai_raw), _dedup(human_raw)
    overlap = set(ai) & set(human)
    ai = [line for line in ai if line not in overlap]
    human = [line for line in human if line not in overlap]
    if verbose:
        print(f"AI:    {len(ai_raw)} lines -> {len(_dedup(ai_raw))} unique -> {len(ai)} kept")
        print(f"Human: {len(human_raw)} lines -> {len(_dedup(human_raw))} unique -> {len(human)} kept")
        print(f"Dropped {len(overlap)} lines present in both classes: {sorted(overlap)}")
    return ai + human, [AI] * len(ai) + [HUMAN] * len(human)


def split_exp1(verbose: bool = False) -> Split:
    """Stratified 80/20 split of independently sampled AI and human commands: (x_train, x_test, y_train, y_test)."""
    texts, labels = load_exp1(verbose)
    return train_test_split(texts, labels, test_size=TEST_SIZE, stratify=labels, random_state=SEED)


def load_pairs_exp2(verbose: bool = False) -> list[tuple[str, str]]:
    """Return (human, ai) command pairs for the same task, dropping pairs that can't be told apart."""
    with (DATA_DIR / "translations_exp2.tsv").open(newline="", encoding="utf-8") as f:
        raw = [(row["human"], row["ai"]) for row in csv.DictReader(f, delimiter="\t")]
    distinct = [(h, a) for h, a in raw if h != a]
    overlap = {h for h, _ in distinct} & {a for _, a in distinct}
    pairs = [(h, a) for h, a in distinct if h not in overlap and a not in overlap]
    if verbose:
        print(f"Pairs: {len(raw)} translated -> {len(distinct)} where AI differs from human -> {len(pairs)} kept")
        print(f"Dropped {len(distinct) - len(pairs)} pairs whose command appears in both classes: {sorted(overlap)}")
    return pairs


def _expand(pairs: list[tuple[str, str]]) -> tuple[list[str], list[int]]:
    ai, human = _dedup([a for _, a in pairs]), _dedup([h for h, _ in pairs])
    return ai + human, [AI] * len(ai) + [HUMAN] * len(human)


def split_exp2(verbose: bool = False) -> Split:
    """80/20 split by task, keeping each task's human and AI commands together: (x_train, x_test, y_train, y_test)."""
    train_pairs, test_pairs = train_test_split(load_pairs_exp2(verbose), test_size=TEST_SIZE, random_state=SEED)
    seen = {cmd for pair in train_pairs for cmd in pair}
    leaked = [pair for pair in test_pairs if seen.intersection(pair)]
    test_pairs = [pair for pair in test_pairs if pair not in leaked]
    if verbose:
        print(f"Dropped {len(leaked)} test pairs sharing a command with the training set: {leaked}")
    (x_train, y_train), (x_test, y_test) = _expand(train_pairs), _expand(test_pairs)
    return x_train, x_test, y_train, y_test


def prepared_path(experiment: str, name: str) -> Path:
    return PREPARED_DIR / f"{name}_{experiment}.tsv"


def load_prepared(experiment: str, name: str) -> tuple[list[str], list[int]]:
    """Read a split written by `just prepare` back as (texts, labels)."""
    labels = {v: k for k, v in LABEL_NAMES.items()}
    with prepared_path(experiment, name).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [row["text"] for row in rows], [labels[row["label"]] for row in rows]


def _write_tsv(path: Path, texts: list[str], labels: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["label", "text"])
        writer.writerows((LABEL_NAMES[y], x) for x, y in zip(texts, labels, strict=True))


SPLITS = {"exp1": split_exp1, "exp2": split_exp2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = SPLITS[args.experiment](verbose=True)
    PREPARED_DIR.mkdir(exist_ok=True)
    for name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        print(f"{name}: {len(y)} total, {sum(y)} AI, {len(y) - sum(y)} human")
        _write_tsv(prepared_path(args.experiment, name), x, y)
    print(f"Wrote {prepared_path(args.experiment, 'train')} and {prepared_path(args.experiment, 'test')}")


if __name__ == "__main__":
    main()
