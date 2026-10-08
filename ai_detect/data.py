"""Load, deduplicate and split the AI vs. human shell-command dataset."""

import csv
from pathlib import Path

from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
PREPARED_DIR = Path("prepared")
AI_FILES = ["haiku_1644.cm"]
HUMAN_FILES = ["zsh_history_chesed.cm", "zsh_history_ice-cracker.cm"]
AI, HUMAN = 1, 0
TEST_SIZE = 0.2
SEED = 42


def _read_lines(files: list[str]) -> list[str]:
    lines = []
    for name in files:
        text = (DATA_DIR / name).read_text(encoding="utf-8", errors="replace")
        lines.extend(line.strip() for line in text.splitlines())
    return [line for line in lines if line]


def _dedup(lines: list[str]) -> list[str]:
    return list(dict.fromkeys(lines))


def load_dataset(verbose: bool = False) -> tuple[list[str], list[int]]:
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


def split() -> tuple[list[str], list[str], list[int], list[int]]:
    """Stratified 80/20 split: (x_train, x_test, y_train, y_test)."""
    texts, labels = load_dataset()
    return train_test_split(texts, labels, test_size=TEST_SIZE, stratify=labels, random_state=SEED)


def _write_tsv(path: Path, texts: list[str], labels: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["label", "text"])
        writer.writerows(("ai" if y == AI else "human", x) for x, y in zip(texts, labels, strict=True))


def main() -> None:
    load_dataset(verbose=True)
    x_train, x_test, y_train, y_test = split()
    for name, y in (("train", y_train), ("test", y_test)):
        print(f"{name}: {len(y)} total, {sum(y)} AI, {len(y) - sum(y)} human")
    PREPARED_DIR.mkdir(exist_ok=True)
    _write_tsv(PREPARED_DIR / "train.tsv", x_train, y_train)
    _write_tsv(PREPARED_DIR / "test.tsv", x_test, y_test)
    print(f"Wrote {PREPARED_DIR}/train.tsv and {PREPARED_DIR}/test.tsv")


if __name__ == "__main__":
    main()
