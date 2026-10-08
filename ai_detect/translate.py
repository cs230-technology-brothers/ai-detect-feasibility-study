"""Experiment 2, leg 2: translate the natural-language descriptions back into shell commands with Haiku."""

import argparse
import asyncio
import csv
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from ai_detect.data import DATA_DIR
from ai_detect.describe import NOT_SURE

MODEL = "claude-haiku-5-5"
CONCURRENCY = 8
EXPERIMENTS = ["exp2"]

SYSTEM = """\
You are a shell expert. Given a task description, reply with a single shell command (zsh on Linux or macOS) that \
accomplishes it. Keep it to one line; chain steps with `&&`, `;` or pipes if needed."""


class Translation(BaseModel):
    command: str


def _cache_path(experiment: str) -> Path:
    return Path(f"cache/translations_{experiment}.jsonl")


def _load_descriptions(experiment: str) -> list[tuple[str, str]]:
    """Return (human command, description) pairs, skipping descriptions Haiku wasn't sure about."""
    with (DATA_DIR / f"descriptions_{experiment}.tsv").open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f, delimiter="\t")
        return [(row["command"], row["description"]) for row in rows if row["description"] != NOT_SURE]


def _load_cache(experiment: str) -> dict[str, str]:
    path = _cache_path(experiment)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["command"]: row["ai"] for row in map(json.loads, f)}


def _one_line(cmd: str) -> str:
    return "; ".join(line.strip() for line in cmd.splitlines() if line.strip())


async def _translate(
    client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, cmd: str, description: str
) -> tuple[str, str | None]:
    async with sem:
        try:
            response = await client.messages.parse(
                model=MODEL,
                max_tokens=2048,
                system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": description}],
                output_format=Translation,
            )
        except anthropic.APIStatusError as e:
            print(f"API error ({e.status_code}): {e.message}")
            return cmd, None
    parsed = response.parsed_output
    if parsed is None or not _one_line(parsed.command):
        print(f"No command for: {description}")
        return cmd, None
    return cmd, _one_line(parsed.command)


async def _run(experiment: str, limit: int | None) -> None:
    rows = _load_descriptions(experiment)
    cache = _load_cache(experiment)
    todo = [(cmd, desc) for cmd, desc in rows if cmd not in cache][:limit]
    print(f"{len(rows)} described commands, {len(cache)} cached, translating {len(todo)}")

    path = _cache_path(experiment)
    path.parent.mkdir(exist_ok=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    async with anthropic.AsyncAnthropic() as client:
        tasks = [_translate(client, sem, cmd, desc) for cmd, desc in todo]
        with path.open("a", encoding="utf-8") as f:
            for done, task in enumerate(asyncio.as_completed(tasks), 1):
                cmd, ai = await task
                if ai is not None:
                    f.write(json.dumps({"command": cmd, "ai": ai}) + "\n")
                    f.flush()
                if done % 50 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)}")


def _write_tsv(out_path: Path, rows: list[tuple[str, str]], cache: dict[str, str]) -> int:
    written = [(desc, cmd, cache[cmd]) for cmd, desc in rows if cmd in cache]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["description", "human", "ai"])
        writer.writerows(written)
    return len(written)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--limit", type=int, help="translate at most this many uncached descriptions")
    args = parser.parse_args()
    load_dotenv()
    asyncio.run(_run(args.experiment, args.limit))
    rows = _load_descriptions(args.experiment)
    out_path = DATA_DIR / f"translations_{args.experiment}.tsv"
    written = _write_tsv(out_path, rows, _load_cache(args.experiment))
    print(f"Wrote {written} rows to {out_path} ({len(rows) - written} still untranslated)")


if __name__ == "__main__":
    main()
