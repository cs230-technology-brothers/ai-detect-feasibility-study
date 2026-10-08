"""Experiment 2, leg 1: describe each human shell command in natural language with Haiku."""

import argparse
import asyncio
import csv
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from ai_detect.data import DATA_DIR, HUMAN_FILES, _dedup, _read_lines

MODEL = "claude-haiku-5-5"
CONCURRENCY = 8
NOT_SURE = "NOT SURE"
EXPERIMENTS = ["exp2"]

SYSTEM = """\
You turn shell commands from a developer's zsh history into the natural-language task the developer was trying to do.

Write ONE imperative, self-contained sentence describing the intent, in the style of a task request someone might \
give to an assistant (e.g. "Download the Krea-2 turbo 8-step safetensors files from Hugging Face", "Show disk usage \
of all mounted filesystems in human-readable form"). Someone reading only your sentence should be able to write an \
equivalent command. Mention specific names, paths, URLs, packages and options that matter, but do not quote the \
command verbatim.

Set `sure` to false if you cannot confidently tell what the command does or why, for example unknown personal \
aliases or functions (like `gst`, `agu`, `cdf`). \
In that case `description` may be empty."""


class Description(BaseModel):
    description: str
    sure: bool


def _load_commands() -> list[str]:
    return _dedup(_read_lines(HUMAN_FILES))


def _cache_path(experiment: str) -> Path:
    return Path(f"cache/descriptions_{experiment}.jsonl")


def _out_path(experiment: str) -> Path:
    return DATA_DIR / f"descriptions_{experiment}.tsv"


def _load_cache(experiment: str) -> dict[str, str]:
    path = _cache_path(experiment)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["command"]: row["description"] for row in map(json.loads, f)}


async def _describe(client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, cmd: str) -> tuple[str, str]:
    async with sem:
        try:
            response = await client.messages.parse(
                model=MODEL,
                max_tokens=2048,
                system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": cmd}],
                output_format=Description,
            )
        except anthropic.APIStatusError as e:
            print(f"API error ({e.status_code}): {e.message}")
            return cmd, NOT_SURE
    parsed = response.parsed_output
    if parsed is None or not parsed.sure or not parsed.description.strip():
        return cmd, NOT_SURE
    return cmd, parsed.description.strip()


async def _run(experiment: str, limit: int | None) -> None:
    commands = _load_commands()
    cache = _load_cache(experiment)
    todo = [cmd for cmd in commands if cmd not in cache][:limit]
    print(f"{len(commands)} unique commands, {len(cache)} cached, describing {len(todo)}")

    path = _cache_path(experiment)
    path.parent.mkdir(exist_ok=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    async with anthropic.AsyncAnthropic() as client:
        tasks = [_describe(client, sem, cmd) for cmd in todo]
        with path.open("a", encoding="utf-8") as f:
            for done, task in enumerate(asyncio.as_completed(tasks), 1):
                cmd, description = await task
                f.write(json.dumps({"command": cmd, "description": description}) + "\n")
                f.flush()
                if done % 50 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)}")


def _write_tsv(out_path: Path, cache: dict[str, str], commands: list[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["command", "description"])
        writer.writerows((cmd, cache[cmd]) for cmd in commands if cmd in cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--limit", type=int, help="describe at most this many uncached commands")
    args = parser.parse_args()
    load_dotenv()
    asyncio.run(_run(args.experiment, args.limit))
    commands = _load_commands()
    cache = _load_cache(args.experiment)
    out_path = _out_path(args.experiment)
    _write_tsv(out_path, cache, commands)
    written = [cmd for cmd in commands if cmd in cache]
    unsure = sum(cache[cmd] == NOT_SURE for cmd in written)
    print(f"Wrote {len(written)} rows ({unsure} {NOT_SURE}) to {out_path}")


if __name__ == "__main__":
    main()
