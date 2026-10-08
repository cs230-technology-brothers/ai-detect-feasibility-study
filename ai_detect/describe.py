"""Experiment 2, leg 1: describe each human shell command in natural language with Haiku."""

import argparse
import asyncio
import csv
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from ai_detect.data import DATA_DIR, HUMAN_FILES, _read_lines

MODEL = "claude-haiku-5-5"
CONTEXT = 3
CONCURRENCY = 8
NOT_SURE = "NOT SURE"
CACHE_PATH = Path("cache/descriptions.jsonl")
OUT_PATH = DATA_DIR / "exp2_descriptions.tsv"

SYSTEM = """\
You turn shell commands from a developer's zsh history into the natural-language task the developer was trying to do.

Write ONE imperative, self-contained sentence describing the intent, in the style of a task request someone might \
give to an assistant (e.g. "Download the Krea-2 turbo 8-step safetensors files from Hugging Face", "Show disk usage \
of all mounted filesystems in human-readable form"). Someone reading only your sentence should be able to write an \
equivalent command. Mention specific names, paths, URLs, packages and options that matter, but do not quote the \
command verbatim.

You are also shown a few neighbouring commands from the same history. Use them only to understand the target \
command's intent (e.g. which directory a `cd` or `ls` happens in); describe only the target command.

Set `sure` to false if you cannot confidently tell what the command does or why, for example unknown personal \
aliases or functions (like `gst`, `agu`, `cdf`), or commands too trivial or context-free to have a clear intent. \
In that case `description` may be empty."""


class Description(BaseModel):
    description: str
    sure: bool


def _load_commands() -> dict[str, str]:
    """Map each unique command to a prompt showing it with its first occurrence's surrounding history."""
    prompts: dict[str, str] = {}
    for name in HUMAN_FILES:
        lines = _read_lines([name])
        for i, cmd in enumerate(lines):
            if cmd in prompts:
                continue
            before = lines[max(0, i - CONTEXT) : i]
            after = lines[i + 1 : i + 1 + CONTEXT]
            prompts[cmd] = (
                "<context_before>\n" + "\n".join(before) + "\n</context_before>\n"
                f"<target_command>\n{cmd}\n</target_command>\n"
                "<context_after>\n" + "\n".join(after) + "\n</context_after>"
            )
    return prompts


def _load_cache() -> dict[str, str]:
    if not CACHE_PATH.exists():
        return {}
    with CACHE_PATH.open(encoding="utf-8") as f:
        return {row["command"]: row["description"] for row in map(json.loads, f)}


async def _describe(client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, cmd: str, prompt: str) -> tuple[str, str]:
    return cmd, await _ask(client, sem, prompt)


async def _ask(client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, prompt: str) -> str:
    async with sem:
        try:
            response = await client.messages.parse(
                model=MODEL,
                max_tokens=2048,
                system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": prompt}],
                output_format=Description,
            )
        except anthropic.APIStatusError as e:
            print(f"API error ({e.status_code}): {e.message}")
            return NOT_SURE
    parsed = response.parsed_output
    if parsed is None or not parsed.sure or not parsed.description.strip():
        return NOT_SURE
    return parsed.description.strip()


async def _run(limit: int | None) -> None:
    prompts = _load_commands()
    cache = _load_cache()
    todo = [cmd for cmd in prompts if cmd not in cache][:limit]
    print(f"{len(prompts)} unique commands, {len(cache)} cached, describing {len(todo)}")

    CACHE_PATH.parent.mkdir(exist_ok=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    async with anthropic.AsyncAnthropic() as client:
        tasks = [_describe(client, sem, cmd, prompts[cmd]) for cmd in todo]
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            for done, task in enumerate(asyncio.as_completed(tasks), 1):
                cmd, description = await task
                f.write(json.dumps({"command": cmd, "description": description}) + "\n")
                f.flush()
                if done % 50 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)}")


def _write_tsv(cache: dict[str, str], commands: list[str]) -> None:
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["command", "description"])
        writer.writerows((cmd, cache[cmd]) for cmd in commands if cmd in cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="describe at most this many uncached commands")
    args = parser.parse_args()
    load_dotenv()
    asyncio.run(_run(args.limit))
    commands = list(_load_commands())
    cache = _load_cache()
    _write_tsv(cache, commands)
    written = [cmd for cmd in commands if cmd in cache]
    unsure = sum(cache[cmd] == NOT_SURE for cmd in written)
    print(f"Wrote {len(written)} rows ({unsure} {NOT_SURE}) to {OUT_PATH}")


if __name__ == "__main__":
    main()
