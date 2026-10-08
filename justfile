set positional-arguments

# Download embedding model
download:
    hf download Qwen/Qwen3-Embedding-8B

format:
    uv run ruff format

lint:
    uv run ruff format --check
    uv run ruff check
    uv run ty check

prepare:
    uv run python -m ai_detect.data

train:
    uv run python -m ai_detect.train

evaluate *args:
    [ -f models/clf.joblib ] || just train
    uv run python -m ai_detect.evaluate {{args}}

predict +commands:
    uv run python -m ai_detect.predict "$@"

# Convert the shell commands into natural language so that Haiku can later turn them into bash.
describe *args:
    uv run python -m ai_detect.describe "$@"

# Translate the natural language descriptions back into shell commands with Haiku.
translate *args:
    uv run python -m ai_detect.translate "$@"
