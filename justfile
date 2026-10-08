set positional-arguments

default:
    just -l

# Download embedding model
download:
    hf download Qwen/Qwen3-Embedding-8B

format:
    uv run ruff format

lint:
    uv run ruff format --check
    uv run ruff check
    uv run ty check

# Deduplicate and split an experiment's dataset into prepared/{train,test}_<experiment>.tsv
prepare experiment:
    uv run python -m ai_detect.data {{experiment}}

train experiment:
    [ -f prepared/train_{{experiment}}.tsv ] || just prepare {{experiment}}
    uv run python -m ai_detect.train {{experiment}}

evaluate experiment *args:
    [ -f models/clf_{{experiment}}.joblib ] || just train {{experiment}}
    uv run python -m ai_detect.evaluate "$@"

# Score commands given as arguments, or start a REPL if none are given
predict experiment *commands:
    uv run python -m ai_detect.predict "$@"

# Convert the shell commands into natural language so that Haiku can later turn them into bash.
describe *args:
    uv run python -m ai_detect.describe "$@"

# Translate the natural language descriptions back into shell commands with Haiku.
translate *args:
    uv run python -m ai_detect.translate "$@"
