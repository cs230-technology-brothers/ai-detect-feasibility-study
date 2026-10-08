"""Embed shell commands with Qwen3-Embedding, caching results on disk."""

import hashlib
from functools import cache
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
PROMPT = "Instruct: Classify whether this shell command was written by an AI or a human\nQuery: "
BATCH_SIZE = 32
CACHE_DIR = Path("cache")


@cache
def _model() -> SentenceTransformer:
    return SentenceTransformer(
        MODEL_NAME,
        device="cuda",
        model_kwargs={
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
            "torch_dtype": torch.float16,
        },
        processor_kwargs={"padding_side": "left"},
    )


def _cache_path() -> Path:
    key = hashlib.sha256(f"{MODEL_NAME}\n{PROMPT}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"embeddings-{key}.npz"


def _load_cache() -> dict[str, np.ndarray]:
    path = _cache_path()
    if not path.exists():
        return {}
    data = np.load(path)
    return dict(zip(data["texts"].tolist(), data["embeddings"], strict=True))


def _save_cache(cached: dict[str, np.ndarray]) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(_cache_path(), texts=np.array(list(cached)), embeddings=np.stack(list(cached.values())))


def embed(texts: list[str], progress: bool = True) -> np.ndarray:
    """Return an (n, dim) array of normalized embeddings, computing only the uncached ones."""
    cached = _load_cache()
    missing = list(dict.fromkeys(t for t in texts if t not in cached))
    if missing:
        vectors = _model().encode(
            missing, prompt=PROMPT, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=progress
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        for i, text in enumerate(missing):
            cached[text] = vectors[i, :]
        _save_cache(cached)
    return np.stack([cached[t] for t in texts])
