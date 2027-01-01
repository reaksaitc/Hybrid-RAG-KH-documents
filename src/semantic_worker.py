"""Isolated CPU worker for multilingual semantic reranking."""

import os
import sys
import json
import math
import time

from pathlib import Path
from contextlib import redirect_stdout


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

CACHE_DIR = Path(
    os.getenv(
        "RERANKER_CACHE_DIR",
        str(ROOT / ".venv/reranker-cache")
    )
)

MAX_LENGTH = 512
BATCH_SIZE = 1


def main():
    payload = json.load(sys.stdin)

    question = payload["question"]
    passages = payload["passages"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    if not isinstance(passages, list) or not passages:
        raise ValueError("Passages cannot be empty")

    if not all(isinstance(p, str) for p in passages):
        raise ValueError("Passages must contain strings")

    # Keep model-loading logs separate from JSON output.
    with redirect_stdout(sys.stderr):

        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(4)

        started = time.perf_counter()

        model = CrossEncoder(
            MODEL_NAME,
            device="cpu",
            max_length=MAX_LENGTH,
            cache_folder=str(CACHE_DIR),
            local_files_only=True
        )

        loading_seconds = time.perf_counter() - started

        pairs = [
            (question, passage)
            for passage in passages
        ]

        started = time.perf_counter()

        scores = model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False
        )

        inference_seconds = time.perf_counter() - started

    scores = [float(score) for score in scores]

    if len(scores) != len(passages):
        raise RuntimeError("Unexpected score count")

    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError("Non-finite reranking score")

    print(json.dumps({
        "model": MODEL_NAME,
        "scores": scores,
        "loading_seconds": round(loading_seconds, 3),
        "inference_seconds": round(inference_seconds, 3)
    }))


if __name__ == "__main__":
    main()
