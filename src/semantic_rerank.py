"""Subprocess controller for memory-conscious semantic reranking."""

import sys
import json
import math
import subprocess

from pathlib import Path
from urllib.request import Request, urlopen

from config import OLLAMA_BASE_URL


WORKER = Path(__file__).with_name("semantic_worker.py")
TIMEOUT = 300


def unload_ollama_model(model):
    """Request immediate model unloading through Ollama."""

    request = Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps({
            "model": model,
            "keep_alive": 0,
            "stream": False
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urlopen(request, timeout=60) as response:
        json.load(response)


def loaded_ollama_models():
    """Return currently loaded Ollama model names."""

    with urlopen(
        f"{OLLAMA_BASE_URL}/api/ps",
        timeout=30
    ) as response:
        payload = json.load(response)

    return [
        model["name"]
        for model in payload.get("models", [])
    ]


def release_ollama_memory():
    """Unload active Ollama models before reranking."""

    for model in loaded_ollama_models():
        unload_ollama_model(model)

    remaining = loaded_ollama_models()

    if remaining:
        raise RuntimeError(
            f"Ollama models remain loaded: {remaining}"
        )


def semantic_rerank(question, candidates):
    """Rerank candidates using an isolated CPU subprocess."""

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not candidates:
        raise ValueError("Candidates cannot be empty")

    release_ollama_memory()

    payload = {
        "question": question,
        "passages": [
            passage["text"]
            for passage, _ in candidates
        ]
    }

    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(WORKER)],
        input=json.dumps(
            payload, ensure_ascii=False
        ),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=TIMEOUT
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Semantic reranker failed: "
            + result.stderr[-2000:]
        )

    report = json.loads(result.stdout)
    scores = report["scores"]

    if len(scores) != len(candidates):
        raise RuntimeError("Unexpected score count")

    if not all(
        isinstance(score, (int, float))
        and math.isfinite(score)
        for score in scores
    ):
        raise RuntimeError("Invalid reranker scores")

    reranked = [
        (passage, float(score))
        for (passage, _), score
        in zip(candidates, scores)
    ]

    reranked.sort(
        key=lambda item: item[1],
        reverse=True
    )

    diagnostics = {
        "model": report["model"],
        "loading_seconds": report["loading_seconds"],
        "inference_seconds": report["inference_seconds"]
    }

    return reranked, diagnostics
