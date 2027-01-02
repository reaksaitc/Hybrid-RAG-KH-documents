"""Subprocess controller for memory-conscious semantic reranking."""

import sys
import json
import math
import subprocess
import time

from pathlib import Path
from urllib.request import Request, urlopen

from config import OLLAMA_BASE_URL


WORKER = Path(__file__).with_name("semantic_worker.py")
TIMEOUT = 300
_UNLOAD_POLL_INTERVAL = 0.5
_UNLOAD_POLL_BUDGET = 30.0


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

    return _query_loaded_ollama_models(timeout=30)


def _query_loaded_ollama_models(timeout):
    """Query model names with a caller-supplied HTTP timeout."""

    with urlopen(
        f"{OLLAMA_BASE_URL}/api/ps",
        timeout=timeout
    ) as response:
        payload = json.load(response)

    return [
        model["name"]
        for model in payload.get("models", [])
    ]


def release_ollama_memory():
    """Request unloading once per initial model, then confirm an empty list.

    The 30-second monotonic polling budget starts AFTER initial discovery and
    unload requests. It includes status-query time and sleeps (normally 0.5s).
    Each status request is capped to the remaining budget; late confirmations
    are rejected. urllib timeouts bound blocking socket operations, not the
    whole request, so an in-flight request may overrun the deadline before the
    post-request check runs. HTTP/connection exceptions propagate unchanged.

    Initial discovery retains its 30s HTTP timeout and each unload request its
    60s timeout; total operation duration can therefore exceed the polling
    budget. No synchronization with other requests is performed.
    """

    remaining = loaded_ollama_models()

    if not remaining:
        return

    for model in dict.fromkeys(remaining):
        unload_ollama_model(model)

    deadline = time.monotonic() + _UNLOAD_POLL_BUDGET

    while True:
        budget_left = deadline - time.monotonic()

        if budget_left <= 0:
            break

        observed = _query_loaded_ollama_models(timeout=min(30, budget_left))
        checked_at = time.monotonic()

        if checked_at > deadline:
            raise RuntimeError(
                f"Ollama unloading confirmation exceeded the "
                f"{_UNLOAD_POLL_BUDGET:g}s polling budget; "
                f"last remaining models: {remaining}; late model list: {observed}"
            )

        remaining = observed

        if not remaining:
            return

        budget_left = deadline - checked_at

        if budget_left <= 0:
            break

        time.sleep(min(_UNLOAD_POLL_INTERVAL, budget_left))

    raise RuntimeError(
        f"Ollama models remain loaded after the "
        f"{_UNLOAD_POLL_BUDGET:g}s polling budget: {remaining}"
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
