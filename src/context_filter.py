
"""Question-aware context filtering for Khmer RAG."""

import re
import math
import unicodedata
from collections import Counter


def normalize_text(text):
    """Normalize Khmer text for similarity calculation."""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()

    return re.sub(r"[^\w\u1780-\u17ff]", "", text)


def character_trigrams(text):
    """Convert text into character-trigram frequencies."""
    text = normalize_text(text)

    return Counter(
        text[i:i + 3]
        for i in range(len(text) - 2)
    )


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between sparse vectors."""
    if not vector_a or not vector_b:
        return 0.0

    dot_product = sum(
        value * vector_b.get(key, 0)
        for key, value in vector_a.items()
    )

    norm_a = math.sqrt(
        sum(value ** 2 for value in vector_a.values())
    )

    norm_b = math.sqrt(
        sum(value ** 2 for value in vector_b.values())
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def split_context(text):
    """Split Khmer passages into smaller candidate segments."""
    segments = re.split(r"[។\n]+", text)

    return [
        segment.strip()
        for segment in segments
        if segment.strip()
    ]


def rank_segments(question, text):
    """Rank context segments by their relevance to the question."""
    question_vector = character_trigrams(question)

    results = []

    for index, segment in enumerate(split_context(text)):
        score = cosine_similarity(
            question_vector,
            character_trigrams(segment),
        )

        results.append({
            "index": index,
            "text": segment,
            "score": score,
        })

    return sorted(
        results,
        key=lambda item: item["score"],
        reverse=True,
    )


def filter_context(question, text, top_k=1, min_score=0.15):
    """Select relevant context segments with a safe fallback."""
    ranked = rank_segments(question, text)

    if not ranked:
        return text

    best_score = ranked[0]["score"]

    # Retain additional sentences with similar relevance.
    score_margin = 0.05

    selected = [
        item
        for item in ranked
        if item["score"] >= min_score
        and best_score - item["score"] <= score_margin
    ]

    # Preserve the original context when confidence is low.
    if not selected:
        return text

    # Preserve original document order.
    selected.sort(key=lambda item: item["index"])

    return "។ ".join(
        item["text"] for item in selected
    ) + "។"


def filter_passages(question, passages, top_k=1):
    """Filter passage text while preserving document metadata."""
    return [
        {
            **passage,
            "text": filter_context(
                question,
                passage["text"],
                top_k=top_k,
            ),
        }
        for passage in passages
    ]
