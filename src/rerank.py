"""Lightweight evidence selection for full-corpus retrieval."""


def page_diversity(results):
    """Prioritize the highest-ranked passage from each page."""

    selected = []
    remaining = []
    seen = set()

    for item in results:
        passage, score = item

        key = (
            passage["document_id"],
            passage["pdf_page"]
        )

        if key in seen:
            remaining.append(item)
        else:
            selected.append(item)
            seen.add(key)

    return selected + remaining


def select_candidates(results, top_k=10):
    """Return page-diverse retrieval candidates."""

    if top_k < 1:
        raise ValueError("top_k must be positive")

    return page_diversity(results)[:top_k]

import re
import unicodedata

KHMER_DIGITS = str.maketrans(
    "០១២៣៤៥៦៧៨៩",
    "0123456789"
)

SECTION_PATTERN = re.compile(
    r"(យុទ្ធសាស្ត្រ|កំណែទម្រង់|ជំពូក|ផ្នែក|មាត្រា)"
    r"\s*(?:ទី\s*)?([0-9]+)(?![0-9])"
)


def section_keys(text):
    normalized = unicodedata.normalize(
        "NFC", text
    ).translate(KHMER_DIGITS)

    return set(SECTION_PATTERN.findall(normalized))


def section_aware_rank(question, results):
    """Prioritize explicit section matches while retaining all candidates."""

    requested = section_keys(question)

    if not requested:
        return results

    return sorted(
        results,
        key=lambda item: (
            bool(requested & section_keys(item[0]["text"])),
            item[1]
        ),
        reverse=True
    )
