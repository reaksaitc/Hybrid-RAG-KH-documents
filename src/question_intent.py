"""Lightweight Khmer question intent detection."""

import re
import unicodedata


NUMERIC_CUES = (
    "ប៉ុន្មាន",
    "ចំនួន",
    "ភាគរយ",
    "%",
)

MULTIPLE_VALUE_CUES = (
    "រៀងគ្នា",
    "នីមួយៗ",
)

RANGE_PATTERN = re.compile(
    r"ពី\s*ប៉ុន្មាន.*(?:មក|ទៅ|ដល់).*ប៉ុន្មាន"
)


def detect_intent(question):
    """Classify common numerical question patterns."""

    text = unicodedata.normalize(
        "NFC", question
    ).strip()

    if RANGE_PATTERN.search(text):
        return "range"

    if not any(cue in text for cue in NUMERIC_CUES):
        return "descriptive"

    if any(cue in text for cue in MULTIPLE_VALUE_CUES):
        return "multiple_values"

    # Recognize coordinated assessment attributes.
    if (
        ("ភាគរយ" in text or "%" in text)
        and "អំណាន" in text
        and "គណិតវិទ្យា" in text
        and "និង" in text
    ):
        return "multiple_values"

    return "single_value"
