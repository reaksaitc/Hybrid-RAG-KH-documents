"""Experimental attribute-aware percentage validation."""

import re
import unicodedata
from decimal import Decimal

from question_intent import detect_intent


KHMER_DIGITS = str.maketrans(
    "០១២៣៤៥៦៧៨៩",
    "0123456789"
)

ATTRIBUTES = {
    "reading": "អំណាន",
    "mathematics": "គណិតវិទ្យា"
}

PERCENTAGE = r"([0-9]+(?:[.,][0-9]+)?)\s*(?:%|ភាគរយ)"


def normalize(text):
    return unicodedata.normalize(
        "NFC", text
    ).translate(KHMER_DIGITS)


def parse_value(value):
    return Decimal(value.replace(",", "."))


def requested_attributes(question):
    return [
        key
        for key, label in ATTRIBUTES.items()
        if label in question
    ]


def extract_percentage_facts(text, order="value_first"):
    """Extract facts from supported clause patterns."""

    text = normalize(text)

    facts = {
        key: set()
        for key in ATTRIBUTES
    }

    clauses = re.split(
        r"។|\n|;|និង", text
    )

    for clause in clauses:
        for key, label in ATTRIBUTES.items():

            if order == "value_first":
                pattern = (
                    PERCENTAGE
                    + r"[^%។\n]{0,100}?"
                    + re.escape(label)
                )
            else:
                pattern = (
                    re.escape(label)
                    + r"[^%។\n]{0,100}?"
                    + PERCENTAGE
                )

            for match in re.finditer(pattern, clause):
                facts[key].add(
                    parse_value(match.group(1))
                )

    return facts


def validate_percentage_association(
    question, answer, sources
):
    """
    Return:
        True: supported attribute-value mapping
        False: rejected mapping
        None: outside supported validation scope
    """

    if "ភាគរយ" not in question and "%" not in question:
        return None

    attributes = requested_attributes(question)

    if not attributes:
        return None

    if detect_intent(question) == "range":
        return None

    expected = {
        key: set()
        for key in attributes
    }

    requested_years = set(
        re.findall(
            r"ឆ្នាំ\s*([0-9]{4})",
            normalize(question)
        )
    )

    rejected_context = False

    for source in sources:

        source_text = normalize(source["text"])

        sentences = re.split(
            r"[។\n;]+", source_text
        )

        for sentence in sentences:

            facts = extract_percentage_facts(
                sentence, order="value_first"
            )

            # Determine extraction direction per clause.
            # Avoid associating a preceding attribute with
            # a percentage belonging to the next attribute.
            facts = {key: set() for key in ATTRIBUTES}

            for clause in re.split(r"និង|;", sentence):

                forward = extract_percentage_facts(
                    clause, order="value_first"
                )

                if any(forward.values()):
                    selected = forward
                else:
                    selected = extract_percentage_facts(
                        clause, order="attribute_first"
                    )

                for key in ATTRIBUTES:
                    facts[key].update(selected[key])

            if not any(facts[key] for key in attributes):
                continue

            source_years = set(
                re.findall(
                    r"ឆ្នាំ\s*([0-9]{4})",
                    sentence
                )
            )

            if requested_years and source_years:
                if source_years != requested_years:
                    rejected_context = True
                    continue

            if requested_years and not source_years:
                continue

            if any(
                marker in sentence
                for marker in (
                    "មិនមែន",
                    "ពុំមែន",
                    "អត់មែន"
                )
            ):
                rejected_context = True
                continue

            for key in attributes:
                expected[key].update(facts[key])

    if rejected_context and not any(expected.values()):
        return False

    # Missing or conflicting evidence.
    if any(len(values) != 1 for values in expected.values()):
        return None

    answer_text = normalize(answer)

    values = [
        parse_value(match)
        for match in re.findall(
            PERCENTAGE, answer_text
        )
    ]

    if len(values) != len(attributes):
        return False

    # Single percentage without an explicit label.
    if len(attributes) == 1 and re.fullmatch(
        PERCENTAGE + r"\s*[។.]?",
        answer_text.strip()
    ):
        return values[0] in expected[attributes[0]]

    # Explicit attribute-value associations.
    actual = extract_percentage_facts(
        answer_text,
        order="attribute_first"
    )

    # Also recognize value-first answer sentences.
    alternative = extract_percentage_facts(
        answer_text,
        order="value_first"
    )

    for key in attributes:
        if not actual[key]:
            actual[key] = alternative[key]

    return all(
        actual[key] == expected[key]
        for key in attributes
    ) and all(
        not actual[key]
        for key in ATTRIBUTES
        if key not in attributes
    )
