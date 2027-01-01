"""Deterministic single-quantity evaluation for controlled development research.

Public API:
    normalize_text(text) -> str
    extract_quantities(text, *, monetary_dot_thousands=False) -> list[dict]
    evaluate_numeric_answer(answer, benchmark_item, *,
                            monetary_dot_thousands=False) -> dict

All public results are JSON-safe. Decimal values are strings, never floats.
Evaluation statuses are correct, incorrect_value, incorrect_unit, missing_unit,
missing_value, ambiguous_format, conflicting_values, not_applicable, unsupported,
and evaluation_error. numeric_correct is True/False only for decided comparisons
and missing values/units; otherwise it is None (manual review or not applicable).

Result schema:
* status: one of the statuses above; numeric_correct: bool or None;
  reason: explanatory code; format_policy: {monetary_dot_thousands: bool};
  error: None or {type: exception class name, message: explanation}.
* expected: None or {value, unit, canonical_value, canonical_unit, source}.
  Values are decimal strings; source is metadata or reference.
* candidates: every detected numeric cluster, including ignored identifiers.
  Each has text, unit_text (explicit spelling or None), unit (normalized name
  or None), value, canonical_value, canonical_unit, role (quantity, identifier,
  year), format_status (parsed, ambiguous), reason, and interpretations (possible
  decimal strings). Unresolved values/canonical units are None, not guessed.

Formatting policy (applied independently to answer and reference):
* NFKC, Khmer digits, zero-width characters and whitespace are normalized.
* Valid comma thousands and space thousands are grouping; a single comma with
  a non-three-digit fractional part is decimal. Mixed separators must conform
  to comma-group/dot-decimal or dot-group/comma-decimal notation.
* A single dot followed by three digits is ambiguous when both decimal and
  grouping readings are valid. Percent dots are decimal. Leading-zero decimals
  are decimal. Repeated, well-formed dot groups are unambiguous grouping.
* monetary_dot_thousands=True explicitly selects the benchmark's dot-grouped
  monetary convention, ONLY for a quantity with a unit in that same text.
  It never obtains a generated unit from a question, reference, or metadata.
  For example, 1.410 million KHR becomes 1410 million KHR under this option;
  450.5 million KHR remains decimal under either policy. Choose the policy
  before examining answers, consistently across experimental configurations.

Candidate selection never uses the expected value. Explicit strategy/section/
page identifiers, years, ages and grades are recorded but ignored. All remaining
quantities participate: distinct values or units conflict, even if one matches
the target. Repeated equivalent quantities are allowed; mixed unitless and
unit-bearing quantities require review. Multi-value/range/attribute-sensitive
tasks are unsupported. Coordinated numerical questions are conservatively
referred for review even when they might request a single aggregate quantity.
A correct result covers value and unit only, not facts,
attribute/year associations, negation, entailment, or full semantic correctness.

Units: percent is compared in percentage points (8% -> 8, not .08); million_KHR
is converted exactly to KHR by 10**6. USD/EUR (also in millions) and kg are
recognized for mismatch reporting only. No exchange rates, tolerances, or
production imports are used.
Metadata expected_numeric_value and expected_unit take precedence when supplied;
missing reference components may come from a single explicit reference quantity.
Numeric metadata uses machine decimal notation (including numeric strings): its
decimal dot is never interpreted as grouping by the display-format option.
Question text is used only to detect applicability or unsupported task shapes.
"""

import re
import unicodedata
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation


_KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_NUMBER = re.compile(
    r"(?<![0-9.,])[+-]?(?:[0-9]+(?:[.,]+[0-9]+| [0-9]{3}(?![0-9]))*"
    r"|[.,][0-9]+)"
)
_UNIT = re.compile(
    r"(?<![A-Za-z])(?:million\s*(?:KHR|riels?|USD|(?:US\s*)?dollars?|EUR|euros?)\b|"
    r"លាន\s*(?:រៀល|ដុល្លារ)|"
    r"percent(?:age)?\b|ភាគរយ|%|KHR\b|riels?\b|រៀល|"
    r"USD\b|US\s*dollars?\b|dollars?\b|ដុល្លារ|\$|"
    r"EUR\b|euros?\b|€|kilograms?\b|kg\b)", re.I,
)
_PREFIX_GAP = re.compile(r"[\s()\[\]:៖=]*")
_SUFFIX_GAP = re.compile(r"\s*[(\[]?\s*")
_IDENTIFIER = re.compile(
    r"(?:\b(?:strategy|section|chapter|page|table|figure|id)"
    r"(?:\s+(?:no\.?|number))?|យុទ្ធសាស្ត្រ(?:ទី)?|ទំព័រ|ផ្នែកទី)"
    r"\s*[:#.]?\s*$", re.I,
)
_YEAR = re.compile(r"(?:\byear|ឆ្នាំ)\s*$", re.I)
_AGE_GRADE = re.compile(r"(?:\bage|\bgrade|អាយុ|ថ្នាក់ទី)\s*$", re.I)
_NUMERICAL_QUESTION = re.compile(r"ប៉ុន្មាន|ចំនួន|ភាគរយ|%|\bhow (?:much|many)\b|\bpercent", re.I)
_MULTIPLE_QUESTION = re.compile(
    r"រៀងគ្នា|នីមួយៗ|ពី\s*ប៉ុន្មាន.*(?:ទៅ|ដល់|មក).*ប៉ុន្មាន|"
    r"\b(?:respectively|each|both|range|and)\b|(?:^|\s)និង|"
    r"\bfrom\s+[0-9].*\bto\s+[0-9]|ពី\s*[0-9].*(?:ទៅ|ដល់)\s*[0-9]", re.I,
)
_SCALES = {"percent": ("percent", 0), "KHR": ("KHR", 0),
           "million_KHR": ("KHR", 6)}


def normalize_text(text):
    """Normalize scripts/spacing without stripping decimal/group separators."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = unicodedata.normalize("NFKC", text).translate(_KHMER_DIGITS)
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text).replace("−", "-")
    return re.sub(r"\s+", " ", text).strip()


def _unit_name(text):
    key = normalize_text(text).casefold().replace("_", " ")
    key = re.sub(r"\s+", "", key)
    if key in {"%", "ភាគរយ", "percent", "percentage"}:
        return "percent"
    if key in {"លានរៀល", "millionkhr", "millionriel", "millionriels"}:
        return "million_KHR"
    if key in {"រៀល", "khr", "riel", "riels"}:
        return "KHR"
    if key in {"usd", "usdollar", "usdollars", "dollar", "dollars", "$", "ដុល្លារ"}:
        return "USD"
    if key in {"millionusd", "millionusdollar", "millionusdollars", "milliondollar", "milliondollars", "លានដុល្លារ"}:
        return "million_USD"
    if key in {"eur", "euro", "euros", "€"}:
        return "EUR"
    if key in {"millioneur", "millioneuro", "millioneuros"}:
        return "million_EUR"
    if key in {"kg", "kilogram", "kilograms"}:
        return "kg"
    return None


def _decimal_string(value):
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _canonical(value, unit):
    if unit not in _SCALES:
        return None, None
    canonical_unit, exponent = _SCALES[unit]
    sign, digits, power = value.as_tuple()
    # Changing the Decimal exponent by an integer power is exact even when the
    # caller's Decimal context precision is smaller than the quantity's digits.
    return _decimal_string(Decimal((sign, digits, power + exponent))), canonical_unit


def _parse_number(text, unit, monetary_dot_thousands):
    """Return (Decimal | None, reason | None, alternative value strings)."""
    sign = text[0] if text.startswith(("+", "-")) else ""
    body = text[len(sign):]
    if " " in body:
        if not re.fullmatch(r"[0-9]{1,3}(?: [0-9]{3})+(?:\.[0-9]+)?", body):
            return None, "unsupported_space_grouping", []
        return Decimal(sign + body.replace(" ", "")), None, []
    if re.fullmatch(r"[0-9]+", body):
        return Decimal(sign + body), None, []
    if "," in body:
        if re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", body):
            return Decimal(sign + body.replace(",", "")), None, []
        if re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{3})+,[0-9]+", body):
            return Decimal(sign + body.replace(".", "").replace(",", ".")), None, []
        if re.fullmatch(r"[0-9]*,[0-9]+", body) and len(body.split(",")[1]) != 3:
            return Decimal(sign + body.replace(",", ".")), None, []
        return None, "ambiguous_or_malformed_separators", []
    if re.fullmatch(r"[0-9]*\.[0-9]+", body):
        decimal = Decimal(sign + body)
        grouping_possible = bool(re.fullmatch(r"[1-9][0-9]{0,2}\.[0-9]{3}", body))
        if grouping_possible and unit != "percent":
            grouped = Decimal(sign + body.replace(".", ""))
            if monetary_dot_thousands and unit in {"KHR", "million_KHR"}:
                return grouped, None, []
            return None, "single_dot_has_decimal_and_grouping_readings", [
                _decimal_string(decimal), _decimal_string(grouped),
            ]
        return decimal, None, []
    if re.fullmatch(r"[1-9][0-9]{0,2}(?:\.[0-9]{3}){2,}", body):
        return Decimal(sign + body.replace(".", "")), None, []
    return None, "ambiguous_or_malformed_separators", []


def _role(text, start, end, unit):
    before = text[max(0, start - 64):start]
    if _IDENTIFIER.search(before):
        return "identifier"
    if _YEAR.search(before) or (
        re.search(r"\bin\s*$", before, re.I)
        and re.fullmatch(r"[0-9]{4}", text[start:end])
        and unit is None
    ):
        return "year"
    if _AGE_GRADE.search(before):
        return "identifier"
    # Avoid treating P1410, Q8, ISO9001 or model versions as answer quantities.
    if unit is None and (
        (start and re.match(r"[A-Za-z_]", text[start - 1]))
        or (end < len(text) and re.match(r"[A-Za-z_]", text[end]))
    ):
        return "identifier"
    return "quantity"


def extract_quantities(text, *, monetary_dot_thousands=False):
    """Extract JSON-safe records without using any expected answer.

    Unit prefixes/suffixes must be adjacent, apart from whitespace or local
    brackets/colon punctuation. Units cannot be shared across separate numbers.
    Candidate text and offsets, when used internally, refer to normalized text.
    Unsupported or ambiguous numeric clusters remain whole, never split into
    conveniently matching smaller numbers.
    """
    if not isinstance(monetary_dot_thousands, bool):
        raise TypeError("monetary_dot_thousands must be bool")
    text = normalize_text(text)
    numbers = list(_NUMBER.finditer(text))
    units = list(_UNIT.finditer(text))
    assignments = {}
    used = set()
    # Reserve suffix units first, so '8% 10' cannot lend '%' to the bare 10.
    for index, number in enumerate(numbers):
        for unit_index, unit in enumerate(units):
            if unit.start() >= number.end() and _SUFFIX_GAP.fullmatch(text[number.end():unit.start()]):
                assignments[index] = unit_index
                used.add(unit_index)
                break
    for index, number in enumerate(numbers):
        if index not in assignments:
            for unit_index in range(len(units) - 1, -1, -1):
                unit = units[unit_index]
                if unit_index not in used and unit.end() <= number.start() and _PREFIX_GAP.fullmatch(text[unit.end():number.start()]):
                    assignments[index] = unit_index
                    used.add(unit_index)
                    break
    result = []
    for index, number in enumerate(numbers):
        unit_text = units[assignments[index]].group() if index in assignments else None
        unit = _unit_name(unit_text) if unit_text else None
        value, reason, alternatives = _parse_number(number.group(), unit, monetary_dot_thousands)
        canonical_value, canonical_unit = _canonical(value, unit) if value is not None else (None, None)
        result.append({
            "text": number.group(), "unit_text": unit_text, "unit": unit,
            "value": _decimal_string(value) if value is not None else None,
            "canonical_value": canonical_value, "canonical_unit": canonical_unit,
            "role": _role(text, number.start(), number.end(), unit),
            "format_status": "ambiguous" if value is None else "parsed",
            "reason": reason, "interpretations": alternatives,
        })
    return result


def evaluate_numeric_answer(generated_answer, benchmark_item, *, monetary_dot_thousands=False):
    """Evaluate a single value/unit against explicit metadata or a reference.

    benchmark_item is a mapping accepting existing benchmark fields: question,
    category, answerable, reference_answer, expected_numeric_value, expected_unit.
    Optional attribute_sensitive=True or numeric_intent=multiple_values/range
    requests manual review. Invalid inputs/metadata produce evaluation_error
    with an error type/message instead of a numerical correctness claim.
    """
    result = {
        "status": "evaluation_error", "numeric_correct": None, "reason": None,
        "expected": None, "candidates": [], "error": None,
        "format_policy": {"monetary_dot_thousands": monetary_dot_thousands
                          if isinstance(monetary_dot_thousands, bool) else None},
    }

    def finish(status, reason, correct=None):
        result.update(status=status, reason=reason, numeric_correct=correct)
        return result

    try:
        if not isinstance(benchmark_item, Mapping):
            raise TypeError("benchmark_item must be a mapping")
        candidates = extract_quantities(generated_answer, monetary_dot_thousands=monetary_dot_thousands)
        result["candidates"] = candidates
        explicit_value = benchmark_item.get("expected_numeric_value")
        explicit_unit = benchmark_item.get("expected_unit")
        has_metadata = explicit_value is not None or explicit_unit is not None
        category = benchmark_item.get("category")
        if benchmark_item.get("answerable") is False or (
            category in {"fact", "unanswerable"} and not has_metadata
        ):
            return finish("not_applicable", "no_single_numerical_target")

        reference = benchmark_item.get("reference_answer")
        reference = "" if reference is None else reference
        reference_candidates = [q for q in extract_quantities(
            reference, monetary_dot_thousands=monetary_dot_thousands
        ) if q["role"] == "quantity"]
        question = normalize_text(benchmark_item.get("question", ""))
        if not has_metadata and not reference_candidates and category != "numerical" and not _NUMERICAL_QUESTION.search(question):
            return finish("not_applicable", "no_single_numerical_target")
        if (
            category in {"multiple", "range"}
            or benchmark_item.get("numeric_intent") in {"multiple_values", "range"}
            or benchmark_item.get("attribute_sensitive") is True
            or isinstance(explicit_value, (list, tuple, dict))
            or len(reference_candidates) > 1
            or _MULTIPLE_QUESTION.search(question)
        ):
            return finish("unsupported", "multiple_or_attribute_sensitive_target_requires_manual_review")

        reference_quantity = reference_candidates[0] if reference_candidates else None
        if explicit_unit is not None:
            unit = _unit_name(explicit_unit)
            if unit is None:
                return finish("unsupported", "unsupported_expected_unit")
        else:
            unit = reference_quantity["unit"] if reference_quantity else None
        if unit not in _SCALES:
            return finish("unsupported", "reference_has_no_supported_explicit_unit")

        if explicit_value is not None:
            if isinstance(explicit_value, bool) or not isinstance(explicit_value, (str, int, float, Decimal)):
                raise TypeError("expected_numeric_value must be a scalar number or numeric string")
            numeric_text = normalize_text(str(explicit_value))
            if not isinstance(explicit_value, str) or re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", numeric_text):
                value = Decimal(numeric_text)
                if not value.is_finite():
                    raise ValueError("expected_numeric_value must be finite")
            else:
                if not _NUMBER.fullmatch(numeric_text):
                    raise ValueError("expected_numeric_value is not a finite supported number")
                value, reason, _ = _parse_number(numeric_text, unit, monetary_dot_thousands)
                if value is None:
                    raise ValueError("ambiguous expected_numeric_value: " + reason)
            source = "metadata"
        elif reference_quantity is None:
            return finish("unsupported", "reference_has_no_numerical_target")
        elif reference_quantity["format_status"] == "ambiguous":
            return finish("ambiguous_format", "reference_format_requires_manual_review")
        else:
            value = Decimal(reference_quantity["value"])
            source = "reference"
        canonical_value, canonical_unit = _canonical(value, unit)
        result["expected"] = {
            "value": _decimal_string(value), "unit": unit,
            "canonical_value": canonical_value, "canonical_unit": canonical_unit,
            "source": source,
        }

        if re.search(r"[0-9](?:[.,][0-9]+)?[eE][+-]?[0-9]|[0-9]\s*/\s*[0-9]", normalize_text(generated_answer)):
            return finish("unsupported", "scientific_notation_or_fraction_requires_manual_review")
        quantities = [q for q in candidates if q["role"] == "quantity"]
        if not quantities:
            return finish("missing_value", "no_requested_quantity_detected", False)
        if any(q["format_status"] == "ambiguous" for q in quantities):
            return finish("ambiguous_format", "generated_format_requires_manual_review")
        # Distinct bare and unit-bearing quantities also conflict: no unit is
        # imputed to a bare number, and no expected-match candidate is selected.
        distinct = {(q["canonical_unit"] or q["unit"],
                     q["canonical_value"] or q["value"]) for q in quantities}
        if len(distinct) > 1:
            return finish("conflicting_values", "multiple_distinct_quantities_require_manual_review")
        quantity = quantities[0]
        if quantity["unit"] is None:
            return finish("missing_unit", "generated_quantity_has_no_explicit_unit", False)
        if quantity["canonical_unit"] != canonical_unit:
            return finish("incorrect_unit", "generated_unit_is_incompatible_with_expected_unit", False)
        if Decimal(quantity["canonical_value"]) != Decimal(canonical_value):
            return finish("incorrect_value", "canonical_numerical_values_differ", False)
        return finish("correct", "same_numerical_value_and_compatible_unit_only", True)
    except (TypeError, ValueError, InvalidOperation) as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        return finish("evaluation_error", "invalid_evaluation_input_or_metadata")
