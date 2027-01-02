"""Conservative extraction of explicitly labelled estimated strategy budgets.

extract_strategy_budget(question, passages) -> (answer, original_sources) | None.
Supported questions have existing single-value numerical intent, one explicit
strategy ID, an estimated/planned-budget label and a unique registered document.
Registry identity/period resolution is reused from document_scope. Passage ID
metadata alone, title alone, unknown versions or temporal fallback are not proof.

Supported rows, inside an explicit 'Strategy N:' / 'យុទ្ធសាស្ត្រ N៖' section:
  Estimated budget (million KHR): <amount>.
  ថវិកាគ្រោង៖ <amount> លានរៀល។
The label must start the section or follow a terminated sentence. Section, strategy and total
boundaries prevent borrowing a subsequent row. A matching section must contain
exactly one budget label; uncertain/negative/conditional wording rejects it.
Line wrapping is allowed within the label/unit/amount expression. A quantity
ends at the evidence/section boundary or explicit punctuation with a safe tail,
never merely at a newline. Numeric, range or monetary continuations reject it
even after punctuation; clearly separate total/section rows stay outside it.

Amounts are unsigned integers, comma/space thousands, one/two-place decimals,
or Khmer-digit dot thousands (the documented Khmer budget-table convention).
Arabic single-dot three-place numbers, malformed/mixed grouping, signs,
ranges, approximations and scientific notation are outside this grammar.
The ORIGINAL quantity token and explicit unit spelling are copied unchanged;
no numeric interpretation, conversion or unit inference is performed. Different
quantity spellings conflict except Khmer/Arabic digit and grouping-space forms.
Equivalent values needing arithmetic/locale interpretation are not reconciled.

Only existing KHR/USD unit expressions are supported. Extraction proves a narrow
source association, not final verified accuracy. generate() must still validate
the candidate and the downstream pipeline must still run final verification.
"""

import re
import unicodedata

from document_scope import _load_registry, _normalize, _scope
from question_intent import detect_intent


_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_STRATEGY = re.compile(r"(?:យុទ្ធសាស្ត្រ\s*(?:ទី\s*)?|(?<![a-z])strategy\s*(?:no\.?\s*)?)([0-9]+)(?![0-9]|[.,/\-]\s*[0-9])")
_LABEL = re.compile(r"ថវិកា\s*គ្រោង|(?<![a-z])(?:estimated|planned)\s+budget(?![a-z])")
_BOUNDARY = re.compile(
    r"សរុប|ជំពូក|ផ្នែក|មាត្រា|កំណែទម្រង់|"
    r"\b(?:overall\s+(?:budget\s+)?total|grand\s+total|total|chapter|section|article|appendix)\b"
)
_UNSAFE = re.compile(
    r"មិន|ពុំ|អត់|គ្មាន|ប្រសិន|បើ|អាច|នឹង|សន្មត|ប្រហែល|លើកលែង|ឬ|"
    r"ឧទាហរណ៍|ឧបមា|លុបចោល|បដិសេធ|"
    r"\b(?:not|without|negative|unless|if|would|could|might|may|or|"
    r"hypothetical|conditional|example|illustrati\w*|cancelled|canceled|rejected|"
    r"assum\w*|approximately|about|at\s+(?:least|most)|up\s+to)\b|"
    r"\bno\b(?!\.?\s*[0-9])"
)
_QUANTITY = re.compile(r"[0-9]+(?:[.,]+[0-9]+|[ \u00a0\u202f][0-9]{3}(?![0-9]))*")
_ROW_CONTINUATION = re.compile(
    r"^(?:[0-9+\-−–—‐‑‒/,.~≈<>=]|ពាន់|លាន|ប៊ីលាន|"
    r"(?:thousands?|millions?|billions?|trillions?|alternate|alternative|alternatively|"
    r"amount|currency|magnitude|scale|range|units?)\b|e[+\-]?[0-9])"
)
_RANGE_CONTINUATION = re.compile(
    r"^(?:ដល់|ទៅ|រហូត(?:ដល់)?|ជំនួស|ឬ|រឺ|(?:to|through|until|and|or)\b)"
    r"\s*(?:[:៖]\s*)?(?:$|[0-9+\-−–—(\[])"
)


def _view(text):
    """Normalize syntax while retaining offsets back to original source tokens."""
    chars, offsets = [], []
    for offset, char in enumerate(text):
        if char in "\u200b\u200c\u200d\ufeff":
            continue
        for normalized in unicodedata.normalize("NFKC", char).translate(_DIGITS).casefold():
            chars.append(normalized)
            offsets.append(offset)
    return "".join(chars), offsets


def _supported_quantity(raw):
    token = raw.translate(_DIGITS).replace("\u200b", "")
    if re.fullmatch(r"[0-9]+", token):
        return True
    if re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?", token):
        return True
    if re.fullmatch(r"[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+(?:\.[0-9]{1,2})?", token):
        return True
    if re.fullmatch(r"[0-9]+[.,][0-9]{1,2}", token):
        return True
    return bool(re.search(r"[០-៩]", raw) and re.fullmatch(r"[1-9][0-9]{0,2}(?:\.[0-9]{3})+", token))


def _original(text, offsets, start, end):
    return text[offsets[start]:offsets[end - 1] + 1]


def _complete_row_tail(tail, unit_pattern):
    """Require a complete scalar, including evidence after punctuation/linewraps."""
    if not tail.strip():
        return True  # End of evidence/selected section, not a newline delimiter.
    terminator = re.match(r"\s*(?:[។;]|\.(?=\s|$))", tail)
    if terminator is None:
        return False
    rest = tail[terminator.end():]
    # A clearly labelled new total/section is independent. Inspect anything
    # before it so a numeric continuation cannot hide behind that boundary.
    for boundary in _BOUNDARY.finditer(rest):
        before = rest[:boundary.start()]
        if ((not before.strip() or re.search(r"(?:[។.;]\s*|\n\s*)$", before))
                and re.match(r"\s*(?:[0-9]+\s*)?(?:\([^\n)]*\)\s*)?[:៖]", rest[boundary.end():])):
            rest = before
            break
    if unit_pattern.search(rest):
        return False
    for clause in re.split(r"[។;\r\n]|\.(?![0-9])", rest):
        clause = clause.lstrip(" \t([{\"'“«")
        if _ROW_CONTINUATION.match(clause) or _RANGE_CONTINUATION.match(clause):
            return False
    return True


def _row(body, original, offsets, start, unit_pattern, units):
    """Parse a complete row, never a convenient numerical substring."""
    labels = list(_LABEL.finditer(body))
    if len(labels) != 1 or _UNSAFE.search(body):
        return None
    label = labels[0]
    prefix = body[:label.start()]
    if re.search(r"[:៖]", prefix) or (prefix.strip() and not re.search(r"[។.;]\s*$", prefix)):
        return None
    position = label.end()
    position += len(body[position:]) - len(body[position:].lstrip())
    unit = None
    if position < len(body) and body[position] == "(":
        position += 1
        position += len(body[position:]) - len(body[position:].lstrip())
        unit = unit_pattern.match(body, position)
        if unit is None:
            return None
        closing = re.match(r"\s*\)\s*[:៖]\s*", body[unit.end():])
        if closing is None:
            return None
        position = unit.end() + closing.end()
    else:
        delimiter = re.match(r"[:៖]\s*", body[position:])
        if delimiter is None:
            return None
        position += delimiter.end()
    quantity = _QUANTITY.match(body, position)
    if quantity is None:
        return None
    raw_quantity = _original(original, offsets, start + quantity.start(), start + quantity.end())
    if not _supported_quantity(raw_quantity):
        return None
    end = quantity.end()
    if unit is None:
        end += len(body[end:]) - len(body[end:].lstrip())
        unit = unit_pattern.match(body, end)
        if unit is None:
            return None
        end = unit.end()
    # A completed budget row must end here, not continue as a range, list,
    # exponent, alternate quantity or unrecognized unit expression.
    if not _complete_row_tail(body[end:], unit_pattern):
        return None
    parsed_units = units(unit.group())
    if len(parsed_units) != 1:
        return None
    raw_unit = _original(original, offsets, start + unit.start(), start + unit.end())
    return raw_quantity, raw_unit, next(iter(parsed_units))


def extract_strategy_budget(question, passages):
    """Return a grounded candidate or None; never infer identity/units/values."""
    # Deferred reuse avoids the module-import cycle when answer imports this
    # extractor, and keeps eligibility and currency/scale vocabulary authoritative.
    from answer import matching_money_passages, _monetary_requirements, _monetary_units, _MONETARY_UNIT

    normalized = _normalize(question)
    strategies = list(_STRATEGY.finditer(normalized))
    requested = _monetary_requirements(question)
    if (detect_intent(question) != "single_value" or not _LABEL.search(normalized)
            or len(strategies) != 1 or not requested or _UNSAFE.search(normalized)):
        return None
    if re.match(r"\s*(?:និង|and|[-/,])\s*[0-9]", normalized[strategies[0].end():]):
        return None
    currencies = {currency for currency, _ in requested}
    scales = {scale for _, scale in requested if scale is not None}
    if len(currencies) != 1 or len(scales) > 1 or int(strategies[0][1]) < 1:
        return None
    registry = _load_registry()
    identities, periods = _scope(normalized, registry)
    if len(identities) != 1:
        return None
    identity = next(iter(identities))
    period = registry[identity]["period"]
    if period is None or any(doc != identity or dates != period for doc, dates, _, _ in periods):
        return None
    strategy = int(strategies[0][1])
    passages = matching_money_passages(question, passages)
    candidates = []
    for passage in passages:
        title = passage.get("document_title")
        if passage.get("document_id") != identity or not isinstance(title, str):
            return None
        title_ids, title_periods = _scope(_normalize(title), registry)
        if title_ids != {identity} or not title_periods or any(doc != identity or dates != period for doc, dates, _, _ in title_periods):
            return None
        text = passage["text"]
        view, offsets = _view(text)
        sections = list(_STRATEGY.finditer(view))
        if sections and _UNSAFE.search(view[:sections[0].start()]):
            return None
        for index, heading in enumerate(sections):
            if int(heading[1]) != strategy:
                continue
            if heading.start() and not re.search(r"(?:\n|[។.;])\s*$", view[:heading.start()]):
                return None
            delimiter = re.match(r"\s*[:៖]\s*", view[heading.end():])
            if delimiter is None:
                return None
            start = heading.end() + delimiter.end()
            end = sections[index + 1].start() if index + 1 < len(sections) else len(view)
            boundary = _BOUNDARY.search(view, start, end)
            if boundary:
                end = boundary.start()
            elif index + 1 < len(sections):
                following = sections[index + 1]
                if not re.match(r"\s*[:៖]", view[following.end():]) or not re.search(r"(?:\n|[។.;])\s*$", view[:following.start()]):
                    return None
            row = _row(view[start:end], text, offsets, start, _MONETARY_UNIT, _monetary_units)
            if row is None:
                return None
            quantity, unit, (currency, magnitude) = row
            if currency not in currencies or (scales and magnitude not in scales):
                return None
            candidates.append((quantity, unit, currency, magnitude, passage))
    if not candidates:
        return None
    keys = {(re.sub(r"[ \u00a0\u202f\u200b]", "", q.translate(_DIGITS)), c, s) for q, _, c, s, _ in candidates}
    if len(keys) != 1:
        return None
    quantity, unit = candidates[0][:2]
    sources = []
    for *_, passage in candidates:
        if not any(passage is source for source in sources):
            sources.append(passage)
    return "ថវិកាគ្រោងមានចំនួន " + quantity + " " + unit + "។", sources
