
"""Generate Khmer answers from retrieved passages using a local Ollama model."""

import argparse
import json
import re
import unicodedata
from time import perf_counter
from urllib.request import Request, urlopen

from retrieve import BACKENDS, ROOT, rank, read_jsonl
from config import OLLAMA_BASE_URL
from context_filter import filter_passages
from question_intent import detect_intent
from numeric_grounding import validate_percentage_association
from document_scope import monetary_year_filter
from monetary_extraction import extract_strategy_budget


ABSTAIN = "រកមិនឃើញភស្តុតាងគ្រប់គ្រាន់ក្នុងឯកសារដើម្បីឆ្លើយសំណួរនេះទេ។"


def normalize(text):
    return re.sub(
        r"[\s\u200b\u200c\u200d\ufeff។.!?]",
        "",
        unicodedata.normalize("NFC", text),
    )


def echoes_question(answer, question):
    normalized = normalize(answer)
    return len(normalized) >= 3 and normalized in normalize(question)


KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

NUMBER_RE = re.compile(
    r"[0-9]{1,3}(?:[ ,.\u00a0\u202f][0-9]{3})+(?![0-9])(?:[,.][0-9]+)?|[0-9]+(?:[,.][0-9]+)?"
)

NUMERIC_CUES = ("ប៉ុន្មាន", "ចំនួន", "ភាគរយ")

NUMERIC_RETRY = (
    "Check whether the cited passage directly states the requested quantity and unit. If not, set answerable to false. Otherwise, "
    "Answer with that number and cite the passage that states it."
)

UNSUPPORTED_RETRY = (
    "The previous answer used a number that does not appear in the passages. "
    "Answer again using only numbers copied exactly from the passages, or set answerable to false."
)

RANGE_RETRY = (
    "The question asks for a range. Include both the starting and ending values from the passage."
)


def numeric_tokens(text, percentages=False):
    """Parse Khmer grouping and decimal separators without losing decimal places."""
    text = unicodedata.normalize("NFC", text).translate(KHMER_DIGITS).replace("\u200b", "")

    for match in NUMBER_RE.finditer(text):
        if percentages and not re.match(r"\s*(?:ភាគរយ|%)", text[match.end():]):
            continue

        token = re.sub(r"\s", "", match.group())

        # The corpus uses three-digit groups for thousands and shorter decimal fractions.
        token = re.sub(r"[,.](?=[0-9]{3}(?:[,.]|$))", "", token)

        yield token.replace(",", ".")


def numbers(text):
    return set(numeric_tokens(text))


def asks_for_range(question):
    return bool(
        re.search(r"ពី\s*ប៉ុន្មាន.*(?:មក|ទៅ|ដល់).*ប៉ុន្មាន", question)
    )


def asks_for_number(question):
    return any(cue in question for cue in NUMERIC_CUES)


def build_prompt(question, evidence, instruction=""):
    # Keep the monetary format contract even when a retry replaces instruction.
    monetary_instruction = (
        MONETARY_RETRY if _monetary_requirements(question)
        and MONETARY_RETRY not in (instruction or "") else ""
    )
    return (
        "Answer the Khmer question using only the facts stated in the passages. "
        "Return JSON with keys answer, citations, and answerable. "
        "Write the answer as one complete Khmer sentence that directly answers the question, "
        "ending with the Khmer full stop ។ Do not simply repeat the question. "
        "For questions that ask for a number, count, percentage, date, or range, copy every relevant "
        "number exactly from the passages. Do not round, reorder, or invent digits. "
        "For a range, include both the starting and ending values and their years if stated. "
        "A passage that states the requested count is sufficient evidence; do not set answerable to "
        "false when the requested number appears in a passage. "
        "If the question asks for an explanation or definition and the passages only name the topic, "
        "or if the passages cannot answer the question, set answerable to false, return an empty answer, "
        "and return empty citations. "
        "Citations must be a list of passage IDs that directly support the answer. "
        + (instruction + " " if instruction else "")
        + (monetary_instruction + " " if monetary_instruction else "")
        + "\n"
        + json.dumps(
            {
                "question": question,
                "passages": {
                    key: value["text"]
                    for key, value in evidence.items()
                },
            },
            ensure_ascii=False,
        )
    )


def ask_model(model, question, evidence, instruction="", *, _record=None):
    request = Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": build_prompt(question, evidence, instruction),
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 512,
                },
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urlopen(request, timeout=180) as response:
        payload = json.load(response)

    if _record is not None:
        _record("model_response", raw_response=(
            payload.get("response") if isinstance(payload, dict) else None
        ))

    try:
        return json.loads(payload["response"])
    except (KeyError, json.JSONDecodeError) as error:
        if _record is not None:
            _record(
                "exception", operation="model_response_decode",
                exception_type=type(error).__name__, message=str(error),
                handled=True,
            )
        return None


def ask_text(model, prompt):
    request = Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 256,
                },
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urlopen(request, timeout=180) as response:
        payload = json.load(response)

    return payload.get("response", "").strip()


def extract_answer(model, question, passages):
    prompt = (
        "Copy the shortest complete Khmer sentence from the passages that contains the answer "
        "to the question. Return only that sentence, exactly as written, with no JSON and no extra text.\n"
        + json.dumps(
            {
                "question": question,
                "passages": {
                    passage["passage_id"]: passage["text"]
                    for passage in passages
                },
            },
            ensure_ascii=False,
        )
    )

    quote = ask_text(model, prompt).strip().strip('"“”«»')

    if (
        not quote
        or not re.search(r"[\u1780-\u17B3]", quote)
        or not numbers(quote)
        or echoes_question(quote, question)
    ):
        return None

    for passage in passages:
        for candidate in (quote, quote.rstrip("។.!?。 \n")):
            position = passage["text"].find(candidate)

            if not candidate or position == -1:
                continue

            start = max(
                passage["text"].rfind("។", 0, position),
                passage["text"].rfind("\n", 0, position),
            )

            end = passage["text"].find(
                "។",
                position + len(candidate),
            )

            if end != -1:
                sentence = passage["text"][start + 1:end + 1].strip()

                if len(sentence) <= 500 and not echoes_question(sentence, question):
                    return sentence, [passage]

            return candidate, [passage]

    return None


def _response_rejection(result, evidence, question):
    """Explain parser rejection without changing the public parse return type."""
    if not isinstance(result, dict):
        return "response_not_object"
    if result.get("answerable") is False:
        return "model_unanswerable"
    if "answerable" not in result:
        return "missing_answerable"
    if result["answerable"] is not True:
        return "answerable_not_boolean_true"

    answer = result.get("answer")
    citations = result.get("citations")

    if not isinstance(answer, str) or not answer.strip():
        return "invalid_answer"
    if not isinstance(citations, list) or not citations:
        return "invalid_citations"
    if any(not isinstance(key, str) or key not in evidence for key in citations):
        return "unknown_or_invalid_citation_id"

    answer = answer.strip()

    percentage_only = (
        ("ភាគរយ" in question or "%" in question)
        and re.fullmatch(
            r"[០-៩0-9]+(?:[.,][០-៩0-9]+)?\s*%\s*[។.]?",
            answer
        )
    )

    if not re.search(r"[\u1780-\u17B3]", answer) and not percentage_only:
        return "answer_not_khmer"
    if echoes_question(answer, question):
        return "question_echo"
    return None


def parse_result(result, evidence, question):
    if _response_rejection(result, evidence, question):
        return None

    return result["answer"].strip(), [
        evidence[key]
        for key in dict.fromkeys(result["citations"])
    ]


MONEY_UNITS = {
    "ដុល្លារ": r"ដុល្លារ|USD|\$",
    "រៀល": r"រៀល|KHR|៛",
}

MONETARY_INITIAL = (
    "For this single-value monetary question, return only the supported monetary "
    "amount with its correct currency and magnitude unit. Do not unnecessarily "
    "repeat document-period years, strategy identifiers, question wording or "
    "interrogative words. Abstain if the evidence is insufficient."
)
MONETARY_RETRY = (
    "For monetary answers, explicitly state the requested currency and any "
    "explicitly requested magnitude unit beside the supported amount, using "
    "units stated in the cited evidence. Never infer missing units or convert "
    "currencies or scales. Preserve every requested value and relationship "
    "for range or multiple-value questions."
)
_MONETARY_UNIT = re.compile(
    r"(?<![a-z])(?:(?P<scale>លាន\s*លាន|ពាន់\s*លាន|ប៊ីលាន|ពាន់|លាន|"
    r"trillions?|billions?|millions?|thousands?)\s*)?"
    r"(?P<currency>រៀល|៛|ដុល្លារ|\$|khr|riels?|usd|(?:us\s*)?dollars?)(?![a-z])"
)
_SCALE_NAMES = {"ពាន់": "thousand", "លាន": "million", "ពាន់លាន": "billion",
                "ប៊ីលាន": "billion", "លានលាន": "trillion"}
MONETARY_FORMAT_RETRIES = {
    "missing_monetary_currency": "The monetary amount lacks an explicit requested currency beside it. " + MONETARY_RETRY,
    "mismatched_monetary_currency": "The monetary answer uses an incorrect or unexpected currency. " + MONETARY_RETRY,
    "missing_monetary_magnitude": "The monetary amount lacks its explicitly requested magnitude unit. " + MONETARY_RETRY,
    "mismatched_monetary_magnitude": "The monetary answer uses an incorrect magnitude unit. " + MONETARY_RETRY,
}


def _monetary_text(text):
    text = unicodedata.normalize("NFKC", text).translate(KHMER_DIGITS).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text))


def _monetary_units(text, *, amounts_only=False):
    text = _monetary_text(text)
    amounts = list(NUMBER_RE.finditer(text)) if amounts_only else []
    units = set()
    for match in _MONETARY_UNIT.finditer(text):
        if amounts_only and not any(
            (n.end() <= match.start() and re.fullmatch(r"\s*[(\[]?\s*", text[n.end():match.start()]))
            or (match.end() <= n.start() and re.fullmatch(r"[\s()\[\]:៖=]*", text[match.end():n.start()]))
            for n in amounts
        ):
            continue
        currency = match["currency"]
        currency = "KHR" if currency in {"រៀល", "៛", "khr", "riel", "riels"} else "USD"
        scale = re.sub(r"\s", "", match["scale"] or "")
        scale = _SCALE_NAMES.get(scale, scale.rstrip("s")) or None
        units.add((currency, scale))
    return units


def _monetary_requirements(question):
    return _monetary_units(question) if asks_for_number(question) else set()


def _monetary_format_issue(question, answer):
    """Format only: no conversion, scale arithmetic or strategy entailment."""
    required = _monetary_requirements(question)
    if not required:
        return None
    stated = _monetary_units(answer)
    actual = _monetary_units(answer, amounts_only=True)
    currencies = {currency for currency, _ in required}
    if {currency for currency, _ in stated} - currencies:
        return MONETARY_FORMAT_RETRIES["mismatched_monetary_currency"]
    if currencies - {currency for currency, _ in actual}:
        return MONETARY_FORMAT_RETRIES["missing_monetary_currency"]
    for currency, scale in required:
        if scale is None:
            continue
        scales = {unit for cur, unit in actual if cur == currency}
        if scales - {None, scale}:
            return MONETARY_FORMAT_RETRIES["mismatched_monetary_magnitude"]
        if scale not in scales or None in scales:
            return MONETARY_FORMAT_RETRIES["missing_monetary_magnitude"]
    return None


def _numeric_rejection_reason(issue):
    for reason, instruction in MONETARY_FORMAT_RETRIES.items():
        if issue == instruction:
            return reason
    return {UNSUPPORTED_RETRY: "unsupported_numerical_value", NUMERIC_RETRY: "missing_requested_number",
            RANGE_RETRY: "incomplete_range"}.get(issue)


def matching_money_passages(question, passages):
    """Require explicit currency and document-aware passage year constraints."""

    units = [
        pattern
        for pattern in MONEY_UNITS.values()
        if re.search(pattern, question, re.I)
    ]

    if not units or not asks_for_number(question):
        return passages

    years = re.findall(
        r"ឆ្នាំ(?:សិក្សា)?\s*([0-9]{4})",
        question.translate(KHMER_DIGITS),
    )
    matches_years = monetary_year_filter(question, years)

    return [
        passage
        for passage in passages
        if all(
            re.search(pattern, passage["text"], re.I)
            for pattern in units
        )
        and matches_years(passage, numbers(passage["text"]))
    ]


def direct_headcount(question, passages):
    """Copy a unique source sentence when the question fills a single count slot."""

    parts = (
        normalize(question)
        .removeprefix("តើ")
        .split("ប៉ុន្មាននាក់")
    )

    if len(parts) != 2 or min(map(len, parts)) < 6 or numbers(question):
        return None

    subject, action = parts

    pattern = re.compile(
        re.escape(subject)
        + r"(?:ជាង|ប្រមាណ|ចំនួន)?[០-៩0-9,]+នាក់"
    )

    matches = []

    for passage in passages:
        context = normalize(passage["text"])

        for sentence in re.findall(r"[^។\n]+។", passage["text"]):
            text = normalize(sentence)
            match = pattern.match(text)

            if not match:
                continue

            predicate = text[match.end():].removesuffix("នេះ")

            if len(predicate) >= 6 and action.startswith(predicate):
                detail = action[len(predicate):]

                if detail in context:
                    matches.append((sentence.strip(), [passage]))

    return matches[0] if len(matches) == 1 else None


def numeric_issue(question, answer, citations):
    texts = [source["text"] for source in citations]
    values = numbers(answer)

    if values - set().union(*(numbers(text) for text in texts)):
        return UNSUPPORTED_RETRY

    if not asks_for_number(question):
        return None

    if not values or "ប៉ុន្មាន" in answer:
        return NUMERIC_RETRY

    if "ភាគរយ" in question or "%" in question:
        rates = list(
            numeric_tokens(answer, percentages=True)
        )

        if asks_for_range(question) and len(rates) < 2:
            return RANGE_RETRY

        if not rates or not any(
            rates == source[i:i + len(rates)]
            for text in texts
            for source in [
                list(numeric_tokens(text, percentages=True))
            ]
            for i in range(len(source))
        ):
            return UNSUPPORTED_RETRY

    elif asks_for_range(question) and len(values) < 2:
        return RANGE_RETRY

    return _monetary_format_issue(question, answer)


def percentage_sentence(question, passages):
    """Use a unique source sentence when the question names its subject verbatim."""

    if "ប៉ុន្មានភាគរយ" not in question:
        return None

    prefix = (
        normalize(question)
        .removeprefix("តើ")
        .split("ប៉ុន្មានភាគរយ")[0]
    )

    subject = prefix.split("បាន")[0]

    if len(subject) < 10:
        return None

    matches = []

    for passage in passages:
        for sentence in re.findall(r"[^។\n]+។", passage["text"]):

            if (
                not normalize(sentence).startswith(subject)
                or not numbers(question) <= numbers(sentence)
            ):
                continue

            if len(
                list(numeric_tokens(sentence, percentages=True))
            ) != (2 if asks_for_range(question) else 1):
                continue

            if not asks_for_range(question):
                tail = normalize(question).split("ប៉ុន្មានភាគរយ")[-1].removeprefix("ដែល")

                if not tail or tail not in normalize(sentence):
                    continue

            elif any(
                word in question and word not in sentence
                for word in ("កើន", "ថយ")
            ):
                continue

            matches.append((sentence.strip(), [passage]))

    return matches[0] if len(matches) == 1 else None



def subject_headcount(question, passages):
    """Extract a unique headcount with matching subject and action."""
    q = normalize(question).removeprefix("តើ")

    parts = q.split("ចំនួនប៉ុន្មាននាក់")

    if len(parts) != 2 or numbers(question):
        return None

    subject, action = parts

    if len(subject) < 6 or len(action) < 6:
        return None

    action = action.removeprefix("ត្រូវបាន")

    # Match the requested subject, quantity and action.
    pattern = re.compile(
        re.escape(subject)
        + r"ចំនួន([០-៩0-9,]+នាក់)"
        + re.escape(action)
    )

    # Also support active-voice source statements.
    active_pattern = None

    if action.startswith("បញ្ចូល"):
        destination = action.removeprefix("បញ្ចូល")

        if destination:
            active_pattern = re.compile(
                r"បញ្ចូល"
                + re.escape(subject)
                + r"ចំនួន([០-៩0-9,]+នាក់)"
                + r"(?:ចូល)?"
                + re.escape(destination)
            )

    matches = []

    for passage in passages:
        for sentence in re.split(r"[។\n]+", passage["text"]):
            context = normalize(sentence)

            # Avoid direct extraction from negative statements.
            negation_markers = (
                "មិន",
                "ពុំ",
                "អត់",
                "គ្មាន",
            )

            if any(marker in context for marker in negation_markers):
                continue

            found = list(pattern.findall(context))

            if active_pattern:
                found.extend(active_pattern.findall(context))

            for quantity in found:
                matches.append((quantity + "។", [passage]))

    if len(matches) != 1:
        return None

    return matches[0]



NUMERIC_FOCUSED_RETRY = (
    "For a numerical question, return only the requested "
    "quantity with its correct unit when sufficient. "
    "Do not repeat the question or its interrogative words. "
    "Do not change the population, year, category, "
    "or meaning stated in the evidence. "
    "Use the passage that directly supports the answer. "
    "If there is no sufficient evidence, abstain."
)


def generate(model, question, passages, enhanced=False, *, diagnostics=None):
    """Return (answer, sources); optionally append JSON-safe events to a list.

    Diagnostics are disabled when None. An explicitly supplied list (including
    an empty list) receives in-memory snapshots only; nothing is logged or saved.
    Events may contain source text and raw model output. Callers control storage.
    Latency is total wall time in seconds, including filtering and validation.
    Each event has an event name, a 1-based attempt (or None), and a route.
    Validation statuses are passed, failed, skipped, or not_applicable.
    """
    if diagnostics is not None and not isinstance(diagnostics, list):
        raise TypeError("diagnostics must be a list or None")

    started = perf_counter() if diagnostics is not None else None
    attempt = 0
    route = None
    status = "error"
    abstention_reason = None
    last_rejection = None
    operation = "initialization"

    def record(event, **fields):
        if diagnostics is not None:
            # Snapshot only selected fields, never arbitrary passage metadata.
            diagnostics.append(json.loads(json.dumps(
                {"event": event, "attempt": attempt or None,
                 "route": route, **fields},
                ensure_ascii=False, default=str,
            )))

    def complete(result, final_status, reason=None):
        nonlocal status, abstention_reason
        status = final_status
        abstention_reason = reason
        return result

    def validation_issue(answer, sources):
        issue = numeric_issue(question, answer, sources)
        record(
            "standard_numerical_validation",
            status="failed" if issue else "passed", reason=issue,
            rejection_reason=_numeric_rejection_reason(issue),
        )

        if issue:
            record("enhanced_grounding_validation", status="skipped",
                   reason="standard_validation_failed")
            return issue

        if enhanced:
            supported = validate_percentage_association(
                question, answer, sources
            )
            record(
                "enhanced_grounding_validation",
                status=("not_applicable" if supported is None else
                        "passed" if supported else "failed"),
                result=supported,
                reason="outside_supported_scope" if supported is None else None,
            )

            if supported is False:
                return (
                    "The answer has an incorrect or incomplete "
                    "attribute-value association. Match every "
                    "requested attribute with its own percentage "
                    "and year. Abstain if evidence is insufficient."
                )
        else:
            record("enhanced_grounding_validation", status="skipped",
                   reason="enhanced_disabled")

        return None

    try:
        if diagnostics is not None:
            record(
                "generation_started", question_intent=detect_intent(question),
                original_passage_ids=[p.get("passage_id") for p in passages],
                enhanced=enhanced,
            )

        operation = "evidence_selection"
        passages = matching_money_passages(question, passages)
        if diagnostics is not None:
            record("evidence_selected",
                   passage_ids=[p.get("passage_id") for p in passages])

        if not passages:
            return complete((ABSTAIN, []), "abstained", "no_matching_evidence")

        operation = "direct_extraction"
        direct = None
        for extractor_name, extractor in (
            ("subject_headcount", subject_headcount),
            ("direct_headcount", direct_headcount),
            ("percentage_sentence", percentage_sentence),
            ("extract_strategy_budget", extract_strategy_budget),
        ):
            direct = extractor(question, passages)
            if direct:
                route = extractor_name
                break
        if diagnostics is not None:
            record(
                "direct_extraction", status="candidate" if direct else "not_applicable",
                answer=direct[0] if direct else None,
                passage_ids=[p.get("passage_id") for p in direct[1]] if direct else [],
            )

        operation = "direct_validation"
        if direct and not validation_issue(*direct):
            record("context_filtered", status="skipped", reason="direct_extraction")
            return complete(direct, "success")

        route = "model"
        operation = "context_filtering"
        # Improvement 1: Short citation mapping.
        # Give the LLM simple temporary IDs such as P1, P2, P3.
        # The original passage objects and document metadata remain unchanged.
        preserve_monetary_context = asks_for_number(question) and any(
            re.search(pattern, question, re.I)
            for pattern in MONEY_UNITS.values()
        )
        # Keep full eligible monetary evidence together: heading similarity can
        # otherwise discard the strategy, quantity and unit needed for grounding.
        filtered_passages = (
            passages if preserve_monetary_context
            else filter_passages(question, passages)
        )

        evidence = {
            f"P{i}": passage
            for i, passage in enumerate(passages, start=1)
        }

        filtered_evidence = {
            f"P{i}": passage
            for i, passage in enumerate(filtered_passages, start=1)
        }
        if diagnostics is not None:
            record("context_filtered", status="applied",
                   policy="preserve_full_monetary" if preserve_monetary_context else "similarity_filter",
                   passages=[
                {"citation_id": key, "passage_id": p.get("passage_id"),
                 "text": p["text"]}
                for key, p in filtered_evidence.items()
            ])

        numeric = (
            asks_for_number(question)
            and any(numbers(p["text"]) for p in passages)
        )

        instruction = ""

        intent = detect_intent(question) if enhanced else None
        monetary = _monetary_requirements(question)

        if enhanced and intent == "multiple_values":
            instruction = (
                "Return all requested values with their corresponding "
                "attribute labels and correct units. Do not omit or "
                "exchange values between attributes. If any requested "
                "value lacks evidence, abstain."
            )

        elif (len({currency for currency, _ in monetary}) == 1
              and len({scale for _, scale in monetary if scale is not None}) <= 1
              and detect_intent(question) == "single_value"):
            instruction = MONETARY_INITIAL

        elif (
            ("ភាគរយ" in question or "%" in question)
            and not asks_for_range(question)
        ):
            instruction = (
                "For a single percentage question, return only "
                "the requested percentage with its unit. "
                "Do not repeat the question. "
                "Match the exact population and year. "
                "Abstain if the evidence is insufficient."
            )

        for _ in range(2):
            attempt = _ + 1
            record("attempt_started", instruction=instruction,
                   monetary_format_instruction=MONETARY_RETRY if monetary else None)
            operation = "model_generation"
            if diagnostics is None:
                response = ask_model(model, question, filtered_evidence, instruction)
            else:
                response = ask_model(
                    model, question, filtered_evidence, instruction, _record=record,
                )
            operation = "response_parsing"
            parsed = parse_result(response, evidence, question)
            parse_rejection = _response_rejection(response, evidence, question) if not parsed else None
            if diagnostics is not None:
                record(
                    "response_parsed", decoded_response=response,
                    parsed_response={"answer": parsed[0], "passage_ids": [
                        p.get("passage_id") for p in parsed[1]
                    ]} if parsed else None,
                    parsed_citation_ids=(response.get("citations")
                                         if isinstance(response, dict) else None),
                    status="passed" if parsed else "failed",
                    rejection_reason=parse_rejection,
                )

            if not parsed:
                last_rejection = parse_rejection or "invalid_response"
                for event in ("standard_numerical_validation", "enhanced_grounding_validation"):
                    record(event, status="skipped", reason="response_not_parsed")

            if parsed:
                operation = "answer_validation"
                instruction = validation_issue(*parsed)

                if not instruction:
                    return complete(parsed, "success")

                last_rejection = instruction
                if numeric:
                    instruction += " " + NUMERIC_FOCUSED_RETRY

            elif numeric:
                instruction = NUMERIC_RETRY
            else:
                record("attempt_rejected", reason=last_rejection)
                break

            if enhanced and intent == "multiple_values":
                instruction += (
                    " Include every requested value with its "
                    "corresponding attribute label."
                )
            record("attempt_rejected", reason=last_rejection)
            if attempt < 2:
                record("retry", reason=last_rejection, next_attempt=attempt + 1,
                       instruction=instruction)

        # Do not accept an extracted numerical sentence solely
        # because its numbers appear in the retrieved passages.
        # Evidence must directly support the requested information.
        return complete((ABSTAIN, []), "abstained", last_rejection)
    except Exception as error:
        record("exception", operation=operation,
               exception_type=type(error).__name__, message=str(error), handled=False)
        raise
    finally:
        if diagnostics is not None:
            record("generation_finished", status=status,
                   abstention_reason=abstention_reason,
                   attempts=attempt, last_rejection=last_rejection,
                   latency_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    inputs = parser.add_mutually_exclusive_group()

    inputs.add_argument(
        "--question",
        help="Answer one Khmer question.",
    )

    inputs.add_argument(
        "--pilot",
        action="store_true",
        help="Run all five pilot questions.",
    )

    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="lexical",
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
    )

    args = parser.parse_args()
    question = args.question

    if not args.pilot and question is None:
        question = input("Khmer question: ")

    if not args.pilot and not question.strip():
        parser.error("Enter a nonblank Khmer question.")

    questions = (
        [
            item["question"]
            for item in read_jsonl(ROOT / "evaluation/questions.jsonl")
        ]
        if args.pilot
        else [question]
    )

    passages = read_jsonl(ROOT / "data/pilot/passages.jsonl")

    try:
        rankings = rank(passages, questions, args.backend)

        for question, results in zip(questions, rankings):
            answer, sources = generate(
                args.model,
                question,
                [passage for passage, _ in results[:3]],
            )

            print(f"\n{question}\n{answer}", flush=True)

            for passage in sources:
                print(
                    f"- {passage['document_title']}, "
                    f"PDF page {passage['pdf_page']}"
                )

                print(
                    f"  {passage['text']}\n"
                    f"  {passage['source_url']}"
                )

    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(
            1,
            f"Could not generate a pilot answer: {error}\n",
        )


if __name__ == "__main__":
    main()
