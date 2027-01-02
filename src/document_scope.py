"""Conservative registered document identity and publication-period support.

Registry IDs and publication ranges come from data/sources.json, resolved from
this module's location. The bilingual table supplies title aliases, not IDs or
dates; aliases are enabled only for matching registered English title stems.
NFKC, Khmer digits, case, whitespace, zero-width characters and dash variants
are normalized. Generic topic names and period-only references do not identify
a document. A publication range must directly follow a full title alias,
optionally introduced by Khmer 'ឆ្នាំ' or 'publication/document period'.

Metadata can satisfy that range only for a unique registered question scope
and a passage with the matching document_id AND a recognized title with the
same registered period. Known conflicting identities/periods are rejected.
Missing/ambiguous registry or metadata retains passage-text year requirements.
Explicit Khmer/English observation years, including range endpoints and years
also appearing in the document period, remain text requirements by occurrence.
Currency checking and numerical token extraction stay in answer.py.
Retrieval scoping has its own stricter policy; monetary_year_filter is unchanged.
"""

import json
import re
import unicodedata
from pathlib import Path


REGISTRY_PATH = Path(__file__).resolve().parents[1] / "data/sources.json"
_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
_RANGE = re.compile(r"(?<![0-9])([0-9]{4})\s*-\s*([0-9]{4})(?![0-9])")
_PERIOD_AFTER = re.compile(
    r"\s*(?:ឆ្នាំ\s*|(?:publication|document)\s+period\s+)?"
    r"([0-9]{4})\s*-\s*([0-9]{4})(?![0-9])"
)
_EXPLICIT_YEARS = re.compile(
    r"(?:ឆ្នាំ(?:សិក្សា)?\s*|\b(?:year|years|in|for)\s+)"
    r"([0-9]{4})(?![0-9])(?:\s*-\s*([0-9]{4})(?![0-9]))?"
)
_KHMER_ALIASES = {
    "Education Strategic Plan": (
        "ផែនការយុទ្ធសាស្ត្រវិស័យអប់រំ", "ផែនការយុទ្ធសាស្ត្រអប់រំ",
    ),
    "Teacher Policy Action Plan": (
        "ផែនការសកម្មភាពគោលនយោបាយស្តីពីគ្រូបង្រៀន",
        "ផែនការសកម្មភាពគោលនយោបាយគ្រូបង្រៀន",
    ),
    "Action Plan on Inclusive Education": (
        "ផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន",
        "ផែនការសកម្មភាពអប់រំបរិយាបន្ន",
    ),
}


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).translate(_DIGITS).translate(_DASHES).casefold()
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _load_registry():
    """Unavailable/malformed registry disables metadata-based exemptions."""
    try:
        rows = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return {}
        aliases = {_normalize(k): v for k, v in _KHMER_ALIASES.items()}
        registry = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in registry:
                return {}
            if not isinstance(row.get("title"), str) or not row["title"].strip():
                return {}
            title = _normalize(row["title"])
            ranges = list(_RANGE.finditer(title))
            # Without one authoritative period, keep identity resolution but
            # never grant that entry a publication-period exemption.
            period = tuple(ranges[0].groups()) if len(ranges) == 1 else None
            if period and period[0] > period[1]:
                period = None
            stem = title[:ranges[0].start()].strip() if ranges else re.sub(r"\s*\(khmer\)\s*$", "", title)
            names = (stem, *aliases.get(stem, ())) if stem else ()
            patterns = []
            for name in names:
                compact = re.sub(r"\s", "", _normalize(name))
                boundary = r"(?<![a-z])" if compact and compact[0].isascii() else ""
                ending = r"(?![a-z])" if compact and compact[-1].isascii() else ""
                patterns.append(re.compile(boundary + r"\s*".join(map(re.escape, compact)) + ending))
            registry[row["id"]] = {"period": period, "patterns": patterns,
                "urls": {row[k] for k in ("url", "download_url") if isinstance(row.get(k), str)},
                "retrieval_valid": row["id"] == row["id"].strip() and all(
                    key not in row or (isinstance(row[key], str) and row[key].startswith(("https://", "http://")))
                    for key in ("url", "download_url"))}
        return registry
    except (OSError, ValueError, TypeError):
        return {}


def _scope(text, registry):
    identities, periods = set(), set()
    for identity, entry in registry.items():
        for pattern in entry["patterns"]:
            for match in pattern.finditer(text):
                identities.add(identity)
                period = _PERIOD_AFTER.match(text, match.end())
                if period:
                    periods.add((identity, period.groups(), period.start(), period.end()))
    return identities, periods


_UNCERTAIN_RETRIEVAL = re.compile(
    r"ប្រៀបធៀប|ធៀបនឹង|ខុសគ្នា|លើកលែង|ក្រៅពី|មិន|ឬ|ប្រហែល|ណាមួយ|មួយណា|"
    r"ឯកសារផ្សេង|ផែនការផ្សេង|ជំនួស|ស្រដៀង|ដូចគ្នា|ខុសពី|កុំ|"
    r"\b(?:compar\w*|versus|vs|unlike|differ\w*|similar\w*|between|exclud\w*|exclusions?|except|"
    r"without|not|outside|or|either|whether|perhaps|maybe|possibly|uncertain|ambiguous|"
    r"alternativ\w*|instead|ignor\w*|omit\w*|skip\w*|avoid\w*|never|discard\w*|disregard\w*|cannot)\b|"
    r"\b\w+n['’]t\b|"
    r"\b(?:other\s+than|rather\s+than|relative\s+to|apart\s+from|one\s+of|another\s+(?:document|plan)|"
    r"other\s+(?:document|plan)|which\s+(?:document|plan|version|edition))\b"
)
_RETRIEVAL_PERIOD_AFTER = re.compile(
    r"\s*(?:\(\s*)?(?:ឆ្នាំ\s*|(?:publication|document)\s+period\s*[:៖]?\s*)?"
    r"([0-9]{4})\s*-\s*([0-9]{4})(?![0-9])"
)
_RETRIEVAL_VERSION_AFTER = re.compile(
    r"\s*(?:\(\s*)?(?:ឆ្នាំ\s*|(?:publication|document)\s+period\s*[:៖]?\s*)?"
    r"(?:[0-9]{4}(?![0-9])|(?:version|edition|revision|draft)\b)"
)
_RETRIEVAL_VERSION_GAP = re.compile(r"(?:[\s,;:៖។()[\]]|\.(?=\s|$)|\bkhmer\b)*")


def _retrieval_versions(text, entry):
    """Inspect attached versions, including punctuated tails after a period.

    Only punctuation and the registered '(Khmer)' language annotation may
    separate version expressions. Ordinary prose/observation years end this
    attachment grammar. This does not change monetary publication exemptions.
    """
    periods, unsupported = set(), False
    for pattern in entry["patterns"]:
        for match in pattern.finditer(text):
            suffix = text[match.end():]
            while True:
                suffix = suffix[_RETRIEVAL_VERSION_GAP.match(suffix).end():]
                attached = _RETRIEVAL_PERIOD_AFTER.match(suffix)
                if attached:
                    periods.add(attached.groups())
                    suffix = suffix[attached.end():]
                    continue
                if _RETRIEVAL_VERSION_AFTER.match(suffix):
                    unsupported = True
                break
    return periods, unsupported


def scope_ranked_results(question, results):
    """Scope ranked pairs using question text and registered passage identity only.

    Resolution states (never alter the input or passage objects/scores/order):
    * registry_unavailable / unresolved_registry: retain global results when
      registry identity or the target's registered period/URLs is unreliable.
    * unscoped / uncertain / multiple_documents: retain global results for no
      explicit title, comparative/exclusionary/ambiguous references, or multiple
      registered identities (including indistinguishable registered versions).
    * version_conflict: a unique explicit title with a conflicting attached
      publication period returns EMPTY, never a different registered version.
    * resolved: retain only the target ID with a recognized matching title AND
      registered title period. Conflicting recognized URLs or malformed supplied
      URL metadata reject a passage. Missing/unknown URLs alone do not establish
      or contradict identity. No valid passage means EMPTY, without global fallback.

    Publication periods follow a title through punctuation or '(Khmer)',
    optionally introduced by 'ឆ្នាំ' / 'publication/document period'. All attached
    version tails are inspected in questions AND passage titles. An unsupported
    version expression stays uncertain/global. Observation years and generic
    topics do not identify a document. Diagnostics
    contain no benchmark/reference data and are JSON-serializable.
    """
    def finish(status, reason, retained, target=None):
        return retained, {"status": status, "target_document_id": target, "reason": reason,
                          "input_count": len(results), "retained_count": len(retained),
                          "excluded_count": len(results) - len(retained)}

    registry = _load_registry()
    if not registry:
        return finish("registry_unavailable", "missing_or_malformed_registry", results)
    text = _normalize(question)
    identities, _ = _scope(text, registry)
    if not identities:
        return finish("unscoped", "no_explicit_registered_title", results)
    if _UNCERTAIN_RETRIEVAL.search(text):
        return finish("uncertain", "comparative_exclusionary_or_ambiguous_reference", results)
    if len(identities) != 1:
        return finish("multiple_documents", "multiple_registered_identities", results)
    target = next(iter(identities))
    registered = registry[target]
    if (not registered.get("retrieval_valid", True) or registered["period"] is None or not registered["patterns"]
            or any(not url.startswith(("https://", "http://")) for url in registered["urls"])):
        return finish("unresolved_registry", "unreliable_target_registry_metadata", results)
    attached_periods, unsupported_version = _retrieval_versions(text, registered)
    if any(period != registered["period"] for period in attached_periods):
        return finish("version_conflict", "explicit_publication_period_conflicts_with_registry", [], target)
    if unsupported_version:
        return finish("uncertain", "unsupported_attached_document_version", results)

    retained = []
    for item in results:
        passage, _ = item
        if passage.get("document_id") != target:
            continue
        title = passage.get("document_title")
        if not isinstance(title, str):
            continue
        normalized_title = _normalize(title)
        title_ids, _ = _scope(normalized_title, registry)
        title_periods, unsupported_title = _retrieval_versions(normalized_title, registered)
        if (title_ids != {target} or not title_periods or unsupported_title
                or any(period != registered["period"] for period in title_periods)):
            continue
        url = passage.get("source_url")
        if url is not None and (not isinstance(url, str) or not url.startswith(("https://", "http://"))):
            continue
        url_ids = {identity for identity, entry in registry.items() if url in entry["urls"]}
        if url_ids - {target}:
            continue
        retained.append(item)
    return finish("resolved", "target_passages_retained" if retained else "no_valid_target_passages",
                  retained, target)


def monetary_year_filter(question, legacy_years):
    """Return a passage/year-set predicate; no references or quantities are used."""
    registry = _load_registry()
    text = _normalize(question)
    identities, periods = _scope(text, registry)
    mentions = [(year, match.start(), match.end()) for match in _EXPLICIT_YEARS.finditer(text)
                for year in match.groups() if year is not None]
    mentions.extend((year, match.start(), match.end()) for match in _RANGE.finditer(text)
                    for year in match.groups())
    all_years = set(legacy_years) | {year for year, _, _ in mentions}
    all_years.update(year for _, period, _, _ in periods for year in period)
    conflicting_period = any(registry[identity]["period"] is not None
                             and period != registry[identity]["period"]
                             for identity, period, _, _ in periods)
    target = next(iter(identities)) if len(identities) == 1 else None
    publication_period = registry[target]["period"] if target else None
    scoped_period = bool(publication_period and periods and not conflicting_period and target)
    # Remove occurrences inside the document range, never subtract a year value
    # that might also be explicitly requested as an observation elsewhere.
    observation_years = set(legacy_years) - {year for year, _, _ in mentions}
    observation_years.update(year for year, start, end in mentions if not any(
        pstart <= start and end <= pend for _, _, pstart, pend in periods
    ))

    def matches(passage, passage_years):
        if conflicting_period:
            return False
        identity = passage.get("document_id")
        identity = identity if isinstance(identity, str) else None
        title = passage.get("document_title")
        title_ids, title_periods = _scope(_normalize(title), registry) if isinstance(title, str) else (set(), set())
        url = passage.get("source_url")
        url_ids = {doc for doc, entry in registry.items() if isinstance(url, str) and url in entry["urls"]}
        if identity in registry and (title_ids - {identity} or url_ids - {identity}):
            return False
        if title_ids and url_ids and title_ids != url_ids:
            return False
        if any(registry[doc]["period"] is not None and period != registry[doc]["period"]
               for doc, period, _, _ in title_periods):
            return False
        if identities:
            if identity in registry and identity not in identities:
                return False
            if title_ids - identities or (identity in registry and title_ids - {identity}):
                return False
            if url_ids - identities or (identity in registry and url_ids - {identity}):
                return False
        metadata_matches = (
            scoped_period and identity == target and title_ids == {target}
            and bool(title_periods)
            and all(doc == target and period == publication_period for doc, period, _, _ in title_periods)
        )
        return (observation_years if metadata_matches else all_years) <= passage_years

    return matches
