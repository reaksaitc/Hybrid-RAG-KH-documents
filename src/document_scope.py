"""Conservative document-period support ONLY for monetary evidence filtering.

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
                "urls": {row[k] for k in ("url", "download_url") if isinstance(row.get(k), str)}}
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
