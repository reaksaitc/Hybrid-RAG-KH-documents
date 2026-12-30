import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

MAX_CHARS = 1000
MIN_CHARS = 100
OVERLAP = 100

HEADING = re.compile(
    r"^\s*[ង+•\-]?\s*(?:"
    r"កំណែទម្រង់|យុទ្ធសាស្ត្រ|ជំពូក|ផ្នែក|"
    r"[០-៩0-9]+(?:\.[០-៩0-9]+)*[.)៖]"
    r")"
)


def safe_boundary(text, position):
    while (
        0 < position < len(text)
        and (
            unicodedata.category(text[position]).startswith("M")
            or text[position - 1] == "\u17d2"
        )
    ):
        position -= 1
    return position


def split_long(text):
    chunks = []

    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS]

        end = max(
            window.rfind("។"),
            window.rfind("\n"),
            window.rfind(" ")
        ) + 1

        if end < MAX_CHARS // 2:
            end = MAX_CHARS

        end = safe_boundary(text, end) or MAX_CHARS

        chunks.append(text[:end].strip())

        start = safe_boundary(
            text, max(1, end - OVERLAP)
        )

        text = text[max(1, start):].lstrip()

    if text.strip():
        chunks.append(text.strip())

    return chunks


def structural_sections(text):
    sections = []
    buffer = []

    for line in text.splitlines():
        line = line.strip()

        if not line or HEADING.match(line):
            if buffer:
                sections.append(" ".join(buffer))
                buffer = []

        if line:
            buffer.append(line)

    if buffer:
        sections.append(" ".join(buffer))

    return sections


def chunk_text(text):
    text = unicodedata.normalize("NFC", text)
    sections = structural_sections(text)
    chunks = []

    for section in sections:
        if len(section) > MAX_CHARS:
            chunks.extend(split_long(section))
        elif section:
            chunks.append(section)

    return [
        chunk for chunk in chunks
        if len(chunk.strip()) >= 30
    ]


def main():
    source = DATA / "assessed-pages.jsonl"
    records = [
        json.loads(line)
        for line in source.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    passages = []
    counts = Counter()
    indexed_pages = set()

    for record in records:
        if record["index_status"] != "candidate":
            continue

        chunks = chunk_text(record["text"])

        for i, text in enumerate(chunks, start=1):
            doc = record["document_id"]
            page = record["pdf_page"]

            passage = {
                "passage_id": f"{doc}-p{page:04d}-c{i:03d}",
                "document_id": doc,
                "document_title": record["document_title"],
                "source_url": record["source_url"],
                "pdf_page": page,
                "chunk_index": i,
                "extraction_method": record["extraction_method"],
                "ocr_confidence": record["ocr_confidence"],
                "quality_flags": record["quality_flags"],
                "review_status": record["review_status"],
                "index_status": record["index_status"],
                "short_chunk": len(text) < MIN_CHARS,
                "text": text
            }

            passages.append(passage)
            counts[doc] += 1
            indexed_pages.add((doc, page))

    assert passages, "No passages generated"

    ids = [p["passage_id"] for p in passages]
    assert len(ids) == len(set(ids)), "Duplicate passage IDs"

    output = DATA / "passages.jsonl"

    with output.open("w", encoding="utf-8") as writer:
        for passage in passages:
            writer.write(
                json.dumps(
                    passage, ensure_ascii=False
                ) + "\n"
            )

    lengths = [len(p["text"]) for p in passages]

    report = {
        "total_input_pages": len(records),
        "candidate_pages": sum(
            r["index_status"] == "candidate"
            for r in records
        ),
        "indexed_pages": len(indexed_pages),
        "total_passages": len(passages),
        "passages_by_document": dict(counts),
        "min_chunk_chars": min(lengths),
        "max_chunk_chars": max(lengths),
        "mean_chunk_chars": round(
            sum(lengths) / len(lengths), 2
        ),
        "short_chunks": sum(
            n < MIN_CHARS for n in lengths
        ),
        "accuracy_verified": False
    }

    (DATA / "chunking-report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print("\nOutput:", output)


if __name__ == "__main__":
    main()
