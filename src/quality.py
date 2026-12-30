import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MIN_OCR_CONFIDENCE = 65


def classify(record):
    text = record.get("text", "").strip()
    quality = record.get("quality", {})
    method = record.get("extraction_method")
    confidence = record.get("ocr_confidence")

    if method == "failed":
        return "excluded", "extraction_failed"

    if not text:
        return "excluded", "empty_text"

    if not quality.get("candidate_usable", False):
        return "review", "suspicious_text"

    if method == "ocr":
        if confidence is None or confidence < MIN_OCR_CONFIDENCE:
            return "review", "low_ocr_confidence"

        return "candidate", "ocr_unverified"

    return "candidate", "embedded_unverified"


def main():
    records = []
    overall = Counter()
    reasons = Counter()

    for path in sorted((DATA / "pages").glob("*.jsonl")):
        counts = Counter()

        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)

            status, reason = classify(record)

            record["index_status"] = status
            record["index_reason"] = reason

            records.append(record)
            counts[status] += 1
            overall[status] += 1
            reasons[reason] += 1

        print("\n" + path.stem)

        for status in ["candidate", "review", "excluded"]:
            print(f"  {status}: {counts[status]}")

    assert records, "No extracted page records found"

    keys = [
        (r["document_id"], r["pdf_page"])
        for r in records
    ]

    assert len(keys) == len(set(keys)), "Duplicate pages detected"

    output = DATA / "assessed-pages.jsonl"

    with output.open("w", encoding="utf-8") as writer:
        for record in records:
            writer.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    report = {
        "total_pages": len(records),
        "status_counts": dict(overall),
        "reason_counts": dict(reasons),
        "min_ocr_confidence": MIN_OCR_CONFIDENCE,
        "accuracy_verified": False,
    }

    (DATA / "quality-report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nOVERALL QUALITY SUMMARY")
    print(json.dumps(report, indent=2))
    print("\nOutput:", output)


if __name__ == "__main__":
    main()
