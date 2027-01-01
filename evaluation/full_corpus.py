"""Evaluate the full-corpus Khmer RAG pipeline."""

import sys
import json
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieve import read_jsonl
from pipeline import ask
from answer import ABSTAIN, numbers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--evidence-k", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation/results/full-corpus-evaluation.json"
    )
    args = parser.parse_args()

    if not 1 <= args.evidence_k <= args.candidate_k:
        parser.error("Invalid candidate or evidence budget")

    passages = read_jsonl(
        ROOT / "data/processed/passages.jsonl"
    )

    questions = read_jsonl(
        ROOT / "evaluation/independent-questions.jsonl"
    )

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    print("Candidate K:", args.candidate_k)
    print("Evidence K:", args.evidence_k)
    print("Output:", output)

    started = time.perf_counter()

    records = []

    for i, q in enumerate(questions, 1):

        print(
            f"\n[{i}/{len(questions)}] "
            f"{q['question_id']}",
            flush=True
        )

        record = {
            "question_id": q["question_id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "reference_answer": q["reference_answer"],
            "error": None
        }

        question_started = time.perf_counter()

        try:
            result = ask(
                q["question"],
                passages,
                candidate_k=args.candidate_k,
                evidence_k=args.evidence_k
            )

            if result["status"] == "error":
                raise RuntimeError(result["error"])

            generated = result["answer"]
            sources = result["sources"]

            def correct_page(p):
                return (
                    p["document_id"] == q["document_id"]
                    and p["pdf_page"] == q["pdf_page"]
                )

            expected_numbers = numbers(
                q["reference_answer"] or ""
            )

            record.update({
                "generated_answer": generated,
                "abstained": generated == ABSTAIN,
                "candidate_hit": any(
                    correct_page(p)
                    for p, _ in result["candidates"]
                ),
                "evidence_hit": any(
                    correct_page(p)
                    for p in result["evidence"]
                ),
                "citation_hit": any(
                    correct_page(p)
                    for p in sources
                ),
                "numeric_match": (
                    expected_numbers <= numbers(generated)
                    if expected_numbers else None
                ),
                "sources": sources
            })

            print(generated, flush=True)

        except Exception as exc:
            record["error"] = str(exc)
            print("ERROR:", str(exc), flush=True)

        record["latency_seconds"] = round(
            time.perf_counter() - question_started, 3
        )

        records.append(record)

        output.write_text(
            json.dumps(
                {"questions": records},
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    answerable = [
        r for r in records if r["answerable"]
    ]

    unsupported = [
        r for r in records if not r["answerable"]
    ]

    numeric = [
        r for r in answerable
        if numbers(r["reference_answer"] or "")
    ]

    def rate(items, field):
        return (
            sum(bool(r.get(field)) for r in items)
            / len(items)
            if items else None
        )

    metrics = {
        "candidate_k": args.candidate_k,
        "evidence_k": args.evidence_k,
        "total_questions": len(records),
        "total_seconds": round(
            time.perf_counter() - started, 3
        ),
        "mean_latency_seconds": round(
            sum(r["latency_seconds"] for r in records)
            / len(records), 3
        ) if records else None,
        "answerable_questions": len(answerable),
        "unsupported_questions": len(unsupported),
        f"candidate_page_hit_at_{args.candidate_k}": rate(
            answerable, "candidate_hit"
        ),
        "selected_evidence_page_hit": rate(
            answerable, "evidence_hit"
        ),
        "citation_page_hit": rate(
            answerable, "citation_hit"
        ),
        "false_abstention_rate": rate(
            answerable, "abstained"
        ),
        "correct_abstention_rate": rate(
            unsupported, "abstained"
        ),
        "numeric_reference_match": rate(
            numeric, "numeric_match"
        ),
        "inference_errors": sum(
            r["error"] is not None for r in records
        )
    }

    output.write_text(
        json.dumps({
            "metrics": metrics,
            "questions": records
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL METRICS")
    print(json.dumps(metrics, indent=2))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
