"""Evaluate RAG generation using precomputed reranked evidence."""

import sys
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieve import read_jsonl
from answer import generate, ABSTAIN, asks_for_number, numbers
from verify import verify_answer

MODEL = "qwen2.5:3b"
EVIDENCE_K = 3


def answer_question(question, evidence):
    for attempt in range(2):
        try:
            answer, sources = generate(
                MODEL, question, evidence, enhanced=True
            )

            if (
                answer == ABSTAIN
                and asks_for_number(question)
                and len(evidence) > 1
            ):
                answer, sources = generate(
                    MODEL, question, evidence[:1], enhanced=True
                )

            if answer != ABSTAIN:
                if not verify_answer(
                    MODEL, question, answer, sources
                ):
                    answer, sources = ABSTAIN, []

            return answer, sources, attempt + 1

        except HTTPError as exc:
            if attempt == 0 and exc.code in (
                429, 500, 502, 503, 504
            ):
                time.sleep(1)
                continue
            raise

        except (URLError, TimeoutError, ConnectionError):
            if attempt == 0:
                time.sleep(1)
                continue
            raise


def main():
    questions = read_jsonl(
        ROOT / "evaluation/independent-questions.jsonl"
    )

    prepared = json.loads(
        (ROOT / "data/processed/reranked-evidence-all40.json")
        .read_text(encoding="utf-8")
    )

    lookup = {
        r["question_id"]: r
        for r in prepared
    }

    assert len(questions) == len(lookup) == 40
    assert set(lookup) == {
        q["question_id"] for q in questions
    }

    output = (
        ROOT / "evaluation/results/enhanced-grounding-e2e.json"
    )

    records = []
    started = time.perf_counter()

    for i, q in enumerate(questions, 1):
        prepared_record = lookup[q["question_id"]]

        candidates = [
            c["passage"]
            for c in prepared_record["reranked_candidates"]
        ]

        assert len(candidates) == 10

        evidence = candidates[:EVIDENCE_K]

        def correct_page(p):
            return (
                p["document_id"] == q.get("document_id")
                and p["pdf_page"] == q.get("pdf_page")
            )

        record = {
            "question_id": q["question_id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "reference_answer": q["reference_answer"],
            "candidate_hit": any(
                correct_page(p) for p in candidates
            ),
            "evidence_hit": any(
                correct_page(p) for p in evidence
            ),
            "error": None
        }

        print(
            f"\n[{i}/40] {q['question_id']}",
            flush=True
        )

        question_started = time.perf_counter()

        try:
            answer, sources, attempts = answer_question(
                q["question"], evidence
            )

            expected_numbers = numbers(
                q["reference_answer"] or ""
            )

            record.update({
                "generated_answer": answer,
                "abstained": answer == ABSTAIN,
                "citation_hit": any(
                    correct_page(p) for p in sources
                ),
                "numeric_match": (
                    expected_numbers <= numbers(answer)
                    if expected_numbers else None
                ),
                "sources": sources,
                "attempts": attempts
            })

            print(answer, flush=True)

        except Exception as exc:
            record["error"] = str(exc)
            print("ERROR:", exc, flush=True)

        record["generation_seconds"] = round(
            time.perf_counter() - question_started, 3
        )

        record["reranking_seconds"] = (
            prepared_record["latency_seconds"]
        )

        records.append(record)

        checkpoint = output.with_suffix(".checkpoint.json")

        checkpoint.write_text(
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
        "configuration": "R03",
        "enhanced_grounding": True,
        "total_questions": len(records),
        "candidate_k": 10,
        "evidence_k": EVIDENCE_K,
        "candidate_page_hit_at_10": rate(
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
        ),
        "mean_generation_seconds": round(
            sum(r["generation_seconds"] for r in records)
            / len(records), 3
        ),
        "mean_reranking_seconds": round(
            sum(r["reranking_seconds"] for r in records)
            / len(records), 3
        ),
        "evaluation_seconds": round(
            time.perf_counter() - started, 3
        )
    }

    assert len(records) == 40
    assert len({r["question_id"] for r in records}) == 40
    assert {r["question_id"] for r in records} == set(lookup)

    temporary = output.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            {"metrics": metrics, "questions": records},
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    temporary.replace(output)

    checkpoint = output.with_suffix(".checkpoint.json")
    checkpoint.unlink(missing_ok=True)

    print("\nFINAL METRICS")
    print(json.dumps(metrics, indent=2))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
