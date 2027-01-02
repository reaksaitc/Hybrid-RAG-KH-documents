"""Full-corpus Khmer RAG pipeline."""

import argparse
import time
from urllib.error import HTTPError, URLError
from verify import verify_answer
from pathlib import Path

from retrieve import read_jsonl, rank
from rerank import select_candidates, section_aware_rank
from answer import generate, ABSTAIN, asks_for_number
from semantic_rerank import semantic_rerank
from document_scope import scope_ranked_results


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/processed/passages.jsonl"


def _ask_once(question, passages, model="qwen2.5:3b",
              candidate_k=10, evidence_k=3, configuration="R01"):

    if configuration not in ("R01", "R03"):
        raise ValueError("Unsupported configuration")

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not 1 <= evidence_k <= candidate_k:
        raise ValueError("Invalid evidence budget")

    results = rank(
        passages,
        [question],
        backend="hybrid"
    )[0]

    results, document_scope = scope_ranked_results(question, results)
    if not results and document_scope["status"] in {"resolved", "version_conflict"}:
        return {
            "status": "abstained", "error": None, "configuration": configuration,
            "reranking": None, "question": question, "answer": ABSTAIN, "sources": [],
            "candidates": [], "evidence": [], "document_scope": document_scope
        }

    results = section_aware_rank(question, results)

    candidates = select_candidates(
        results,
        top_k=candidate_k
    )

    reranking = None

    if configuration == "R03":
        candidates, reranking = semantic_rerank(
            question, candidates
        )

    evidence = [
        passage
        for passage, _ in candidates[:evidence_k]
    ]

    answer, sources = generate(
        model,
        question,
        evidence,
        enhanced=(configuration == "R03")
    )

    if (
        answer == ABSTAIN
        and asks_for_number(question)
        and len(evidence) > 1
    ):
        answer, sources = generate(
            model,
            question,
            evidence[:1],
            enhanced=(configuration == "R03")
        )

    if answer != ABSTAIN:
        if not verify_answer(model, question, answer, sources):
            answer, sources = ABSTAIN, []

    return {
        "status": (
            "abstained" if answer == ABSTAIN
            else "answered"
        ),
        "error": None,
        "configuration": configuration,
        "reranking": reranking,
        "question": question,
        "answer": answer,
        "sources": sources,
        "candidates": candidates,
        "evidence": evidence,
        "document_scope": document_scope
    }



def ask(question, passages, model="qwen2.5:3b",
        candidate_k=10, evidence_k=3,
        configuration="R01"):
    """Run the pipeline with bounded recovery for inference failures."""

    for attempt in range(2):
        try:
            result = _ask_once(
                question,
                passages,
                model,
                candidate_k,
                evidence_k,
                configuration
            )

            result["attempts"] = attempt + 1
            return result

        except HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.reason}"
            retryable = exc.code in (429, 500, 502, 503, 504)

        except (URLError, TimeoutError, ConnectionError) as exc:
            error = str(exc)
            retryable = True

        if attempt == 0 and retryable:
            time.sleep(1)
            continue

        return {
            "status": "error",
            "configuration": configuration,
            "reranking": None,
            "error": error,
            "question": question,
            "answer": "",
            "sources": [],
            "candidates": [],
            "evidence": [],
            "attempts": attempt + 1
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--evidence-k", type=int, default=3)
    parser.add_argument(
        "--configuration",
        choices=["R01", "R03"],
        default="R01"
    )
    args = parser.parse_args()

    passages = read_jsonl(DATASET)

    print("Loaded passages:", len(passages), flush=True)

    result = ask(
        args.question,
        passages,
        args.model,
        args.candidate_k,
        args.evidence_k,
        args.configuration
    )

    print("CONFIGURATION:", result["configuration"])
    print("\nSTATUS:", result["status"])
    print("ATTEMPTS:", result["attempts"])

    if result["status"] == "error":
        print("ERROR:", result["error"])
        raise SystemExit(1)

    print("\nQUESTION")
    print(result["question"])

    print("\nSELECTED EVIDENCE")

    for i, passage in enumerate(result["evidence"], 1):
        print(
            f"P{i}: {passage['document_id']} | "
            f"Page {passage['pdf_page']}"
        )

    print("\nANSWER")
    print(result["answer"])

    print("\nCITATIONS")

    for passage in result["sources"]:
        print("Document:", passage["document_title"])
        print("PDF page:", passage["pdf_page"])
        print("Passage:", passage["passage_id"])
        print("Source:", passage["source_url"])
        print("Evidence:", passage["text"])
        print()


if __name__ == "__main__":
    main()
