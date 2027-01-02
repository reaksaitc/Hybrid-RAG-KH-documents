"""Controlled E01/E02/E03 development experiments; no inference during dry-run.

CLI (run from the repository root):
  python -m evaluation.oracle_experiment --configuration all --output \
      data/processed/oracle-experiments/run.json --dry-run
  python -m evaluation.oracle_experiment --configuration E03 --question-ids \
      independent-001 independent-025 --output data/processed/oracle-experiments/pilot.json
  Add --resume for a compatible incomplete report; --order question changes the
  default configuration-major order. Live execution requires project approval.

Policy: existing R03 hybrid/section/diversity selection (10 candidates), semantic
reranking and initial top 3 for E01; all frozen assigned passages for E02/E03.
All arms delegate unchanged enhanced generation, numeric abstention fallback,
and final verification to production functions. Transport recovery restarts the
whole arm, including E01 retrieval, exactly as pipeline.ask does (2 attempts,
1 second wait; HTTP 429/500/502/503/504 and network/timeout/connection failures).
Non-transport exceptions become explicit research error records, without retry.
Internal generation retries, outer fallback calls and transport attempts occupy
separate nested records. Every completed question/arm, including errors, is saved.

PREDECLARED numerical policy: monetary_dot_thousands=True for every arm, before
viewing outputs. This selects the documented monetary grouping convention only
for explicit monetary units. Full P11-D02 results are retained before and after
verification, including ambiguity/unsupported/error outcomes. Neither these
judgments nor benchmark references are inputs to inference. Correct numeric
values and citation-page matches are not semantic entailment or answer accuracy.

Public entry points: load_artifacts, make_plan, run_question, run_experiment,
evaluate_citations, summarize, check_coverage, atomic_write, main. Optional
services injection supports offline mocks; production services load lazily.
Reports contain plan fingerprints/settings and records with transport_attempts
(retrieval snapshots, generation_calls with P11-D01 diagnostics, pre-verifier
answer/sources, verifier execution/outcome, error/retry and timings), final
answer/sources, numerical/citation evaluations, abstention/error and stage totals.
Reports are private local JSON under ignored data/processed/. Atomic checkpoints
and an exclusive sidecar lock protect writes. After a process crash, a stale lock
requires manual investigation/removal. Resume never overwrites completed runs.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.unit_aware import evaluate_numeric_answer

CONFIGURATIONS = ("E01", "E02", "E03")
SETTINGS = {
    "model": "qwen2.5:3b", "backend": "hybrid", "candidate_k": 10,
    "evidence_k": 3, "enhanced": True, "outer_numeric_fallback": True,
    "transport_attempts": 2, "transport_retry_seconds": 1,
    "retryable_http_codes": [429, 500, 502, 503, 504],
    "generation_options": {"temperature": 0, "num_predict": 512},
    "verification_options": {"temperature": 0, "num_predict": 128},
    "numerical_format": {"monetary_dot_thousands": True},
}
_IMPLEMENTATIONS = (
    "evaluation/oracle_experiment.py", "evaluation/unit_aware.py",
    "src/pipeline.py", "src/answer.py", "src/verify.py", "src/retrieve.py",
    "src/rerank.py", "src/semantic_rerank.py", "src/semantic_worker.py",
    "src/context_filter.py", "src/question_intent.py", "src/numeric_grounding.py",
    "src/config.py", "requirements-runtime.txt", "requirements-enhanced.txt",
    "src/document_scope.py", "src/monetary_extraction.py", "data/sources.json",
)
_SCALAR_STATUSES = {"correct", "incorrect_value", "incorrect_unit", "missing_unit", "missing_value"}
_FORBIDDEN = {"reference_answer", "expected_numeric_value", "expected_unit",
              "supporting_excerpt", "question_id", "answerable", "category",
              "evaluation", "numeric_match", "semantic_correctness"}


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _unique(rows, label):
    lookup = {}
    for row in rows:
        key = row.get("question_id")
        if not isinstance(key, str) or not key.strip() or key in lookup:
            raise ValueError(f"Invalid/duplicate question ID in {label}: {key}")
        lookup[key] = row
    return lookup


def _pages(pages):
    return (isinstance(pages, list) and bool(pages)
            and all(type(page) is int and page > 0 for page in pages)
            and len(set(pages)) == len(pages))


def _passage(passage):
    for key in ("passage_id", "document_id", "document_title", "source_url", "text"):
        if not isinstance(passage.get(key), str) or not passage[key].strip():
            raise ValueError(f"Missing passage {key}")
    if not passage["source_url"].startswith(("https://", "http://")):
        raise ValueError("Invalid source URL")
    if type(passage.get("pdf_page")) is not int or passage["pdf_page"] < 1:
        raise ValueError("Invalid passage PDF page")


def validate_records(benchmark, e02, e03):
    """Validate unique paired coverage and document/page/original-ID provenance."""
    questions = _unique(benchmark, "benchmark")
    if any(type(q.get("answerable")) is not bool for q in benchmark):
        raise ValueError("Benchmark answerable labels must be bool")
    answerable = {key: q for key, q in questions.items() if q["answerable"]}
    if len(answerable) != 30 or len(questions) != 40:
        raise ValueError("Expected 30 answerable and 10 excluded benchmark questions")
    for q in answerable.values():
        if not isinstance(q.get("question"), str) or not q["question"].strip():
            raise ValueError("Missing question text")
        if not isinstance(q.get("document_id"), str) or not q["document_id"]:
            raise ValueError("Missing benchmark document provenance")
        if not _pages(q.get("source_pages")) or q.get("pdf_page") not in q["source_pages"]:
            raise ValueError("Invalid benchmark page provenance")
    oracles = {"E02": _unique(e02, "E02"), "E03": _unique(e03, "E03")}
    originals = {}
    document_sources = {}
    for configuration, lookup in oracles.items():
        if set(lookup) != set(answerable):
            raise ValueError(f"{configuration} coverage must match all 30 answerable questions")
        seen = {}
        for key, row in lookup.items():
            q = answerable[key]
            if row.get("configuration") != configuration or row.get("benchmark_version") != q.get("benchmark_version"):
                raise ValueError("Oracle configuration/benchmark version mismatch")
            passages = row.get("passages")
            if not isinstance(passages, list) or not passages:
                raise ValueError("Empty oracle evidence")
            ids = [p.get("passage_id") for p in passages]
            if row.get("passage_ids") != ids or len(set(ids)) != len(ids):
                raise ValueError("Invalid/duplicate oracle passage IDs")
            if configuration == "E02" and row.get("ocr_text_modified") is not False:
                raise ValueError("E02 must preserve unmodified OCR")
            if configuration == "E03" and (not _pages(row.get("source_pages")) or set(row["source_pages"]) != set(q["source_pages"])):
                raise ValueError("E03 cross-page provenance mismatch")
            for p in passages:
                _passage(p)
                if p["document_id"] != q["document_id"] or p["pdf_page"] not in q["source_pages"]:
                    raise ValueError("Evidence document/page provenance mismatch")
                source = (p["document_title"], p["source_url"])
                if p["document_id"] in document_sources and document_sources[p["document_id"]] != source:
                    raise ValueError("Inconsistent document source metadata")
                document_sources[p["document_id"]] = source
                if p["passage_id"] in seen and seen[p["passage_id"]] != p:
                    raise ValueError("Conflicting repeated passage content")
                seen[p["passage_id"]] = p
                if configuration == "E02":
                    originals[p["passage_id"]] = p
                else:
                    if not _pages(p.get("source_pages")) or not set(p["source_pages"]) <= set(row["source_pages"]) or p["pdf_page"] not in p["source_pages"]:
                        raise ValueError("Invalid corrected-passage page provenance")
                    original_ids = p.get("original_passage_ids")
                    if not isinstance(original_ids, list) or not original_ids or len(set(original_ids)) != len(original_ids):
                        raise ValueError("Missing/duplicate original passage provenance")
                    for original_id in original_ids:
                        original = originals.get(original_id)
                        if original is None or original["document_id"] != p["document_id"] or original["pdf_page"] not in p["source_pages"]:
                            raise ValueError("Invalid original passage provenance")
            if configuration == "E03" and set(row.get("original_passage_ids", [])) != {i for p in passages for i in p["original_passage_ids"]}:
                raise ValueError("Corrected record original-ID provenance mismatch")
    return {"questions": list(answerable.values()), "oracles": oracles}


def load_artifacts(root=ROOT):
    """Read/validate frozen artifacts without importing any inference services."""
    root = Path(root).resolve()
    dev_path = root / "evaluation/development-v2-manifest.json"
    oracle_path = root / "evaluation/oracle-evidence-manifest-v1.json"
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    expected_paths = {
        "evaluation/development-questions-v2.jsonl", "evaluation/independent-questions.jsonl",
        "evaluation/oracle-ocr-evidence-v1.jsonl", "evaluation/oracle-verified-evidence-v1.jsonl",
        "evaluation/E03-source-review.md",
    }
    fingerprints = {str(p.relative_to(root)).replace("\\", "/"): _hash(p) for p in (dev_path, oracle_path)}
    entries = [dev["historical_benchmark"], dev["revised_benchmark"], oracle["benchmark"],
               oracle["source_review"], oracle["configurations"]["E02"], oracle["configurations"]["E03"]]
    if {entry["path"] for entry in entries} != expected_paths:
        raise ValueError("Unexpected frozen artifact manifest paths")
    for entry in entries:
        actual = _hash(root / entry["path"])
        if actual != entry["sha256"]:
            raise ValueError(f"Frozen fingerprint mismatch: {entry['path']}")
        fingerprints[entry["path"]] = actual
    benchmark = _jsonl(root / dev["revised_benchmark"]["path"])
    if any(q.get("benchmark_version") != dev["benchmark_version"] for q in benchmark):
        raise ValueError("Benchmark version mismatch")
    result = validate_records(benchmark, _jsonl(root / oracle["configurations"]["E02"]["path"]),
                              _jsonl(root / oracle["configurations"]["E03"]["path"]))
    for configuration, lookup in result["oracles"].items():
        passages = [p for row in lookup.values() for p in row["passages"]]
        metadata = oracle["configurations"][configuration]
        if metadata["questions"] != len(lookup) or metadata["passage_assignments"] != len(passages) or metadata["unique_passages"] != len({p["passage_id"] for p in passages}):
            raise ValueError("Oracle manifest counts mismatch")
    result["fingerprints"] = fingerprints
    return result


def make_plan(artifacts, configurations=CONFIGURATIONS, question_ids=None, *, order="configuration", root=ROOT):
    """Predeclare ordered paired coverage, fixed settings, and implementation hashes."""
    configurations = list(configurations)
    if not configurations or len(set(configurations)) != len(configurations) or not set(configurations) <= set(CONFIGURATIONS):
        raise ValueError("Invalid/duplicate configurations")
    available = {q["question_id"] for q in artifacts["questions"]}
    ids = list(question_ids) if question_ids is not None else [q["question_id"] for q in artifacts["questions"]]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= available:
        raise ValueError("Invalid/duplicate or non-answerable selected question IDs")
    if order not in {"configuration", "question"}:
        raise ValueError("Unsupported execution order")
    corpus = Path(root).resolve() / "data/processed/passages.jsonl"
    return {
        "schema_version": 1, "configurations": configurations, "question_ids": ids,
        "execution_order": order, "settings": deepcopy(SETTINGS),
        "artifact_fingerprints": deepcopy(artifacts["fingerprints"]),
        "implementation_fingerprints": {name: _hash(ROOT / name) for name in _IMPLEMENTATIONS},
        "corpus_sha256": _hash(corpus) if "E01" in configurations else None,
        "runtime": {"python": sys.version,
                    "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
                    "reranker_cache_dir": os.getenv("RERANKER_CACHE_DIR", str(ROOT / ".venv/reranker-cache"))},
    }


def _production_services():
    # Import only when real execution starts, never during validation or dry-run.
    sys.path.insert(0, str(ROOT / "src"))
    import pipeline
    return SimpleNamespace(**{name: getattr(pipeline, name) for name in (
        "rank", "section_aware_rank", "select_candidates", "semantic_rerank",
        "generate", "verify_answer", "asks_for_number", "ABSTAIN",
        "scope_ranked_results",
    )}, sleep=time.sleep)


def _retrieval_scope(question, ranked, services):
    # New production dependency is injectable. Older service bundles remain
    # compatible and use the same pure helper, without loading inference services.
    scope = getattr(services, "scope_ranked_results", None)
    if scope is None:
        sys.path.insert(0, str(ROOT / "src"))
        from document_scope import scope_ranked_results as scope
    return scope(question, ranked)


def _model_data(value):
    """Keep provenance but remove any benchmark/evaluation fields from service inputs."""
    if isinstance(value, dict):
        return {k: _model_data(v) for k, v in value.items() if k not in _FORBIDDEN}
    if isinstance(value, (list, tuple)):
        return [_model_data(v) for v in value]
    return deepcopy(value)


def _error(error, stage):
    return {"type": type(error).__name__, "message": str(error), "stage": stage,
            "http_status": error.code if isinstance(error, HTTPError) else None}


def _retryable(error):
    if isinstance(error, HTTPError):
        return error.code in SETTINGS["retryable_http_codes"]
    return isinstance(error, (URLError, TimeoutError, ConnectionError))


def _infer(question, configuration, passages, services):
    """Inference boundary: receives no benchmark/reference/evaluation objects."""
    attempts = []
    totals = dict.fromkeys(("retrieval", "reranking", "generation", "verification", "transport_wait"), 0.0)
    final_answer, final_sources, abstention_reason = None, [], None
    final_error = None
    for transport_number in range(1, 3):
        attempt_started = time.perf_counter()
        attempt = {"number": transport_number, "ranked_ids": [], "ranked_metadata": [], "section_ranked_ids": [],
                   "document_scope": None, "scoped_ranked_ids": [],
                   "candidates": [], "reranked_candidates": [], "initial_evidence": [],
                   "initial_evidence_ids": [], "generation_calls": [], "pre_verifier": None,
                   "verifier": {"execution": "skipped", "outcome": "not_applicable", "supported": None,
                                "reason": "no_answer_available", "latency_seconds": 0.0},
                   "reranking": None, "stages": {}, "error": None, "retry": None}
        attempts.append(attempt)
        stage = "retrieval"
        stage_started = time.perf_counter()
        try:
            if configuration == "E01":
                ranked = services.rank(_model_data(passages), [question], backend="hybrid")[0]
                attempt["ranked_ids"] = [p["passage_id"] for p, _ in ranked]
                # Retain provenance even if section selection or reranking fails;
                # full text is retained separately for selected candidates/evidence.
                attempt["ranked_metadata"] = [{"score": score, **{key: deepcopy(p[key]) for key in
                    ("passage_id", "document_id", "document_title", "source_url", "pdf_page", "source_pages", "original_passage_ids") if key in p}}
                    for p, score in ranked]
                ranked, attempt["document_scope"] = _retrieval_scope(question, ranked, services)
                attempt["scoped_ranked_ids"] = [p["passage_id"] for p, _ in ranked]
                if not ranked and attempt["document_scope"]["status"] in {"resolved", "version_conflict"}:
                    elapsed = time.perf_counter() - stage_started
                    totals[stage] += elapsed
                    attempt["stages"][stage] = {"status": "passed", "seconds": elapsed}
                    abstention_reason = "document_scope_empty"
                    for name in ("reranking", "generation", "verification"):
                        attempt["stages"][name] = {"status": "skipped", "seconds": 0.0,
                                                  "reason": abstention_reason}
                    attempt["verifier"].update(outcome="skipped", reason=abstention_reason)
                    final_answer, final_sources, final_error = services.ABSTAIN, [], None
                    break
                ranked = services.section_aware_rank(question, ranked)
                attempt["section_ranked_ids"] = [p["passage_id"] for p, _ in ranked]
                candidates = services.select_candidates(ranked, top_k=10)
                attempt["candidates"] = [{"passage": deepcopy(p), "score": score} for p, score in candidates]
                elapsed = time.perf_counter() - stage_started
                totals[stage] += elapsed
                attempt["stages"][stage] = {"status": "passed", "seconds": elapsed}
                stage, stage_started = "reranking", time.perf_counter()
                candidates, reranking = services.semantic_rerank(question, candidates)
                attempt["reranking"] = deepcopy(reranking)
                attempt["reranked_candidates"] = [{"passage": deepcopy(p), "score": score} for p, score in candidates]
                evidence = [p for p, _ in candidates[:3]]
                elapsed = time.perf_counter() - stage_started
                totals[stage] += elapsed
                attempt["stages"][stage] = {"status": "passed", "seconds": elapsed}
            else:
                evidence = deepcopy(passages)
                for name in ("retrieval", "reranking"):
                    attempt["stages"][name] = {"status": "not_applicable", "seconds": 0.0}
            attempt["initial_evidence"] = deepcopy(evidence)
            attempt["initial_evidence_ids"] = [p["passage_id"] for p in evidence]

            def generate_call(selected, route):
                diagnostics = []
                call = {"number": len(attempt["generation_calls"]) + 1, "route": route,
                        "evidence": deepcopy(selected), "evidence_ids": [p["passage_id"] for p in selected],
                        "diagnostics": diagnostics, "answer": None, "sources": [], "status": "error"}
                attempt["generation_calls"].append(call)
                started = time.perf_counter()
                try:
                    answer, sources = services.generate(SETTINGS["model"], question,
                        _model_data(selected), enhanced=True, diagnostics=diagnostics)
                    call.update(answer=answer, sources=deepcopy(sources), status="returned")
                    return answer, sources
                finally:
                    call["latency_seconds"] = time.perf_counter() - started
                    totals["generation"] += call["latency_seconds"]

            stage, stage_started = "generation", time.perf_counter()
            answer, sources = generate_call(evidence, "initial")
            if answer == services.ABSTAIN and services.asks_for_number(question) and len(evidence) > 1:
                answer, sources = generate_call(evidence[:1], "numeric_abstention_fallback")
            attempt["pre_verifier"] = {"answer": answer, "sources": deepcopy(sources)}
            if answer != services.ABSTAIN:
                stage, stage_started = "verification", time.perf_counter()
                verifier = attempt["verifier"]
                verifier.update(execution="executed" if answer.strip() and sources else "not_applicable", reason=None)
                try:
                    supported = services.verify_answer(SETTINGS["model"], question, answer, _model_data(sources))
                    verifier.update(outcome="passed" if supported else "failed", supported=bool(supported),
                                    reason=None if supported else "verifier_rejected")
                finally:
                    verifier["latency_seconds"] = time.perf_counter() - stage_started
                    totals["verification"] += verifier["latency_seconds"]
                if not supported:
                    answer, sources = services.ABSTAIN, []
                    abstention_reason = "verifier_rejected"
            else:
                attempt["verifier"].update(outcome="skipped", reason="generation_abstained")
                diagnostics = attempt["generation_calls"][-1]["diagnostics"]
                abstention_reason = next((e.get("abstention_reason") for e in reversed(diagnostics)
                                          if e.get("event") == "generation_finished"), None) or "generation_abstained"
            final_answer, final_sources, final_error = answer, deepcopy(sources), None
            break
        except Exception as error:
            attempt["error"] = final_error = _error(error, stage)
            if stage in {"retrieval", "reranking"}:
                elapsed = time.perf_counter() - stage_started
                totals[stage] += elapsed
                attempt["stages"][stage] = {"status": "failed", "seconds": elapsed}
            if stage == "verification":
                attempt["verifier"].update(execution="failed", outcome="failed", supported=None, reason="technical_error")
            retry = transport_number == 1 and _retryable(error)
            attempt["retry"] = {"will_retry": retry, "reason": str(error)}
            if not retry:
                break
            wait_started = time.perf_counter()
            services.sleep(1)
            totals["transport_wait"] += time.perf_counter() - wait_started
        finally:
            attempt["latency_seconds"] = time.perf_counter() - attempt_started
    return {"transport_attempts": attempts, "final_answer": final_answer, "final_sources": final_sources,
            "error": final_error, "abstention_reason": abstention_reason,
            "status": "error" if final_error else "abstained" if final_answer == services.ABSTAIN else "answered",
            "latency_seconds": totals}


def evaluate_citations(sources, benchmark_item, *, applicable=True):
    """Page/document agreement only; reconstructed source_pages stay explicit."""
    if not applicable or not benchmark_item.get("document_id") or not benchmark_item.get("pdf_page"):
        return {"status": "not_applicable", "citation_present": None,
                "expected_document_match": None, "expected_page_match": None,
                "direct_pdf_page_match": None, "all_expected_source_pages_covered": None, "citations": []}
    matching = [p for p in sources if p.get("document_id") == benchmark_item["document_id"]]
    provenance_pages = {page for p in matching for page in p.get("source_pages", [p["pdf_page"]])}
    return {"status": "present" if sources else "no_citation", "citation_present": bool(sources),
            "expected_document_match": bool(matching),
            "expected_page_match": benchmark_item["pdf_page"] in provenance_pages,
            "direct_pdf_page_match": any(p["pdf_page"] == benchmark_item["pdf_page"] for p in matching),
            "all_expected_source_pages_covered": set(benchmark_item.get("source_pages", [benchmark_item["pdf_page"]])) <= provenance_pages,
            "citations": [{key: deepcopy(p[key]) for key in
                ("passage_id", "document_id", "pdf_page", "source_pages", "original_passage_ids") if key in p} for p in sources]}


def run_question(benchmark_item, configuration, passages, *, services=None):
    """Run one arm; evaluation references enter only after inference is finished."""
    if configuration not in CONFIGURATIONS:
        raise ValueError("Unsupported configuration")
    started = time.perf_counter()
    services = services if services is not None else _production_services()
    record = _infer(benchmark_item["question"], configuration, passages, services)
    record.update(question_id=benchmark_item["question_id"], question=benchmark_item["question"], configuration=configuration,
                  manual_semantic_assessment={"status": "pending", "judgment": None})
    pre = next(({"transport_attempt": a["number"], **a["pre_verifier"]}
                for a in reversed(record["transport_attempts"]) if a["pre_verifier"] is not None), None)
    record["pre_verifier"] = deepcopy(pre)
    evaluation_started = time.perf_counter()
    record["numerical"] = {
        "pre_verifier": evaluate_numeric_answer(pre["answer"], benchmark_item, monetary_dot_thousands=True) if pre else None,
        "final": evaluate_numeric_answer(record["final_answer"], benchmark_item, monetary_dot_thousands=True)
        if record["final_answer"] is not None else None,
    }
    record["citations"] = {
        "pre_verifier": evaluate_citations(pre["sources"] if pre else [], benchmark_item, applicable=pre is not None),
        "final": evaluate_citations(record["final_sources"], benchmark_item, applicable=record["status"] != "error"),
    }
    record["latency_seconds"].update(evaluation=time.perf_counter() - evaluation_started,
                                     total=time.perf_counter() - started)
    return record


def _pairs(plan):
    if plan["execution_order"] == "configuration":
        return [(c, q) for c in plan["configurations"] for q in plan["question_ids"]]
    return [(c, q) for q in plan["question_ids"] for c in plan["configurations"]]


def check_coverage(plan, records, *, allow_incomplete=False):
    """Reject duplicate/unplanned/nonterminal records; require full coverage to finish."""
    pairs = [(r["configuration"], r["question_id"]) for r in records]
    if len(set(pairs)) != len(pairs) or not set(pairs) <= set(_pairs(plan)):
        raise ValueError("Duplicate or unplanned result records")
    if any(r.get("status") not in {"answered", "abstained", "error"} for r in records):
        raise ValueError("Nonterminal result record")
    if not allow_incomplete and set(pairs) != set(_pairs(plan)):
        raise ValueError("Incomplete planned coverage")


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def summarize(plan, records, questions):
    """All primary rates use planned denominators; errors/abstentions stay visible."""
    check_coverage(plan, records, allow_incomplete=True)
    lookup = {q["question_id"]: q for q in questions}
    scalar_planned = sum(evaluate_numeric_answer("", lookup[key], monetary_dot_thousands=True)["status"]
                         in _SCALAR_STATUSES for key in plan["question_ids"])
    metrics = {}
    for configuration in plan["configurations"]:
        rows = [r for r in records if r["configuration"] == configuration]
        planned, processed = len(plan["question_ids"]), len(rows)
        metric = {"planned": planned, "processed": processed, "unprocessed": planned - processed,
                  "manual_semantic_assessment": {"status": "pending", "processed": processed, "planned": planned},
                  "semantic_accuracy": None}
        for status in ("answered", "abstained", "error"):
            metric[status] = _rate(sum(r["status"] == status for r in rows), planned)
        metric["citations"] = {name: _rate(sum(r["citations"]["final"][name] is True for r in rows), planned)
            for name in ("citation_present", "expected_document_match", "expected_page_match", "all_expected_source_pages_covered")}
        metric["citation_status_distribution"] = dict(Counter(r["citations"]["final"]["status"] for r in rows))
        metric["numerical"] = {}
        for when in ("pre_verifier", "final"):
            counts = Counter(r["numerical"][when]["status"] if r["numerical"][when] is not None else "not_evaluated_technical_error" for r in rows)
            decided = sum(counts[status] for status in _SCALAR_STATUSES)
            metric["numerical"][when] = {"status_distribution": dict(counts),
                "scalar_evaluation_coverage": _rate(decided, scalar_planned),
                "correct_scalar_results": _rate(counts["correct"], scalar_planned),
                "correct_among_decided_scalar": _rate(counts["correct"], decided)}
        metric["initial_evidence_count_distribution"] = dict(Counter(
            str(len(r["transport_attempts"][-1]["initial_evidence"])) for r in rows))
        metric["latency_seconds"] = {}
        for stage in ("retrieval", "reranking", "generation", "verification", "transport_wait", "evaluation", "total"):
            values = [r["latency_seconds"][stage] for r in rows]
            metric["latency_seconds"][stage] = {"count": processed, "sum": sum(values),
                "mean": mean(values) if values else None, "median": median(values) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None}
        metrics[configuration] = metric
    return metrics


def atomic_write(path, report):
    """Write/fsync a same-directory temporary JSON, then atomically replace."""
    path = Path(path)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _output_path(output, root):
    path = Path(output).resolve()
    allowed = (Path(root) / "data/processed").resolve()
    if not path.is_relative_to(allowed) or path == allowed or path.suffix != ".json":
        raise ValueError("Output must be a .json file under ignored data/processed/")
    return path


@contextmanager
def _experiment_lock(path):
    stream = path.open("x", encoding="utf-8")
    try:
        yield
    finally:
        stream.close()
        path.unlink()


def run_experiment(plan, artifacts, output, *, root=ROOT, resume=False, dry_run=False, services=None):
    """Execute or validate an immutable plan; save one terminal record per pair."""
    output = _output_path(output, root)
    current_plan = make_plan(artifacts, plan["configurations"], plan["question_ids"],
                             order=plan["execution_order"], root=root)
    if current_plan != plan:
        raise ValueError("Plan does not match current artifacts, implementation, or settings")
    questions = {q["question_id"]: q for q in artifacts["questions"]}
    if dry_run:
        return {"status": "dry_run", "planned_records": len(_pairs(plan)), "models_invoked": False,
                "output": str(output), "plan": deepcopy(plan), "evidence_counts": {
                    c: {key: len(artifacts["oracles"][c][key]["passages"]) for key in plan["question_ids"]}
                    for c in plan["configurations"] if c != "E01"}}
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".lock")
    # Exclusive creation prevents concurrent invocations from racing overwrite checks.
    with _experiment_lock(lock):
        if output.exists():
            if not resume:
                raise FileExistsError("Output already exists; choose another path or use --resume")
            report = json.loads(output.read_text(encoding="utf-8"))
            if report.get("plan") != plan or report.get("schema_version") != 1:
                raise ValueError("Resume plan/fingerprint/settings/version mismatch")
            if report.get("status") != "incomplete":
                raise ValueError("Completed or invalid experiments cannot be overwritten/resumed")
            check_coverage(plan, report["records"], allow_incomplete=True)
        else:
            if resume:
                raise FileNotFoundError("No incomplete report exists to resume")
            report = {"schema_version": 1, "status": "incomplete", "plan": deepcopy(plan),
                      "created_at": datetime.now(timezone.utc).isoformat(), "records": []}

        def checkpoint():
            report["updated_at"] = datetime.now(timezone.utc).isoformat()
            report["metrics"] = summarize(plan, report["records"], artifacts["questions"])
            atomic_write(output, report)

        checkpoint()
        corpus = _jsonl(Path(root) / "data/processed/passages.jsonl") if "E01" in plan["configurations"] else None
        if corpus is not None:
            seen = set()
            for p in corpus:
                _passage(p)
                if p["passage_id"] in seen:
                    raise ValueError("Duplicate corpus passage IDs")
                seen.add(p["passage_id"])
            if not corpus:
                raise ValueError("Empty retrieval corpus")
        services = services if services is not None else _production_services()
        done = {(r["configuration"], r["question_id"]) for r in report["records"]}
        for configuration, key in _pairs(plan):
            if (configuration, key) in done:
                continue
            passages = corpus if configuration == "E01" else artifacts["oracles"][configuration][key]["passages"]
            record = run_question(questions[key], configuration, passages, services=services)
            if configuration != "E01":
                record["oracle_metadata"] = deepcopy({k: v for k, v in artifacts["oracles"][configuration][key].items() if k != "passages"})
            report["records"].append(record)
            done.add((configuration, key))
            checkpoint()
        check_coverage(plan, report["records"])
        report["status"] = "completed"
        checkpoint()
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=(*CONFIGURATIONS, "all"), default="all")
    parser.add_argument("--question-ids", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("configuration", "question"), default="configuration")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        artifacts = load_artifacts()
        configurations = CONFIGURATIONS if args.configuration == "all" else (args.configuration,)
        plan = make_plan(artifacts, configurations, args.question_ids, order=args.order)
        report = run_experiment(plan, artifacts, args.output, resume=args.resume, dry_run=args.dry_run)
        summary = report if args.dry_run else {"status": report["status"], "output": str(args.output),
                    "planned_records": len(_pairs(plan)), "processed_records": len(report["records"]), "metrics": report["metrics"]}
        print(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Oracle experiment rejected: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
