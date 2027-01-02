"""Pure scope, mocked orchestration and read-only recorded-score replay tests."""

import hashlib
import json
import sys
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import answer
import document_scope
import pipeline
from document_scope import scope_ranked_results
from evaluation import oracle_experiment as runner
from rerank import section_aware_rank, select_candidates

KHMER_TITLE = "ផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន"
ENGLISH_TITLE = "Action Plan on Inclusive Education"
QUESTION = f"តើថវិកាគ្រោងយុទ្ធសាស្ត្រទី១ នៃ{KHMER_TITLE} ឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មានលានរៀល?"
REPORT = ROOT / "data/processed/oracle-experiments/p12-04-deterministic-money-v1.json"
REPORT_HASH = "be3fa36a9ea90ff3007f8770eee5c0f223f6590690eae8ce42bb840bf68d7230"


def offline_replay():
    """Replay recorded hybrid scores; reference assignments enter AFTER selection."""
    if hashlib.sha256(REPORT.read_bytes()).hexdigest() != REPORT_HASH:
        raise AssertionError("Historical replay report fingerprint changed")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    corpus_path = ROOT / "data/processed/passages.jsonl"
    if runner._hash(corpus_path) != report["plan"]["corpus_sha256"]:
        raise AssertionError("Indexed corpus differs from the recorded corpus")
    corpus = {p["passage_id"]: p for p in runner._jsonl(corpus_path)}
    artifacts = runner.load_artifacts()
    references = {q["question_id"]: q for q in artifacts["questions"]}
    rows = []
    for record in report["records"]:
        if record["configuration"] != "E01":
            continue
        attempt = record["transport_attempts"][-1]
        ranked = [(corpus[m["passage_id"]], m["score"]) for m in attempt["ranked_metadata"]]
        scoped, diagnostic = scope_ranked_results(record["question"], ranked)
        section = section_aware_rank(record["question"], scoped)
        candidates = select_candidates(section, top_k=10)
        # No reference document IDs, pages, quantities or excerpts went into
        # the scope helper or either production selection function above.
        reference = references[record["question_id"]]
        expected = artifacts["oracles"]["E02"][record["question_id"]]["passage_ids"]
        ids = [p["passage_id"] for p, _ in candidates]
        scoped_ids = {p["passage_id"] for p, _ in scoped}
        section_ids = [p["passage_id"] for p, _ in section]
        primary = expected[0]
        rows.append({"question_id": record["question_id"], "scope": diagnostic,
            "target_correct": diagnostic["target_document_id"] == reference["document_id"],
            "global_count": len(ranked), "scoped_count": len(scoped),
            "target_candidates": sum(p["document_id"] == reference["document_id"] for p, _ in candidates),
            "candidate_count": len(candidates), "expected_assignments": len(expected),
            "scoped_expected_assignments": sum(i in scoped_ids for i in expected),
            "candidate_expected_assignments": sum(i in ids for i in expected),
            "primary_section_rank": section_ids.index(primary) + 1 if primary in section_ids else None,
            "primary_candidate_rank": ids.index(primary) + 1 if primary in ids else None,
            "primary_hit_at_10": primary in ids})
    return rows


class TestDocumentAwareRetrieval(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))
        self.target = next(r for r in self.registry if r["title"].startswith(ENGLISH_TITLE))
        self.other = next(r for r in self.registry if r["id"] != self.target["id"])
        self.good = self.passage(self.target, "target-one", 1)
        self.second = self.passage(self.target, "target-two", 2)
        self.unrelated = self.passage(self.other, "other", 3)
        self.ranked = [(self.unrelated, 0.99), (self.good, 0.75), (self.second, -0.25)]
        self.enterContext(patch("answer.urlopen", side_effect=AssertionError("live generation forbidden")))
        self.enterContext(patch("verify.urlopen", side_effect=AssertionError("live verification forbidden")))
        self.enterContext(patch("semantic_rerank.release_ollama_memory", side_effect=AssertionError("live reranking forbidden")))

    @staticmethod
    def passage(document, identity, page):
        return {"passage_id": identity, "document_id": document["id"], "document_title": document["title"],
                "source_url": document["url"], "pdf_page": page, "text": "Ordinary passage text."}

    def services(self):
        return SimpleNamespace(
            rank=Mock(return_value=[self.ranked]),
            scope_ranked_results=Mock(wraps=scope_ranked_results),
            section_aware_rank=Mock(wraps=section_aware_rank),
            select_candidates=Mock(wraps=select_candidates),
            semantic_rerank=Mock(side_effect=lambda q, c: (c, {"model": "mock"})),
            generate=Mock(side_effect=lambda m, q, p, **kw: ("Synthetic answer.", p[:1])),
            verify_answer=Mock(return_value=True), asks_for_number=Mock(return_value=False),
            ABSTAIN=answer.ABSTAIN, sleep=Mock())

    def production(self, question, services, configuration="R03"):
        corpus = [p for p, _ in self.ranked]
        with ExitStack() as stack:
            for name in ("rank", "scope_ranked_results", "section_aware_rank", "select_candidates",
                         "semantic_rerank", "generate", "verify_answer", "asks_for_number"):
                stack.enter_context(patch.object(pipeline, name, getattr(services, name)))
            result = pipeline.ask(question, corpus, configuration=configuration)
        self.assertIs(services.rank.call_args.args[0], corpus)
        return result

    @staticmethod
    def benchmark(question=QUESTION, **extra):
        return {"question_id": "synthetic-evaluation-only", "question": question,
                "category": "synthetic", "answerable": True, "document_id": "reference-only",
                "pdf_page": 99, "reference_answer": "SECRET-reference", **extra}

    def assert_global(self, question, status=None):
        selected, diagnostic = scope_ranked_results(question, self.ranked)
        self.assertIs(selected, self.ranked)
        self.assertEqual(diagnostic["excluded_count"], 0)
        self.assertIsNone(diagnostic["target_document_id"])
        if status:
            self.assertEqual(diagnostic["status"], status)

    def test_unique_khmer_titles(self):
        for title in (KHMER_TITLE, "ផែនការសកម្មភាពអប់រំបរិយាបន្ន"):
            with self.subTest(title=title):
                selected, diagnostic = scope_ranked_results("តើ" + title + " មានអ្វីខ្លះ?", self.ranked)
                self.assertEqual(selected, self.ranked[1:])
                self.assertEqual(diagnostic["status"], "resolved")
                self.assertEqual(diagnostic["target_document_id"], self.target["id"])

    def test_unique_english_titles_from_registry(self):
        for document in self.registry:
            with self.subTest(document=document["id"]):
                passage = self.passage(document, "synthetic", 1)
                selected, diagnostic = scope_ranked_results(document["title"], [(passage, 0.5)])
                self.assertEqual(selected, [(passage, 0.5)])
                self.assertEqual(diagnostic["target_document_id"], document["id"])

    def test_khmer_digits_unicode_whitespace_and_dash_variants(self):
        for period in ("២០២៤-២០២៨", "２０２４—２０２８", "២០២4 − 202៨", "2024‑2028"):
            with self.subTest(period=period):
                selected, diagnostic = scope_ranked_results(f"{KHMER_TITLE}\u200b ឆ្នាំ{period}", self.ranked)
                self.assertEqual(selected, self.ranked[1:])
                self.assertEqual(diagnostic["status"], "resolved")
        selected, _ = scope_ranked_results("ＡＣＴＩＯＮ\u00a0ＰＬＡＮ on Inclusive Education 2024–2028", self.ranked)
        self.assertEqual(selected, self.ranked[1:])

    def test_correct_explicit_publication_period(self):
        for suffix in (" 2024–2028", " publication period 2024-2028", " document period: 2024-2028", " (2024-2028)"):
            with self.subTest(suffix=suffix):
                self.assertEqual(scope_ranked_results(ENGLISH_TITLE + suffix, self.ranked)[0], self.ranked[1:])

    def test_conflicting_explicit_publication_period_blocks_substitution(self):
        for suffix in (" 2020-2023", " ឆ្នាំ២០២៤-២០៣០", " (2020–2023)", " publication period: 2030-2024"):
            with self.subTest(suffix=suffix):
                selected, diagnostic = scope_ranked_results(ENGLISH_TITLE + suffix, self.ranked)
                self.assertEqual(selected, [])
                self.assertEqual(diagnostic["status"], "version_conflict")
                self.assertEqual(diagnostic["target_document_id"], self.target["id"])

    def test_generic_topic_is_not_scope(self):
        for question in ("Inclusive education budgets", "តើការអប់រំបរិយាបន្នមានថវិកាប៉ុន្មាន?", "Education strategy"):
            with self.subTest(question=question):
                self.assert_global(question, "unscoped")

    def test_publication_period_alone_is_not_scope(self):
        self.assert_global("តើថវិកាឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មាន?", "unscoped")

    def test_multiple_document_references_preserve_global(self):
        self.assert_global(ENGLISH_TITLE + " and Education Strategic Plan", "multiple_documents")

    def test_comparison_exclusion_and_ambiguous_references_preserve_global(self):
        for phrase in ("Compare ", "Difference from ", "Except ", "Excluding ", "Not ", "Without ",
                       "Maybe ", "Either ", "Which document: ", "Which version: ",
                       "ប្រៀបធៀប ", "លើកលែង ", "មិនមែន "):
            with self.subTest(phrase=phrase):
                self.assert_global(phrase + ENGLISH_TITLE, "uncertain")
        for tail in (" or another plan", " ឬឯកសារផ្សេង", " instead", " versus an unknown policy", " differs from an earlier plan"):
            with self.subTest(tail=tail):
                self.assert_global(ENGLISH_TITLE + tail, "uncertain")

    def test_unsupported_attached_version_is_uncertain(self):
        for suffix in (" 2020", " edition 3", " (version 2)", " ឆ្នាំ២០២៤"):
            with self.subTest(suffix=suffix):
                self.assert_global(ENGLISH_TITLE + suffix, "uncertain")

    def test_review_similarity_exclusion_and_contractions_preserve_global(self):
        for question in (
            f"How is {ENGLISH_TITLE} similar to the national policy?",
            f"Ignore {ENGLISH_TITLE}; use the national policy.",
            f"Don't use {ENGLISH_TITLE}; use the national policy.",
            f"Don’t use {ENGLISH_TITLE}; use the national policy.",
            f"Omit {ENGLISH_TITLE} from the evidence.",
            f"Never use {ENGLISH_TITLE}.",
            f"កុំយក{KHMER_TITLE}",
        ):
            with self.subTest(question=question):
                self.assert_global(question, "uncertain")

    def test_review_punctuation_associated_periods_are_validated(self):
        for separator in (", ", "; ", ": ", "។ "):
            with self.subTest(separator=separator):
                question = ENGLISH_TITLE + separator + "publication period 2020-2023"
                selected, diagnostic = scope_ranked_results(question, self.ranked)
                self.assertEqual(selected, [])
                self.assertEqual(diagnostic["status"], "version_conflict")
                valid = question.replace("2020-2023", "2024-2028")
                self.assertEqual(scope_ranked_results(valid, self.ranked)[0], self.ranked[1:])

    def test_review_trailing_question_versions_are_not_ignored(self):
        for suffix in (", edition 2", " (Khmer), version 2", "; revision 3"):
            with self.subTest(suffix=suffix):
                self.assert_global(ENGLISH_TITLE + " 2024-2028" + suffix, "uncertain")
        selected, diagnostic = scope_ranked_results(
            ENGLISH_TITLE + " 2024-2028 (Khmer), publication period 2030-2035", self.ranked)
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic["status"], "version_conflict")

    def test_review_conflicting_and_unsupported_title_version_tails_reject(self):
        for suffix in (", publication period 2030-2035", " edition 2", "; version 3", " (2030-2035)"):
            with self.subTest(suffix=suffix):
                passage = {**self.good, "document_title": self.target["title"] + suffix}
                self.assertEqual(scope_ranked_results(QUESTION, [(passage, 1.0)])[0], [])

    def test_review_valid_title_annotations_preserve_identity(self):
        for title in (self.target["title"], self.target["title"] + ", publication period 2024-2028",
                      ENGLISH_TITLE + " (2024-2028) (Khmer)"):
            with self.subTest(title=title):
                passage = {**self.good, "document_title": title}
                selected, diagnostic = scope_ranked_results(QUESTION, [(passage, 1.0)])
                self.assertEqual(selected, [(passage, 1.0)])
                self.assertEqual(diagnostic["status"], "resolved")

    def test_observation_year_is_not_a_conflicting_publication_period(self):
        selected, diagnostic = scope_ranked_results(ENGLISH_TITLE + " 2024-2028 for year 2025", self.ranked)
        self.assertEqual(diagnostic["status"], "resolved")
        self.assertEqual(selected, self.ranked[1:])

    def test_conflicting_document_id_is_rejected(self):
        for identity in (self.other["id"], "unregistered", None, []):
            with self.subTest(identity=identity):
                passage = {**self.good, "document_id": identity}
                self.assertEqual(scope_ranked_results(QUESTION, [(passage, 1.0)])[0], [])

    def test_conflicting_or_unknown_title_is_rejected(self):
        for title in (self.other["title"], "Unknown document", self.target["title"] + " Education Strategic Plan 2024-2028"):
            with self.subTest(title=title):
                self.assertEqual(scope_ranked_results(QUESTION, [({**self.good, "document_title": title}, 1.0)])[0], [])

    def test_conflicting_registered_title_version_is_rejected(self):
        passage = {**self.good, "document_title": self.target["title"].replace("2028", "2030")}
        self.assertEqual(scope_ranked_results(QUESTION, [(passage, 1.0)])[0], [])

    def test_conflicting_recognized_url_is_rejected(self):
        for url in (self.other["url"], self.other["download_url"]):
            with self.subTest(url=url):
                self.assertEqual(scope_ranked_results(QUESTION, [({**self.good, "source_url": url}, 1.0)])[0], [])
        valid = {**self.good, "source_url": self.target["download_url"]}
        self.assertEqual(scope_ranked_results(QUESTION, [(valid, 1.0)])[0], [(valid, 1.0)])

    def test_missing_or_malformed_passage_identity_is_rejected(self):
        for change in ({"document_title": None}, {"document_title": []}, {"document_title": ENGLISH_TITLE},
                       {"source_url": []}, {"source_url": "invalid"}, {"document_id": None}):
            with self.subTest(change=change):
                self.assertEqual(scope_ranked_results(QUESTION, [({**self.good, **change}, 1.0)])[0], [])
        for field in ("document_id", "document_title"):
            passage = {k: v for k, v in self.good.items() if k != field}
            self.assertEqual(scope_ranked_results(QUESTION, [(passage, 1.0)])[0], [])

    def test_missing_or_unknown_url_does_not_override_strong_identity(self):
        for url in (None, "https://example.invalid/unrecognized"):
            with self.subTest(url=url):
                passage = {**self.good, "source_url": url}
                self.assertEqual(scope_ranked_results(QUESTION, [(passage, 1.0)])[0], [(passage, 1.0)])

    def test_missing_registry_preserves_global(self):
        with patch.object(document_scope, "REGISTRY_PATH", ROOT / "data/nonexistent-registry.json"):
            self.assert_global(QUESTION, "registry_unavailable")

    def test_malformed_registry_preserves_global(self):
        for rows in (None, {}, [None], [{"id": "x"}], [self.target, self.target],
                     [{**self.target, "title": "Action Plan on Inclusive Education 2030-2024"}],
                     [{**self.target, "url": []}], [{**self.target, "download_url": "invalid"}]):
            with self.subTest(rows=rows), patch.object(Path, "read_text", return_value=json.dumps(rows)):
                self.assert_global(QUESTION)
        with patch.object(Path, "read_text", return_value="invalid json"):
            self.assert_global(QUESTION, "registry_unavailable")

    def test_dynamic_registry_identity_and_period_are_reused(self):
        document = {"id": "custom-plan", "title": "Community Support Plan 2031–2035 (Khmer)", "url": "https://example.invalid/plan"}
        passage = self.passage(document, "custom", 1)
        with patch.object(Path, "read_text", return_value=json.dumps([document])):
            selected, diagnostic = scope_ranked_results("Community Support Plan 2031-2035", [(passage, 0.1)])
        self.assertEqual(selected, [(passage, 0.1)])
        self.assertEqual(diagnostic["target_document_id"], document["id"])

    def test_indistinguishable_registered_versions_preserve_global(self):
        rows = [self.target, {**self.target, "id": "other-version", "title": self.target["title"].replace("2028", "2030")}]
        with patch.object(Path, "read_text", return_value=json.dumps(rows)):
            self.assert_global(QUESTION, "multiple_documents")

    def test_explicit_target_without_valid_passages_stays_empty(self):
        selected, diagnostic = scope_ranked_results(QUESTION, [self.ranked[0]])
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic["status"], "resolved")
        self.assertEqual(diagnostic["reason"], "no_valid_target_passages")
        self.assertEqual((diagnostic["input_count"], diagnostic["retained_count"], diagnostic["excluded_count"]), (1, 0, 1))

    def test_scores_objects_relative_order_and_input_are_preserved(self):
        before = deepcopy(self.ranked)
        selected, diagnostic = scope_ranked_results(QUESTION, self.ranked)
        self.assertEqual(self.ranked, before)
        self.assertEqual(selected, self.ranked[1:])
        for actual, original in zip(selected, self.ranked[1:]):
            self.assertIs(actual, original)
            self.assertIs(actual[0], original[0])
            self.assertIs(actual[1], original[1])
        self.assertEqual((diagnostic["input_count"], diagnostic["retained_count"], diagnostic["excluded_count"]), (3, 2, 1))
        json.dumps(diagnostic, allow_nan=False)

    def test_empty_ranked_input_has_resolved_empty_diagnostics(self):
        selected, diagnostic = scope_ranked_results(QUESTION, [])
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic["retained_count"], 0)
        self.assertEqual(diagnostic["status"], "resolved")

    def test_r01_and_r03_order_full_corpus_input_and_scope_integration(self):
        for configuration in ("R01", "R03"):
            with self.subTest(configuration=configuration):
                services = self.services()
                calls = Mock()
                for name in ("rank", "scope_ranked_results", "section_aware_rank", "select_candidates", "semantic_rerank", "generate", "verify_answer"):
                    calls.attach_mock(getattr(services, name), name)
                result = self.production(QUESTION, services, configuration)
                services.rank.assert_called_once_with([p for p, _ in self.ranked], [QUESTION], backend="hybrid")
                services.scope_ranked_results.assert_called_once_with(QUESTION, self.ranked)
                services.section_aware_rank.assert_called_once_with(QUESTION, self.ranked[1:])
                self.assertEqual([c[0] for c in calls.mock_calls if "." not in c[0]],
                    ["rank", "scope_ranked_results", "section_aware_rank", "select_candidates"]
                    + (["semantic_rerank"] if configuration == "R03" else []) + ["generate", "verify_answer"])
                self.assertEqual(result["candidates"], self.ranked[1:])
                self.assertIs(result["evidence"][0], self.good)
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["document_scope"]["target_document_id"], self.target["id"])
                self.assertEqual(services.generate.call_args.kwargs, {"enhanced": configuration == "R03"})

    def test_unscoped_production_retains_original_selection(self):
        services = self.services()
        result = self.production("How can schools help children?", services)
        services.section_aware_rank.assert_called_once_with("How can schools help children?", self.ranked)
        self.assertIs(services.section_aware_rank.call_args.args[1], self.ranked)
        self.assertEqual(result["candidates"], select_candidates(self.ranked))
        self.assertEqual(result["document_scope"]["status"], "unscoped")

    def test_empty_resolved_production_scope_skips_all_downstream_services(self):
        for configuration in ("R01", "R03"):
            with self.subTest(configuration=configuration):
                services = self.services()
                services.rank.return_value = [[self.ranked[0]]]
                result = self.production(QUESTION, services, configuration)
                self.assertEqual(result["answer"], answer.ABSTAIN)
                self.assertEqual(result["status"], "abstained")
                self.assertEqual(result["sources"], [])
                for name in ("section_aware_rank", "select_candidates", "semantic_rerank", "generate", "verify_answer"):
                    getattr(services, name).assert_not_called()

    def test_conflicting_version_production_abstains_without_models(self):
        services = self.services()
        result = self.production(ENGLISH_TITLE + " 2020-2023", services)
        self.assertEqual(result["document_scope"]["status"], "version_conflict")
        self.assertEqual(result["answer"], answer.ABSTAIN)
        services.semantic_rerank.assert_not_called()
        services.generate.assert_not_called()
        services.verify_answer.assert_not_called()

    def test_e01_preserves_global_diagnostics_and_scopes_before_section_ranking(self):
        services = self.services()
        record = runner.run_question(self.benchmark(), "E01", [p for p, _ in self.ranked], services=services)
        attempt = record["transport_attempts"][0]
        self.assertEqual(attempt["ranked_ids"], [p["passage_id"] for p, _ in self.ranked])
        self.assertEqual([m["score"] for m in attempt["ranked_metadata"]], [s for _, s in self.ranked])
        self.assertEqual(attempt["scoped_ranked_ids"], ["target-one", "target-two"])
        self.assertEqual(attempt["section_ranked_ids"], ["target-one", "target-two"])
        self.assertEqual(len(attempt["candidates"]), 2)
        self.assertEqual(len(attempt["reranked_candidates"]), 2)
        services.section_aware_rank.assert_called_once_with(QUESTION, self.ranked[1:])
        services.rank.assert_called_once_with([p for p, _ in self.ranked], [QUESTION], backend="hybrid")
        self.assertEqual(attempt["document_scope"]["status"], "resolved")

    def test_e01_empty_scope_is_controlled_abstention(self):
        for question, status in ((QUESTION, "resolved"), (ENGLISH_TITLE + " 2020-2023", "version_conflict")):
            with self.subTest(status=status):
                services = self.services()
                services.rank.return_value = [[self.ranked[0]]]
                record = runner.run_question(self.benchmark(question), "E01", [self.unrelated], services=services)
                attempt = record["transport_attempts"][0]
                self.assertEqual(record["status"], "abstained")
                self.assertEqual(record["final_answer"], answer.ABSTAIN)
                self.assertEqual(record["abstention_reason"], "document_scope_empty")
                self.assertEqual(attempt["document_scope"]["status"], status)
                self.assertEqual(attempt["generation_calls"], [])
                self.assertEqual(attempt["verifier"]["reason"], "document_scope_empty")
                self.assertEqual(attempt["stages"]["reranking"]["status"], "skipped")
                for name in ("section_aware_rank", "select_candidates", "semantic_rerank", "generate", "verify_answer"):
                    getattr(services, name).assert_not_called()
                services.sleep.assert_not_called()

    def test_e02_and_e03_bypass_scope_and_preserve_evidence(self):
        for configuration in ("E02", "E03"):
            with self.subTest(configuration=configuration):
                services = self.services()
                services.scope_ranked_results.side_effect = AssertionError("oracle retrieval forbidden")
                passages = [self.good, self.unrelated]
                before = deepcopy(passages)
                record = runner.run_question(self.benchmark(), configuration, passages, services=services)
                services.rank.assert_not_called()
                services.scope_ranked_results.assert_not_called()
                services.semantic_rerank.assert_not_called()
                self.assertEqual(services.generate.call_args.args[2], passages)
                self.assertEqual(passages, before)
                self.assertIsNone(record["transport_attempts"][0]["document_scope"])
                self.assertEqual(record["transport_attempts"][0]["scoped_ranked_ids"], [])

    def test_production_service_boundary_exports_shared_helper(self):
        self.assertIs(runner._production_services().scope_ranked_results, pipeline.scope_ranked_results)

    def test_legacy_service_injection_uses_shared_helper(self):
        services = self.services()
        del services.scope_ranked_results
        record = runner.run_question(self.benchmark(), "E01", [p for p, _ in self.ranked], services=services)
        self.assertEqual(record["transport_attempts"][0]["document_scope"]["status"], "resolved")
        self.assertEqual(record["status"], "answered")

    def test_transport_retry_repeats_full_corpus_rank_and_scope(self):
        services = self.services()
        services.generate.side_effect = [URLError("synthetic"), ("Synthetic answer.", [self.good])]
        record = runner.run_question(self.benchmark(), "E01", [p for p, _ in self.ranked], services=services)
        self.assertEqual(record["status"], "answered")
        self.assertEqual(services.rank.call_count, 2)
        self.assertEqual(services.scope_ranked_results.call_count, 2)
        self.assertTrue(record["transport_attempts"][0]["retry"]["will_retry"])
        services.sleep.assert_called_once_with(1)

    def test_benchmark_references_never_enter_scope_resolution(self):
        services = self.services()
        passage = {**self.good, "reference_answer": "SECRET-passage", "expected_numeric_value": "SECRET-number"}
        services.rank.side_effect = lambda passages, questions, backend: [[(p, 1.0) for p in passages]]
        item = self.benchmark(expected_numeric_value="SECRET-reference-number", expected_unit="SECRET-unit",
                              supporting_excerpt="SECRET-excerpt")
        record = runner.run_question(item, "E01", [passage, self.unrelated], services=services)
        self.assertNotIn("SECRET", repr(services.scope_ranked_results.call_args))
        self.assertNotIn("reference-only", repr(services.scope_ranked_results.call_args))
        self.assertEqual(record["transport_attempts"][0]["document_scope"]["target_document_id"], self.target["id"])
        self.assertEqual(len(services.scope_ranked_results.call_args.args), 2)

    def test_new_fingerprint_coverage_preserves_existing_entries(self):
        artifacts = runner.load_artifacts()
        plan = runner.make_plan(artifacts, ["E03"], [artifacts["questions"][0]["question_id"]])
        historical = json.loads(REPORT.read_text(encoding="utf-8"))["plan"]["implementation_fingerprints"]
        fingerprints = plan["implementation_fingerprints"]
        self.assertEqual(set(fingerprints), set(historical) | {"src/document_scope.py", "src/monetary_extraction.py", "data/sources.json"})
        for name in fingerprints:
            self.assertEqual(fingerprints[name], runner._hash(ROOT / name))

    def test_frozen_recorded_score_replay_primary_coverage_and_purity(self):
        rows = offline_replay()
        self.assertEqual(len(rows), 5)
        for row in rows:
            with self.subTest(question=row["question_id"]):
                self.assertTrue(row["target_correct"])
                self.assertEqual(row["scope"]["status"], "resolved")
                self.assertEqual(row["target_candidates"], row["candidate_count"])
                self.assertEqual(row["candidate_count"], 10)
                self.assertEqual(row["scoped_expected_assignments"], row["expected_assignments"])
                self.assertTrue(row["primary_hit_at_10"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
