"""Controlled-runner integration and persistence tests; inference is mocked."""

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from evaluation import oracle_experiment as runner
import answer as production_answer
import pipeline


class TestOracleExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = runner.load_artifacts()
        cls.benchmark = runner._jsonl(ROOT / "evaluation/development-questions-v2.jsonl")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="oracle-runner-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "data/processed/experiments/result.json"
        self.passages = [{"passage_id": f"synthetic-{i}", "document_id": "synthetic-doc",
            "document_title": "Synthetic document", "source_url": "https://example.invalid/source",
            "pdf_page": i + 1, "text": "៨% លើអំណាន។"} for i in range(12)]
        corpus = self.root / "data/processed/passages.jsonl"
        corpus.parent.mkdir(parents=True)
        corpus.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in self.passages) + "\n", encoding="utf-8")
        self.services = self.make_services()
        stack = self.enterContext(ExitStack())
        # A missing mock must fail locally instead of reaching Ollama/services.
        stack.enter_context(patch("answer.urlopen", side_effect=AssertionError("live generation forbidden")))
        stack.enter_context(patch("verify.urlopen", side_effect=AssertionError("live verification forbidden")))
        stack.enter_context(patch("semantic_rerank.release_ollama_memory", side_effect=AssertionError("live reranking forbidden")))
        stack.enter_context(patch.object(runner, "_production_services", side_effect=AssertionError("unexpected production loading")))

    def make_services(self):
        return SimpleNamespace(
            rank=Mock(side_effect=lambda passages, questions, backend: [[(p, float(12 - i)) for i, p in enumerate(passages)]]),
            section_aware_rank=Mock(side_effect=lambda question, ranked: ranked),
            select_candidates=Mock(side_effect=lambda ranked, top_k: ranked[:top_k]),
            semantic_rerank=Mock(side_effect=lambda question, candidates: (list(reversed(candidates)), {"model": "mock-reranker"})),
            generate=Mock(side_effect=self.fake_generate), verify_answer=Mock(return_value=True),
            asks_for_number=Mock(return_value=True), ABSTAIN=production_answer.ABSTAIN, sleep=Mock(),
        )

    @staticmethod
    def fake_generate(model, question, passages, enhanced=True, diagnostics=None):
        if diagnostics is not None:
            diagnostics.extend([
                {"event": "context_filtered", "passages": [{"passage_id": p["passage_id"], "text": p["text"]} for p in passages]},
                {"event": "model_response", "attempt": 1, "raw_response": '{"answer":"៨%"}'},
                {"event": "response_parsed", "attempt": 1, "parsed_response": {"answer": "៨%"}},
                {"event": "generation_finished", "status": "success", "attempts": 1, "abstention_reason": None},
            ])
        return "៨%", passages[:1]

    def plan(self, configurations=("E03",), count=2, ids=None, **kwargs):
        selected = ids if ids is not None else [q["question_id"] for q in self.artifacts["questions"][:count]]
        return runner.make_plan(self.artifacts, configurations, selected, root=self.root, **kwargs)

    def run_plan(self, plan, **kwargs):
        return runner.run_experiment(plan, self.artifacts, self.output, root=self.root,
                                     services=self.services, **kwargs)

    def rows(self):
        return deepcopy(self.benchmark), [deepcopy(r) for r in self.artifacts["oracles"]["E02"].values()], [deepcopy(r) for r in self.artifacts["oracles"]["E03"].values()]

    def question(self, **changes):
        return {"question_id": "synthetic-question", "question": "តើអំណានមានប៉ុន្មានភាគរយ?",
                "category": "numerical", "answerable": True, "reference_answer": "៨%",
                "document_id": "synthetic-doc", "pdf_page": 1, "source_pages": [1], **changes}

    def test_frozen_artifact_integrity_and_counts(self):
        self.assertEqual(len(self.artifacts["questions"]), 30)
        self.assertEqual(sum(len(r["passages"]) for r in self.artifacts["oracles"]["E02"].values()), 32)
        self.assertEqual(sum(len(r["passages"]) for r in self.artifacts["oracles"]["E03"].values()), 30)
        for name in self.artifacts["fingerprints"]:
            destination = self.root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        self.assertEqual(runner.load_artifacts(self.root)["fingerprints"], self.artifacts["fingerprints"])
        with (self.root / "evaluation/oracle-ocr-evidence-v1.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            runner.load_artifacts(self.root)

    def test_duplicate_and_missing_benchmark_questions(self):
        for mutation in ("duplicate", "missing", "unlabelled"):
            with self.subTest(mutation=mutation):
                benchmark, e02, e03 = self.rows()
                if mutation == "duplicate":
                    benchmark.append(deepcopy(benchmark[0]))
                elif mutation == "missing":
                    benchmark.pop(0)
                else:
                    benchmark[0]["answerable"] = None
                with self.assertRaises(ValueError):
                    runner.validate_records(benchmark, e02, e03)

    def test_matching_oracle_coverage_and_unique_ids(self):
        for configuration, mutation in (("E02", "missing"), ("E03", "missing"), ("E03", "duplicate")):
            with self.subTest(configuration=configuration, mutation=mutation):
                benchmark, e02, e03 = self.rows()
                rows = e02 if configuration == "E02" else e03
                rows.pop() if mutation == "missing" else rows.append(deepcopy(rows[0]))
                with self.assertRaises(ValueError):
                    runner.validate_records(benchmark, e02, e03)

    def test_invalid_empty_evidence_and_provenance_rejected(self):
        for mutation in ("empty", "passage_ids", "document", "page", "source", "original", "source_pages", "ocr"):
            with self.subTest(mutation=mutation):
                benchmark, e02, e03 = self.rows()
                if mutation == "empty":
                    e02[0]["passages"] = []
                elif mutation == "passage_ids":
                    e02[0]["passage_ids"] = ["unknown"]
                elif mutation == "document":
                    e02[0]["passages"][0]["document_id"] = "wrong-document"
                elif mutation == "page":
                    e02[0]["passages"][0]["pdf_page"] = 999
                elif mutation == "source":
                    e02[0]["passages"][0]["source_url"] = ""
                elif mutation == "original":
                    e03[0]["passages"][0]["original_passage_ids"] = ["unknown"]
                elif mutation == "source_pages":
                    e03[0]["source_pages"] = [999]
                else:
                    e02[0]["ocr_text_modified"] = True
                with self.assertRaises(ValueError):
                    runner.validate_records(benchmark, e02, e03)

    def test_e01_reuses_r03_rank_selection_and_reranking_budgets(self):
        result = runner.run_question(self.question(), "E01", self.passages, services=self.services)
        self.services.rank.assert_called_once_with(self.passages, [self.question()["question"]], backend="hybrid")
        self.assertEqual(self.services.select_candidates.call_args.kwargs, {"top_k": 10})
        self.assertEqual(len(self.services.semantic_rerank.call_args.args[1]), 10)
        attempt = result["transport_attempts"][0]
        self.assertEqual(attempt["ranked_ids"], [p["passage_id"] for p in self.passages])
        self.assertEqual(attempt["initial_evidence_ids"], ["synthetic-9", "synthetic-8", "synthetic-7"])
        self.assertEqual(len(attempt["candidates"]), 10)
        self.assertEqual(len(attempt["reranked_candidates"]), 10)

    def test_e02_and_e03_bypass_retrieval_and_preserve_frozen_text(self):
        before = deepcopy(self.artifacts)
        for configuration in ("E02", "E03"):
            for q in (self.artifacts["questions"][0], self.artifacts["questions"][24]):
                with self.subTest(configuration=configuration, question=q["question_id"]):
                    passages = self.artifacts["oracles"][configuration][q["question_id"]]["passages"]
                    record = runner.run_question(q, configuration, passages, services=self.services)
                    self.assertEqual(self.services.generate.call_args.args[2], passages)
                    self.assertEqual(record["transport_attempts"][0]["initial_evidence"], passages)
                    self.assertEqual(record["transport_attempts"][0]["stages"]["retrieval"]["status"], "not_applicable")
        self.services.rank.assert_not_called()
        self.services.semantic_rerank.assert_not_called()
        self.assertEqual(self.artifacts, before)

    def test_equivalent_generation_and_verifier_settings_all_arms(self):
        for configuration in runner.CONFIGURATIONS:
            runner.run_question(self.question(), configuration, self.passages, services=self.services)
            args, kwargs = self.services.generate.call_args
            self.assertEqual(args[0], "qwen2.5:3b")
            self.assertIs(kwargs["enhanced"], True)
            self.assertIsInstance(kwargs["diagnostics"], list)
            self.assertEqual(self.services.verify_answer.call_args.args[0], "qwen2.5:3b")
        self.assertEqual(runner.SETTINGS["generation_options"], {"temperature": 0, "num_predict": 512})
        self.assertEqual(runner.SETTINGS["verification_options"], {"temperature": 0, "num_predict": 128})

    def test_reference_and_evaluation_fields_never_enter_inference(self):
        item = self.question(reference_answer="SECRET-REFERENCE", supporting_excerpt="SECRET-EXCERPT",
                             expected_numeric_value="SECRET-NUMBER", expected_unit="SECRET-UNIT")
        passages = deepcopy(self.passages)
        passages[0].update(reference_answer="SECRET-PASSAGE", expected_numeric_value="SECRET-METADATA")
        runner.run_question(item, "E01", passages, services=self.services)
        for name in ("rank", "section_aware_rank", "select_candidates", "semantic_rerank", "generate", "verify_answer"):
            self.assertNotIn("SECRET", repr(getattr(self.services, name).call_args_list), name)

    def test_generation_diagnostics_raw_parsed_context_and_timings(self):
        record = runner.run_question(self.question(), "E03", self.passages[:1], services=self.services)
        call = record["transport_attempts"][0]["generation_calls"][0]
        self.assertEqual(call["evidence_ids"], ["synthetic-0"])
        self.assertEqual([e["event"] for e in call["diagnostics"]],
                         ["context_filtered", "model_response", "response_parsed", "generation_finished"])
        for value in record["latency_seconds"].values():
            self.assertGreaterEqual(value, 0)

    def test_real_internal_retries_are_distinct_from_outer_fallback(self):
        self.services.generate = Mock(side_effect=production_answer.generate)
        self.services.asks_for_number = production_answer.asks_for_number
        payloads = [{"answer": text, "citations": ["P1"], "answerable": True}
                    for text in ("៩៩%", "៩៩%", "៩៩%", "៨%")]
        with patch("answer.urlopen", side_effect=[io.StringIO(json.dumps({"response": json.dumps(p, ensure_ascii=False)})) for p in payloads]) as transport:
            record = runner.run_question(self.question(), "E02", self.passages[:2], services=self.services)
        self.assertEqual(record["status"], "answered")
        self.assertEqual(len(record["transport_attempts"]), 1)
        calls = record["transport_attempts"][0]["generation_calls"]
        self.assertEqual([c["route"] for c in calls], ["initial", "numeric_abstention_fallback"])
        self.assertEqual([len(c["evidence"]) for c in calls], [2, 1])
        for call in calls:
            self.assertEqual([e["attempt"] for e in call["diagnostics"] if e["event"] == "attempt_started"], [1, 2])
            self.assertTrue(any(e["event"] == "retry" for e in call["diagnostics"]))
        self.assertEqual(transport.call_count, 4)
        self.services.sleep.assert_not_called()

    def test_outer_fallback_eligibility_matches_pipeline(self):
        for numeric, count, expected_calls in ((True, 2, 2), (True, 1, 1), (False, 2, 1)):
            with self.subTest(numeric=numeric, count=count):
                services = self.make_services()
                services.asks_for_number.return_value = numeric
                services.generate.side_effect = lambda *args, **kwargs: (services.ABSTAIN, [])
                record = runner.run_question(self.question(), "E02", self.passages[:count], services=services)
                self.assertEqual(services.generate.call_count, expected_calls)
                self.assertEqual(record["status"], "abstained")
                services.verify_answer.assert_not_called()

    def test_pre_and_post_verifier_acceptance_and_rejection(self):
        for supported in (True, False):
            with self.subTest(supported=supported):
                self.services.verify_answer.return_value = supported
                record = runner.run_question(self.question(), "E03", self.passages[:1], services=self.services)
                self.assertEqual(record["pre_verifier"]["answer"], "៨%")
                self.assertEqual(record["pre_verifier"]["sources"], self.passages[:1])
                self.assertEqual(record["numerical"]["pre_verifier"]["status"], "correct")
                verifier = record["transport_attempts"][0]["verifier"]
                self.assertEqual(verifier["execution"], "executed")
                self.assertEqual(verifier["outcome"], "passed" if supported else "failed")
                self.assertEqual(record["final_answer"], "៨%" if supported else self.services.ABSTAIN)
                if not supported:
                    self.assertEqual(record["final_sources"], [])
                    self.assertEqual(record["abstention_reason"], "verifier_rejected")
                    self.assertEqual(record["numerical"]["final"]["status"], "missing_value")

    def test_abstention_skips_verifier_and_retains_reason(self):
        def abstain(*args, diagnostics, **kwargs):
            diagnostics.append({"event": "generation_finished", "abstention_reason": "synthetic_validation_failure"})
            return self.services.ABSTAIN, []
        self.services.generate.side_effect = abstain
        record = runner.run_question(self.question(), "E03", self.passages[:1], services=self.services)
        self.services.verify_answer.assert_not_called()
        self.assertEqual(record["transport_attempts"][0]["verifier"]["outcome"], "skipped")
        self.assertEqual(record["abstention_reason"], "synthetic_validation_failure")

    def test_empty_source_verifier_precondition_is_not_applicable(self):
        self.services.generate.side_effect = lambda *args, **kwargs: ("៨%", [])
        self.services.verify_answer.return_value = False
        record = runner.run_question(self.question(), "E03", self.passages[:1], services=self.services)
        self.services.verify_answer.assert_called_once()
        self.assertEqual(record["transport_attempts"][0]["verifier"]["execution"], "not_applicable")
        self.assertEqual(record["status"], "abstained")

    def test_transport_retry_restarts_e01_and_keeps_both_attempts(self):
        calls = 0
        def generate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise URLError("synthetic connection failure")
            return self.fake_generate(*args, **kwargs)
        self.services.generate.side_effect = generate
        record = runner.run_question(self.question(), "E01", self.passages, services=self.services)
        self.assertEqual(record["status"], "answered")
        self.assertEqual(self.services.rank.call_count, 2)
        self.assertEqual(self.services.semantic_rerank.call_count, 2)
        self.services.sleep.assert_called_once_with(1)
        first, second = record["transport_attempts"]
        self.assertTrue(first["retry"]["will_retry"])
        self.assertEqual(first["generation_calls"][0]["status"], "error")
        self.assertEqual(first["initial_evidence_ids"], second["initial_evidence_ids"])

    def test_transport_http_retry_classification_and_exhaustion(self):
        for error, expected in ((HTTPError("http://local", 400, "bad", None, None), 1),
                                (HTTPError("http://local", 503, "busy", None, None), 2),
                                (TimeoutError("timeout"), 2), (ConnectionError("offline"), 2),
                                (ValueError("processing"), 1)):
            with self.subTest(error=type(error).__name__, expected=expected):
                services = self.make_services()
                services.generate.side_effect = error
                result = runner.run_question(self.question(), "E03", self.passages[:1], services=services)
                self.assertEqual(result["status"], "error")
                self.assertEqual(len(result["transport_attempts"]), expected)
                self.assertEqual(services.sleep.call_count, expected - 1)

    def test_late_errors_preserve_ranked_candidates_evidence_and_pre_answer(self):
        for stage in ("semantic_rerank", "generate", "verify_answer"):
            with self.subTest(stage=stage):
                services = self.make_services()
                getattr(services, stage).side_effect = RuntimeError("synthetic late failure")
                record = runner.run_question(self.question(), "E01", self.passages, services=services)
                attempt = record["transport_attempts"][0]
                self.assertEqual(record["status"], "error")
                self.assertEqual(len(attempt["ranked_ids"]), 12)
                self.assertEqual(len(attempt["candidates"]), 10)
                if stage != "semantic_rerank":
                    self.assertEqual(len(attempt["initial_evidence"]), 3)
                if stage == "verify_answer":
                    self.assertEqual(record["pre_verifier"]["answer"], "៨%")
                    self.assertEqual(attempt["verifier"]["execution"], "failed")
                self.assertEqual(record["error"]["type"], "RuntimeError")

    def test_section_selection_failure_preserves_retrieved_provenance(self):
        self.services.section_aware_rank.side_effect = RuntimeError("synthetic section failure")
        record = runner.run_question(self.question(), "E01", self.passages, services=self.services)
        attempt = record["transport_attempts"][0]
        self.assertEqual(len(attempt["ranked_metadata"]), len(self.passages))
        self.assertEqual(attempt["ranked_metadata"][0]["source_url"], self.passages[0]["source_url"])
        self.assertEqual(record["status"], "error")
        self.assertEqual(attempt["stages"]["retrieval"]["status"], "failed")

    def test_generation_exception_keeps_partial_diagnostics(self):
        def fail(*args, diagnostics, **kwargs):
            diagnostics.append({"event": "exception", "exception_type": "ValueError"})
            raise ValueError("synthetic parser failure")
        self.services.generate.side_effect = fail
        result = runner.run_question(self.question(), "E03", self.passages[:1], services=self.services)
        self.assertEqual(result["transport_attempts"][0]["generation_calls"][0]["diagnostics"][0]["event"], "exception")
        self.assertEqual(result["error"]["stage"], "generation")

    def test_numerical_integration_and_fixed_format_policy(self):
        self.services.generate.side_effect = lambda *args, **kwargs: ("១.៤១០ លានរៀល", args[2][:1])
        item = self.question(expected_numeric_value=1410, expected_unit="million_KHR")
        for configuration in runner.CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                record = runner.run_question(item, configuration, self.passages, services=self.services)
                for when in ("pre_verifier", "final"):
                    self.assertEqual(record["numerical"][when]["status"], "correct")
                    self.assertEqual(record["numerical"][when]["format_policy"], {"monetary_dot_thousands": True})

    def test_ambiguous_unsupported_and_evaluation_error_results_retained(self):
        cases = [("12,34,56 KHR", self.question(expected_numeric_value=1, expected_unit="KHR"), "ambiguous_format"),
                 ("៨%", self.question(category="multiple"), "unsupported"),
                 ("៨%", self.question(expected_numeric_value="invalid", expected_unit="percent"), "evaluation_error")]
        for text, item, expected in cases:
            with self.subTest(expected=expected):
                self.services.generate.side_effect = lambda *args, **kwargs: (text, args[2][:1])
                result = runner.run_question(item, "E03", self.passages[:1], services=self.services)
                self.assertEqual(result["numerical"]["final"]["status"], expected)
                self.assertIsNone(result["numerical"]["final"]["numeric_correct"])

    def test_citation_presence_document_page_absence_and_not_applicable(self):
        item = self.question()
        self.assertEqual(runner.evaluate_citations([], item)["status"], "no_citation")
        self.assertEqual(runner.evaluate_citations([], item, applicable=False)["status"], "not_applicable")
        self.assertEqual(runner.evaluate_citations(self.passages[:1], {})["status"], "not_applicable")
        for source, document, page in ((self.passages[0], True, True), (self.passages[1], True, False),
                                      ({**self.passages[0], "document_id": "wrong"}, False, False)):
            with self.subTest(document=document, page=page):
                result = runner.evaluate_citations([source], item)
                self.assertTrue(result["citation_present"])
                self.assertEqual(result["expected_document_match"], document)
                self.assertEqual(result["expected_page_match"], page)

    def test_reconstructed_budget_cross_page_provenance_is_preserved(self):
        q = next(q for q in self.artifacts["questions"] if len(q["source_pages"]) > 1)
        passages = self.artifacts["oracles"]["E03"][q["question_id"]]["passages"]
        result = runner.run_question(q, "E03", passages, services=self.services)
        citation = result["citations"]["final"]
        self.assertTrue(citation["expected_page_match"])
        self.assertTrue(citation["all_expected_source_pages_covered"])
        self.assertEqual(citation["citations"][0]["source_pages"], q["source_pages"])
        self.assertEqual(result["final_sources"][0]["original_passage_ids"], passages[0]["original_passage_ids"])
        header_only = {**passages[0], "pdf_page": q["source_pages"][0], "source_pages": [q["source_pages"][0]]}
        self.assertFalse(runner.evaluate_citations([header_only], q)["expected_page_match"])

    def test_cli_question_selection_and_no_model_dry_run(self):
        ids = [self.artifacts["questions"][i]["question_id"] for i in (0, 24)]
        # Exercise main's parser with the real runner and a root-bound wrapper.
        execute = runner.run_experiment
        plan_builder = runner.make_plan
        with patch.object(runner, "load_artifacts", return_value=self.artifacts), \
             patch.object(runner, "make_plan", side_effect=lambda a, c, q, order, **kw: plan_builder(a, c, q, order=order, root=self.root)), \
             patch.object(runner, "run_experiment", side_effect=lambda p, a, out, **kw: execute(p, a, out, root=self.root, **kw)), \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(runner.main(["--configuration", "all", "--question-ids", *ids,
                "--output", str(self.output), "--dry-run"]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["planned_records"], 6)
        self.assertFalse(result["models_invoked"])
        self.assertEqual(result["plan"]["question_ids"], ids)
        self.assertFalse(self.output.exists())
        self.services.rank.assert_not_called()
        self.services.generate.assert_not_called()

    def test_invalid_question_selection_and_configurations_rejected(self):
        ids = [q["question_id"] for q in self.artifacts["questions"]]
        for selected in ([ids[0], ids[0]], ["unknown"], [self.benchmark[-1]["question_id"]], []):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                self.plan(ids=selected)
        with self.assertRaises(ValueError):
            self.plan(("E04",))

    def test_configuration_major_and_question_major_order(self):
        for order in ("configuration", "question"):
            with self.subTest(order=order):
                plan = self.plan(runner.CONFIGURATIONS, order=order)
                path = self.output.with_name(order + ".json")
                report = runner.run_experiment(plan, self.artifacts, path, root=self.root, services=self.services)
                self.assertEqual([(r["configuration"], r["question_id"]) for r in report["records"]], runner._pairs(plan))
                self.assertEqual(report["status"], "completed")
                self.assertIn("oracle_metadata", report["records"][-1])

    def test_atomic_checkpoint_replacement_and_failure_preserve_old_file(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text('{"old": true}\n', encoding="utf-8")
        old = self.output.read_bytes()
        with patch.object(runner.os, "replace", side_effect=OSError("synthetic disk failure")):
            with self.assertRaises(OSError):
                runner.atomic_write(self.output, {"new": True})
        self.assertEqual(self.output.read_bytes(), old)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
        original_replace = os.replace
        with patch.object(runner.os, "replace", wraps=original_replace) as replace, \
             patch.object(runner.os, "fsync", wraps=os.fsync) as fsync:
            runner.atomic_write(self.output, {"new": True})
        replace.assert_called_once()
        fsync.assert_called_once()
        self.assertEqual(json.loads(self.output.read_text()), {"new": True})

    def interrupt_after_one(self, plan):
        count = 0
        def interrupted(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise KeyboardInterrupt()
            return self.fake_generate(*args, **kwargs)
        self.services.generate.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.run_plan(plan)
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(report["records"]), 1)
        self.assertFalse(self.output.with_name(self.output.name + ".lock").exists())
        return report

    def test_resume_compatible_incomplete_run_without_duplicate_calls(self):
        plan = self.plan()
        before = self.interrupt_after_one(plan)
        self.services = self.make_services()
        report = self.run_plan(plan, resume=True)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["records"][0], before["records"][0])
        self.assertEqual(self.services.generate.call_count, 1)
        self.assertEqual(len(report["records"]), 2)

    def test_resume_rejects_all_compatibility_changes(self):
        plan = self.plan()
        original = self.interrupt_after_one(plan)
        for field in ("artifact_fingerprints", "implementation_fingerprints", "settings", "configurations", "question_ids", "execution_order", "runtime"):
            with self.subTest(field=field):
                corrupt = deepcopy(original)
                corrupt["plan"][field] = {"changed": True}
                self.output.write_text(json.dumps(corrupt), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self.run_plan(plan, resume=True)

    def test_runtime_or_plan_drift_is_rejected_before_inference(self):
        plan = self.plan()
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://changed.invalid:11434"}):
            with self.assertRaisesRegex(ValueError, "Plan does not match"):
                self.run_plan(plan)
        changed = deepcopy(plan)
        changed["settings"]["model"] = "unapproved-model"
        with self.assertRaisesRegex(ValueError, "Plan does not match"):
            self.run_plan(changed)
        self.services.generate.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_duplicate_results_rejected_on_resume(self):
        plan = self.plan()
        report = self.interrupt_after_one(plan)
        report["records"].append(deepcopy(report["records"][0]))
        self.output.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_plan(plan, resume=True)

    def test_completed_output_is_protected_with_and_without_resume(self):
        plan = self.plan(count=1)
        self.run_plan(plan)
        before = self.output.read_bytes()
        calls = self.services.generate.call_count
        for resume in (False, True):
            with self.subTest(resume=resume), self.assertRaises((FileExistsError, ValueError)):
                self.run_plan(plan, resume=resume)
        self.assertEqual(self.output.read_bytes(), before)
        self.assertEqual(self.services.generate.call_count, calls)

    def test_foreign_lock_is_never_removed_and_output_paths_are_restricted(self):
        self.output.parent.mkdir(parents=True)
        lock = self.output.with_name(self.output.name + ".lock")
        lock.write_text("another-process", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_plan(self.plan())
        self.assertEqual(lock.read_text(), "another-process")
        for path in (self.root / "results.json", self.root / "data/processed/report.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                runner.run_experiment(self.plan(), self.artifacts, path, root=self.root, services=self.services)

    def test_error_results_are_checkpointed_instead_of_dropped(self):
        self.services.generate.side_effect = RuntimeError("synthetic failure")
        report = self.run_plan(self.plan(count=1))
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(report["records"]), 1)
        self.assertEqual(report["records"][0]["status"], "error")
        self.assertEqual(report["metrics"]["E03"]["error"]["numerator"], 1)

    def test_metric_denominators_scalar_coverage_errors_and_abstention(self):
        rows = self.artifacts["questions"]
        chosen = [rows[0], rows[1], rows[2], next(q for q in rows if q["category"] == "fact")]
        plan = self.plan(ids=[q["question_id"] for q in chosen])
        records = []
        for index, item in enumerate(chosen):
            services = self.make_services()
            if index == 1:
                services.generate.side_effect = RuntimeError("technical failure")
            if index == 3:
                services.generate.side_effect = lambda *a, **k: (services.ABSTAIN, [])
            passages = self.artifacts["oracles"]["E03"][item["question_id"]]["passages"]
            records.append(runner.run_question(item, "E03", passages, services=services))
        metric = runner.summarize(plan, records, rows)["E03"]
        self.assertEqual((metric["planned"], metric["processed"]), (4, 4))
        self.assertEqual(metric["answered"], {"numerator": 2, "denominator": 4, "rate": .5})
        self.assertEqual(metric["error"]["denominator"], 4)
        numeric = metric["numerical"]["final"]
        self.assertEqual(numeric["scalar_evaluation_coverage"], {"numerator": 1, "denominator": 2, "rate": .5})
        self.assertEqual(numeric["correct_scalar_results"]["denominator"], 2)
        self.assertEqual(numeric["status_distribution"], {"correct": 1, "not_evaluated_technical_error": 1, "unsupported": 1, "not_applicable": 1})
        self.assertIsNone(metric["semantic_accuracy"])
        partial = runner.summarize(plan, records[:1], rows)["E03"]
        self.assertEqual(partial["unprocessed"], 3)
        self.assertEqual(partial["answered"]["denominator"], 4)
        self.assertEqual(metric["latency_seconds"]["total"]["count"], 4)

    def test_complete_planned_coverage_required_and_duplicates_rejected(self):
        plan = self.plan(runner.CONFIGURATIONS, count=30)
        records = [{"configuration": c, "question_id": q, "status": "error"} for c, q in runner._pairs(plan)]
        self.assertEqual(len(records), 90)
        runner.check_coverage(plan, records)
        for invalid in (records[:-1], records + [records[0]], records + [{"configuration": "E04", "question_id": "unknown", "status": "answered"}]):
            with self.assertRaises(ValueError):
                runner.check_coverage(plan, invalid)

    def test_report_json_serialization_and_no_dry_run_file(self):
        plan = self.plan(runner.CONFIGURATIONS, count=1)
        dry = self.run_plan(plan, dry_run=True)
        self.assertEqual(json.loads(json.dumps(dry, allow_nan=False)), dry)
        self.assertFalse(self.output.exists())
        report = self.run_plan(plan)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), report)

    def test_mocked_e01_policy_matches_existing_pipeline_inference_calls(self):
        # Compare actual production orchestration to the runner. Diagnostic-only
        # kwargs are removed from the comparison; all model/evidence calls agree.
        for scenario in ("success", "fallback", "reject", "transport"):
            with self.subTest(scenario=scenario):
                traces = []
                for implementation in ("pipeline", "runner"):
                    services = self.make_services()
                    trace = []
                    call_count = 0
                    def generate(model, question, passages, enhanced=True, diagnostics=None):
                        nonlocal call_count
                        call_count += 1
                        trace.append(("generate", model, question, [p["passage_id"] for p in passages], enhanced))
                        if call_count == 1 and scenario == "transport":
                            raise URLError("offline")
                        if call_count == 1 and scenario == "fallback":
                            return services.ABSTAIN, []
                        return "៨%", passages[:1]
                    def verify(model, question, text, sources):
                        trace.append(("verify", model, question, text, [p["passage_id"] for p in sources]))
                        return scenario != "reject"
                    services.generate.side_effect = generate
                    services.verify_answer.side_effect = verify
                    if implementation == "runner":
                        result = runner.run_question(self.question(), "E01", self.passages, services=services)
                        outcome = (result["final_answer"], result["final_sources"])
                    else:
                        with ExitStack() as stack:
                            for name in ("rank", "section_aware_rank", "select_candidates", "semantic_rerank", "generate", "verify_answer", "asks_for_number"):
                                stack.enter_context(patch.object(pipeline, name, getattr(services, name)))
                            stack.enter_context(patch("pipeline.time.sleep", services.sleep))
                            result = pipeline.ask(self.question()["question"], self.passages, configuration="R03")
                        outcome = (result["answer"], result["sources"])
                    traces.append((trace, outcome, services.rank.call_count, services.semantic_rerank.call_count, services.sleep.call_count))
                self.assertEqual(traces[0], traces[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
