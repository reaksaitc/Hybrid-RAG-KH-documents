"""Monetary model-context regressions with mocked generation only."""

import hashlib
import io
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import answer
import pipeline

REAL_ASK_MODEL = answer.ask_model
QUESTION = ("តើថវិកាគ្រោងសម្រាប់យុទ្ធសាស្ត្រទី៧ នៃផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន "
            "ឆ្នាំ២០២៤-២០២៨ មានចំនួនប៉ុន្មានលានរៀល?")


def response(text="ថវិកាមាន ៧២៥ លានរៀល។", citations=None):
    return {"answer": text, "citations": ["P1"] if citations is None else citations, "answerable": True}


class TestMonetaryContextPreservation(unittest.TestCase):
    def setUp(self):
        registry = {r["id"]: r for r in json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))}
        self.document = registry["inclusive-education-action-plan"]
        self.other = registry["education-strategic-plan"]
        self.passage = {"passage_id": "synthetic-budget", "document_id": self.document["id"],
            "document_title": self.document["title"], "source_url": self.document["url"],
            "pdf_page": 42, "source_pages": [41, 42], "original_passage_ids": ["synthetic-original"],
            "text": ("យុទ្ធសាស្ត្រផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន\n"
                     "យុទ្ធសាស្ត្រ ៧ ៖ ជួយកុមារចូលរៀន។ ថវិកាគ្រោង (លានរៀល)៖ ៧២៥។\n"
                     "សេចក្តីពន្យល់បន្ថែម។")}
        self.enterContext(patch("answer.urlopen", side_effect=AssertionError("live inference forbidden")))
        self.model = self.enterContext(patch("answer.ask_model", side_effect=lambda *a, **k: response()))
        self.enterContext(patch("answer.extract_strategy_budget", return_value=None))

    @staticmethod
    def context_event(events):
        return next(e for e in events if e["event"] == "context_filtered")

    def generate(self, question=QUESTION, passages=None, **kwargs):
        events = []
        result = answer.generate("mock-model", question, [self.passage] if passages is None else passages,
                                 diagnostics=events, **kwargs)
        return result, events

    def test_full_monetary_text_strategy_amount_and_unit_reach_model(self):
        before = deepcopy(self.passage)
        with patch("answer.filter_passages", side_effect=AssertionError("monetary compression forbidden")):
            result, events = self.generate(enhanced=True)
        context = self.model.call_args.args[2]
        self.assertIs(context["P1"], self.passage)
        self.assertEqual(context["P1"]["text"], before["text"])
        for value in ("យុទ្ធសាស្ត្រ ៧", "៧២៥", "លានរៀល"):
            self.assertIn(value, context["P1"]["text"])
        self.assertEqual(result, (response()["answer"], [self.passage]))
        self.assertEqual(self.passage, before)
        event = self.context_event(events)
        self.assertEqual(event["status"], "applied")
        self.assertEqual(event["policy"], "preserve_full_monetary")
        self.assertEqual(event["passages"], [{"citation_id": "P1", "passage_id": self.passage["passage_id"], "text": before["text"]}])

    def test_all_existing_currency_patterns_trigger_preservation(self):
        for unit in ("KHR", "khr", "រៀល", "៛", "USD", "usd", "ដុល្លារ", "$"):
            with self.subTest(unit=unit):
                p = {**self.passage, "text": f"យុទ្ធសាស្ត្រ ៧ ៖ ថវិកា ៧២៥ {unit}។\nព័ត៌មានបន្ថែម។"}
                self.model.reset_mock()
                _, events = self.generate(f"តើថវិកាមានប៉ុន្មាន {unit}?", [p])
                self.assertEqual(self.model.call_args.args[2]["P1"]["text"], p["text"])
                self.assertEqual(self.context_event(events)["policy"], "preserve_full_monetary")

    def test_eligible_order_temporary_citations_and_provenance_are_preserved(self):
        second = {**deepcopy(self.passage), "passage_id": "synthetic-second"}
        rejected = {**self.passage, "text": "៧២៥"}
        passages = [rejected, second, self.passage]
        before = deepcopy(passages)
        self.model.side_effect = lambda *a, **k: response(citations=["P2"])
        result, events = self.generate(passages=passages)
        context = self.model.call_args.args[2]
        self.assertEqual(list(context), ["P1", "P2"])
        self.assertIs(context["P1"], second)
        self.assertIs(context["P2"], self.passage)
        self.assertIs(result[1][0], self.passage)
        self.assertEqual([p["passage_id"] for p in self.context_event(events)["passages"]],
                         [second["passage_id"], self.passage["passage_id"]])
        self.assertEqual(passages, before)

    def test_wrong_document_missing_currency_and_currency_mismatch_stay_excluded(self):
        wrong_document = {**self.passage, "document_id": self.other["id"], "document_title": self.other["title"],
                          "source_url": self.other["url"], "text": self.passage["text"] + " ឆ្នាំ2024-2028"}
        for rejected in (wrong_document, {**self.passage, "text": "ថវិកា ៧២៥។"},
                         {**self.passage, "text": "ថវិកា ៧២៥ USD។"}):
            with self.subTest(rejected=rejected):
                self.model.reset_mock()
                _, events = self.generate(passages=[rejected, self.passage])
                self.model.assert_called_once()
                self.assertEqual(list(self.model.call_args.args[2].values()), [self.passage])
                self.assertEqual(len(self.context_event(events)["passages"]), 1)
        self.model.reset_mock()
        self.generate(QUESTION.replace("លានរៀល", "USD"))
        self.model.assert_not_called()

    def test_observation_year_and_publication_period_constraints_stay_enforced(self):
        dated = {**self.passage, "text": self.passage["text"] + " ឆ្នាំ២០២៦"}
        _, events = self.generate(QUESTION + " សម្រាប់ឆ្នាំ២០២៦", [self.passage, dated])
        self.assertEqual(list(self.model.call_args.args[2].values()), [dated])
        self.assertEqual(self.context_event(events)["passages"][0]["text"], dated["text"])
        self.model.reset_mock()
        result, events = self.generate(QUESTION.replace("២០២៨", "២០៣០"), [dated])
        self.model.assert_not_called()
        self.assertEqual(result, (answer.ABSTAIN, []))
        self.assertEqual(events[-1]["abstention_reason"], "no_matching_evidence")

    def test_empty_eligible_evidence_does_not_call_model_or_filter(self):
        for passages in ([], [{**self.passage, "text": "៧២៥"}]):
            with self.subTest(passages=passages), patch("answer.filter_passages") as filtering:
                result, events = self.generate(passages=passages)
                self.assertEqual(result, (answer.ABSTAIN, []))
                self.assertEqual(events[-1]["abstention_reason"], "no_matching_evidence")
                self.assertFalse(any(e["event"] == "context_filtered" for e in events))
                filtering.assert_not_called()
        self.model.assert_not_called()

    def test_nonmonetary_numerical_questions_keep_existing_filtering(self):
        question = "តើលទ្ធផលមានប៉ុន្មានភាគរយ?"
        original = {**self.passage, "text": "លទ្ធផលមាន ៨%។ ព័ត៌មានបន្ថែម។"}
        filtered = {**original, "text": "លទ្ធផលមាន ៨%។"}
        self.model.side_effect = lambda *a, **k: response("៨%")
        with patch("answer.filter_passages", return_value=[filtered]) as filtering:
            result, events = self.generate(question, [original])
        filtering.assert_called_once_with(question, [original])
        self.assertEqual(self.model.call_args.args[2]["P1"]["text"], filtered["text"])
        self.assertIs(result[1][0], original)
        self.assertEqual(self.context_event(events)["policy"], "similarity_filter")

    def test_nonnumerical_monetary_questions_keep_existing_filtering(self):
        question = "តើថវិកា KHR ប្រើសម្រាប់អ្វី?"
        filtered = {**self.passage, "text": "ជួយកុមារចូលរៀន។"}
        self.model.side_effect = lambda *a, **k: response("ជួយកុមារចូលរៀន។")
        with patch("answer.filter_passages", return_value=[filtered]) as filtering:
            result, events = self.generate(question)
        filtering.assert_called_once_with(question, [self.passage])
        self.assertEqual(self.model.call_args.args[2]["P1"]["text"], filtered["text"])
        self.assertIs(result[1][0], self.passage)
        self.assertEqual(self.context_event(events)["policy"], "similarity_filter")

    def test_repeated_generation_enabled_or_disabled_diagnostics_does_not_mutate_input(self):
        passages = [self.passage]
        before = deepcopy(passages)
        for enhanced in (False, True):
            self.assertEqual(answer.generate("mock-model", QUESTION, passages, enhanced),
                             (response()["answer"], passages))
            self.assertEqual(self.model.call_args.args[2]["P1"]["text"], before[0]["text"])
        self.assertEqual(passages, before)

    def test_internal_retry_uses_same_full_context_and_existing_instruction(self):
        self.model.side_effect = [response("ថវិកាមាន ៩៩៩ លានរៀល។"), response()]
        result, events = self.generate(enhanced=True)
        self.assertEqual(result[0], response()["answer"])
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual([e["attempt"] for e in events if e["event"] == "attempt_started"], [1, 2])
        self.assertEqual(self.model.call_args_list[1].args[3], answer.UNSUPPORTED_RETRY + " " + answer.NUMERIC_FOCUSED_RETRY)
        for call in self.model.call_args_list:
            self.assertEqual(call.args[2]["P1"]["text"], self.passage["text"])

    def test_pipeline_numeric_abstention_fallback_preserves_full_context(self):
        second = {**deepcopy(self.passage), "passage_id": "synthetic-second"}
        evidence = [self.passage, second]
        ranked = [(p, 1.0) for p in evidence]
        rejected = {"answerable": False, "answer": "", "citations": []}
        self.model.side_effect = [rejected, rejected, response()]
        calls = []
        def generate(model, question, passages, enhanced=False):
            events = []
            result = answer.generate(model, question, passages, enhanced, diagnostics=events)
            calls.append((passages, events))
            return result
        with patch("pipeline.rank", return_value=[ranked]), \
             patch("pipeline.section_aware_rank", return_value=ranked), \
             patch("pipeline.select_candidates", return_value=ranked), \
             patch("pipeline.semantic_rerank", return_value=(ranked, {})), \
             patch("pipeline.generate", side_effect=generate), \
             patch("pipeline.verify_answer", return_value=True) as verifier:
            result = pipeline._ask_once(QUESTION, evidence, configuration="R03")
        self.assertEqual(result["status"], "answered")
        self.assertEqual([len(passages) for passages, _ in calls], [2, 1])
        self.assertEqual([len(c.args[2]) for c in self.model.call_args_list], [2, 2, 1])
        for passages, events in calls:
            context = self.context_event(events)
            self.assertEqual(context["policy"], "preserve_full_monetary")
            self.assertEqual([p["text"] for p in context["passages"]], [p["text"] for p in passages])
        verifier.assert_called_once()

    def test_diagnostic_context_matches_actual_mocked_http_prompt(self):
        self.model.side_effect = REAL_ASK_MODEL
        events = []
        with patch("answer.urlopen", return_value=io.StringIO(json.dumps({"response": json.dumps(response(), ensure_ascii=False)}))) as http:
            answer.generate("mock-model", QUESTION, [self.passage], diagnostics=events)
        prompt = json.loads(http.call_args.args[0].data)["prompt"]
        payload = json.loads(prompt.split("\n", 1)[1])
        event = self.context_event(events)
        self.assertEqual(payload["passages"], {p["citation_id"]: p["text"] for p in event["passages"]})
        self.assertEqual(payload["passages"]["P1"], self.passage["text"])
        self.assertTrue(any(e["event"] == "model_response" for e in events))
        json.dumps(events, allow_nan=False)

    def test_frozen_oracle_eligibility_and_complete_context_preservation(self):
        directory = ROOT / "evaluation"
        questions = {r["question_id"]: r["question"] for r in map(json.loads,
            (directory / "development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines())}
        total = 0
        for filename, expected in (("oracle-ocr-evidence-v1.jsonl", 0), ("oracle-verified-evidence-v1.jsonl", 5)):
            lookup = {r["question_id"]: r["passages"] for r in map(json.loads, (directory / filename).read_text(encoding="utf-8").splitlines())}
            eligible = 0
            for number in range(25, 30):
                key = f"independent-{number:03}"
                passages = lookup[key]
                before = deepcopy(passages)
                accepted = answer.matching_money_passages(questions[key], passages)
                eligible += bool(accepted)
                self.model.reset_mock()
                self.model.side_effect = lambda *a, **k: {"answerable": False, "answer": "", "citations": []}
                _, events = self.generate(questions[key], passages, enhanced=True)
                if expected:
                    self.assertEqual(self.model.call_count, 2)
                    for call in self.model.call_args_list:
                        self.assertEqual(list(call.args[2].values()), accepted)
                    actual = [p["text"] for p in self.context_event(events)["passages"]]
                    self.assertEqual(actual, [p["text"] for p in accepted])
                    for text in actual:
                        self.assertIn("យុទ្ធសាស្ត្រ", text)
                        self.assertRegex(text, r"ថវិកាគ្រោង \(លានរៀល\)៖\s*[០-៩0-9.,]+")
                    total += sum(map(len, actual))
                else:
                    self.model.assert_not_called()
                    self.assertEqual(events[-1]["abstention_reason"], "no_matching_evidence")
                self.assertEqual(passages, before)
            self.assertEqual(eligible, expected)
        self.assertEqual(total, 1037)

    def test_frozen_fingerprints_are_unchanged(self):
        directory = ROOT / "evaluation"
        oracle = json.loads((directory / "oracle-evidence-manifest-v1.json").read_text(encoding="utf-8"))
        development = json.loads((directory / "development-v2-manifest.json").read_text(encoding="utf-8"))
        for entry in [oracle["benchmark"], *oracle["configurations"].values(), oracle["source_review"],
                      development["historical_benchmark"], development["revised_benchmark"]]:
            self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
