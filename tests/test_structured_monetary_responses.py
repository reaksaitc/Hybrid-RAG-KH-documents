"""Strict response contracts and monetary formatting; no live inference."""

import hashlib
import inspect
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

QUESTION = "តើថវិកាមានប៉ុន្មានលានរៀល?"
VALID = "ថវិកាមាន ៧២៥ លានរៀល។"
REPORT = ROOT / "data/processed/oracle-experiments/p12-08-money-context-v1.json"


def response(text=VALID, **overrides):
    return {"answer": text, "citations": ["P1"], "answerable": True, **overrides}


class TestStructuredMonetaryResponses(unittest.TestCase):
    def setUp(self):
        self.passages = [{"passage_id": "synthetic-budget", "text": "ថវិកា ៧២៥ លានរៀល។"}]
        self.evidence = {"P1": self.passages[0]}
        self.http = self.enterContext(patch("answer.urlopen", side_effect=AssertionError("live inference forbidden")))

    def issue(self, text, question=QUESTION):
        return answer.numeric_issue(question, text, self.passages)

    def test_genuine_true_accepts_valid_answer_and_citations(self):
        result = answer.parse_result(response(), self.evidence, QUESTION)
        self.assertEqual(result, (VALID, self.passages))
        self.assertIs(result[1][0], self.passages[0])

    def test_false_always_rejects_correct_content(self):
        raw = response(answerable=False)
        self.assertIsNone(answer.parse_result(raw, self.evidence, QUESTION))
        self.assertEqual(answer._response_rejection(raw, self.evidence, QUESTION), "model_unanswerable")

    def test_string_missing_null_numeric_and_other_flags_rejected(self):
        for flag in ("true", "false", "True", "False", None, 1, 0, 1.0, [], {}):
            with self.subTest(flag=flag):
                raw = response(answerable=flag)
                self.assertIsNone(answer.parse_result(raw, self.evidence, QUESTION))
                self.assertEqual(answer._response_rejection(raw, self.evidence, QUESTION), "answerable_not_boolean_true")
        raw = response()
        del raw["answerable"]
        self.assertIsNone(answer.parse_result(raw, self.evidence, QUESTION))
        self.assertEqual(answer._response_rejection(raw, self.evidence, QUESTION), "missing_answerable")
        for raw in (None, [], "true", True):
            self.assertIsNone(answer.parse_result(raw, self.evidence, QUESTION))

    def test_invalid_answers_citations_and_unknown_ids_rejected(self):
        for text in (None, 725, True, [], {}, "", "   "):
            with self.subTest(text=text):
                self.assertIsNone(answer.parse_result(response(text), self.evidence, QUESTION))
        for citations in (None, "P1", {}, True, [], [1], ["P99"], ["P1", "P99"]):
            with self.subTest(citations=citations):
                self.assertIsNone(answer.parse_result(response(citations=citations), self.evidence, QUESTION))

    def test_citation_deduplication_order_and_input_preserved(self):
        second = {"passage_id": "synthetic-second", "text": "ព័ត៌មានផ្សេងទៀត។"}
        evidence = {**self.evidence, "P2": second}
        raw = response("  " + VALID + "  ", citations=["P2", "P1", "P2"])
        before = deepcopy(raw)
        result = answer.parse_result(raw, evidence, QUESTION)
        self.assertEqual(result, (VALID, [second, self.passages[0]]))
        self.assertEqual(raw, before)

    def test_language_percentage_exception_and_echo_protections_preserved(self):
        self.assertIsNone(answer.parse_result(response("725 million KHR"), self.evidence, QUESTION))
        self.assertIsNone(answer.parse_result(response("៧២៥"), self.evidence, QUESTION))
        self.assertIsNone(answer.parse_result(response(QUESTION), self.evidence, QUESTION))
        self.assertIsNotNone(answer.parse_result(response("៨%"), self.evidence, "តើអំណានមានប៉ុន្មានភាគរយ?"))

    def test_khmer_english_currency_scale_and_normalization_accept(self):
        examples = ["ថវិកា ៧២៥លានរៀល។", "ថវិកា 725 លាន រៀល។", "ថវិកា 725 million KHR។",
                    "ថវិកា 725 MILLION RIELS។", "ថវិកា ៧២៥\u200bលាន\u00a0រៀល។",
                    "ថវិកា ７２５ million ＫＨＲ។", "ថវិកា (million KHR): 725។"]
        for text in examples:
            with self.subTest(text=text):
                # Format normalization accepts full-width forms; numerical
                # token grounding deliberately retains its existing tokenizer.
                self.assertIsNone(answer._monetary_format_issue(QUESTION, text))
                if "７" not in text:
                    self.assertIsNone(self.issue(text))
        for unit in ("លានដុល្លារ", "million USD", "million US dollars", "million dollars", "million $"):
            self.assertIsNone(self.issue("ថវិកា 725 " + unit, QUESTION.replace("លានរៀល", "million USD")))

    def test_missing_currency_requires_unit_beside_amount(self):
        for text in ("ថវិកា ៧២៥។", "ថវិកា ៧២៥ លាន។", "ឯកតា លានរៀល។ ចម្លើយគឺ ៧២៥។"):
            with self.subTest(text=text):
                self.assertEqual(self.issue(text), answer.MONETARY_FORMAT_RETRIES["missing_monetary_currency"])

    def test_missing_requested_magnitude_rejected(self):
        for text in ("ថវិកា ៧២៥ រៀល។", "ថវិកា 725 KHR។", "ថវិកា 725 KHR និង 725 million KHR។"):
            with self.subTest(text=text):
                self.assertEqual(self.issue(text), answer.MONETARY_FORMAT_RETRIES["missing_monetary_magnitude"])
        self.assertIsNone(self.issue("ថវិកា 725 KHR។", QUESTION.replace("លានរៀល", "KHR")))

    def test_wrong_currency_or_magnitude_rejected(self):
        for text, reason in (("ថវិកា 725 million USD។", "mismatched_monetary_currency"),
                             ("ថវិកា 725 thousand KHR។", "mismatched_monetary_magnitude"),
                             ("ថវិកា 725 ពាន់លានរៀល។", "mismatched_monetary_magnitude"),
                             ("ថវិកា 725 million KHR និង 725 USD។", "mismatched_monetary_currency")):
            with self.subTest(text=text):
                self.assertEqual(self.issue(text), answer.MONETARY_FORMAT_RETRIES[reason])
        for requested, stated in (("ពាន់រៀល", "thousand KHR"), ("ពាន់លានរៀល", "billion KHR"),
                                   ("លានលានរៀល", "trillion KHR")):
            self.assertIsNone(self.issue("ថវិកា 725 " + stated, QUESTION.replace("លានរៀល", requested)))

    def test_unsupported_numbers_document_years_and_conversion_still_rejected(self):
        for text in ("ថវិកា 999 million KHR។", "ឆ្នាំ2024-2028 ថវិកា 725 million KHR។", "ថវិកា 725000000 KHR។"):
            with self.subTest(text=text):
                self.assertEqual(self.issue(text), answer.UNSUPPORTED_RETRY)

    def test_single_monetary_initial_instruction_and_complete_context(self):
        events = []
        with patch("answer.ask_model", return_value=response()) as model:
            result = answer.generate("mock-model", QUESTION, self.passages, enhanced=True, diagnostics=events)
        self.assertEqual(result, (VALID, self.passages))
        self.assertEqual(model.call_args.args[3], answer.MONETARY_INITIAL)
        self.assertEqual(model.call_args.args[2]["P1"]["text"], self.passages[0]["text"])
        attempt = next(e for e in events if e["event"] == "attempt_started")
        self.assertEqual(attempt["monetary_format_instruction"], answer.MONETARY_RETRY)
        self.assertIn("document-period years", attempt["instruction"])
        self.assertIn("strategy identifiers", attempt["instruction"])
        self.assertIn("interrogative words", attempt["instruction"])

    def test_currency_mention_with_scaled_request_still_gets_single_instruction(self):
        question = "តើថវិកាជារៀលមានប៉ុន្មានលានរៀល?"
        with patch("answer.ask_model", return_value=response()) as model:
            answer.generate("mock-model", question, self.passages)
        self.assertEqual(model.call_args.args[3], answer.MONETARY_INITIAL)

    def test_monetary_format_retry_and_precise_diagnostics(self):
        events = []
        with patch("answer.ask_model", side_effect=[response("ថវិកា ៧២៥ រៀល។"), response()]) as model:
            result = answer.generate("mock-model", QUESTION, self.passages, diagnostics=events)
        self.assertEqual(result, (VALID, self.passages))
        self.assertEqual(model.call_count, 2)
        check = next(e for e in events if e["event"] == "standard_numerical_validation")
        self.assertEqual(check["rejection_reason"], "missing_monetary_magnitude")
        self.assertIn(answer.MONETARY_RETRY, model.call_args_list[1].args[3])
        self.assertEqual([e["attempt"] for e in events if e["event"] == "attempt_started"], [1, 2])
        json.dumps(events, allow_nan=False)

    def test_replaced_numeric_retry_keeps_monetary_contract_in_actual_prompt(self):
        responses = [response("ឆ្នាំ2024 ថវិកា ៧២៥ លានរៀល។"), response()]
        self.http.side_effect = [io.StringIO(json.dumps({"response": json.dumps(raw, ensure_ascii=False)})) for raw in responses]
        result = answer.generate("mock-model", QUESTION, self.passages)
        self.assertEqual(result, (VALID, self.passages))
        prompts = [json.loads(call.args[0].data)["prompt"] for call in self.http.call_args_list]
        self.assertEqual(len(prompts), 2)
        self.assertIn(answer.MONETARY_INITIAL, prompts[0])
        self.assertIn(answer.UNSUPPORTED_RETRY, prompts[1])
        self.assertTrue(all(answer.MONETARY_RETRY in prompt for prompt in prompts))

    def test_invalid_flag_diagnostic_and_retry_preserve_original_response(self):
        invalid = response(answerable="true")
        original = deepcopy(invalid)
        events = []
        with patch("answer.ask_model", side_effect=[invalid, response()]):
            answer.generate("mock-model", QUESTION, self.passages, diagnostics=events)
        parsed = next(e for e in events if e["event"] == "response_parsed")
        self.assertEqual(parsed["rejection_reason"], "answerable_not_boolean_true")
        self.assertEqual(parsed["decoded_response"], original)
        self.assertEqual(invalid, original)
        self.assertIsNone(parsed["parsed_response"])
        self.assertTrue(any(e["event"] == "retry" for e in events))

    def test_monetary_range_and_multiple_value_instructions_remain_plural(self):
        cases = [("តើថវិកាពីប៉ុន្មានលានរៀលទៅប៉ុន្មានលានរៀល?", "range"),
                 ("តើថវិកាក្រុមទាំងពីរមានប៉ុន្មានលានរៀលរៀងគ្នា?", "multiple_values")]
        passages = [{"text": "ថវិកាមាន 500 លានរៀល និង 725 លានរៀល។", "passage_id": "synthetic-range"}]
        for question, intent in cases:
            with self.subTest(intent=intent):
                raw = response("ថវិកាមាន 500 និង 725 លានរៀល។")
                with patch("answer.ask_model", return_value=raw) as model:
                    result = answer.generate("mock-model", question, passages, enhanced=True)
                self.assertEqual(result[0], raw["answer"])
                self.assertNotIn(answer.MONETARY_INITIAL, model.call_args.args[3])
                prompt = answer.build_prompt(question, {"P1": passages[0]}, model.call_args.args[3])
                self.assertIn("Preserve every requested value and relationship", prompt)
                if intent == "multiple_values":
                    self.assertIn("Return all requested values", model.call_args.args[3])
        self.assertEqual(answer.numeric_issue(cases[0][0], "ថវិកា 725 លានរៀល។", passages), answer.RANGE_RETRY)

    def test_nonmonetary_instructions_and_percentage_validation_unchanged(self):
        question = "តើអំណានមានប៉ុន្មានភាគរយ?"
        p = [{"text": "៨% លើអំណាន និង ១០% លើគណិតវិទ្យា។", "passage_id": "synthetic-percentage"}]
        with patch("answer.ask_model", return_value=response("៨%")) as model:
            self.assertEqual(answer.generate("mock-model", question, p, enhanced=True)[0], "៨%")
        instruction = model.call_args.args[3]
        self.assertIn("For a single percentage question", instruction)
        self.assertNotIn(answer.MONETARY_RETRY, answer.build_prompt(question, {"P1": p[0]}, instruction))
        self.assertEqual(answer.numeric_issue(question, "៩៩%", p), answer.UNSUPPORTED_RETRY)
        self.assertIsNone(answer.numeric_issue(question, "៨%", p))

    def test_p12_eligibility_safeguards_are_not_bypassed(self):
        for text in ("ថវិកា 725 USD។", "ថវិកា 725។"):
            events = []
            with patch("answer.ask_model") as model:
                result = answer.generate("mock-model", QUESTION, [{"text": text}], diagnostics=events)
            self.assertEqual(result, (answer.ABSTAIN, []))
            self.assertEqual(events[-1]["abstention_reason"], "no_matching_evidence")
            model.assert_not_called()

    def test_public_function_signatures_remain_compatible(self):
        expected = {"generate": ("model", "question", "passages", "enhanced", "diagnostics"),
                    "parse_result": ("result", "evidence", "question"),
                    "numeric_issue": ("question", "answer", "citations"),
                    "ask_model": ("model", "question", "evidence", "instruction", "_record")}
        for name, parameters in expected.items():
            self.assertEqual(tuple(inspect.signature(getattr(answer, name)).parameters), parameters)

    @unittest.skipUnless(REPORT.exists(), "local P12-08 report is not distributed with source")
    def test_offline_recorded_responses_are_replayed_without_rewriting(self):
        before = REPORT.read_bytes()
        report = json.loads(before)
        questions = {r["question_id"]: r["question"] for r in map(json.loads,
            (ROOT / "evaluation/development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines())}
        reasons = []
        for record in report["records"]:
            if record["configuration"] != "E03":
                continue
            for transport in record["transport_attempts"]:
                for generation in transport["generation_calls"]:
                    sources = {f"P{i}": p for i, p in enumerate(generation["evidence"], 1)}
                    for event in generation["diagnostics"]:
                        if event.get("event") != "response_parsed":
                            continue
                        raw = deepcopy(event["decoded_response"])
                        unchanged = deepcopy(raw)
                        question = questions[record["question_id"]]
                        parsed = answer.parse_result(raw, sources, question)
                        if parsed is None:
                            reason = answer._response_rejection(raw, sources, question)
                        else:
                            reason = answer._numeric_rejection_reason(answer.numeric_issue(question, *parsed)) or "passed"
                        reasons.append(reason)
                        self.assertEqual(raw, unchanged)
        self.assertEqual(reasons, ["unsupported_numerical_value", "answer_not_khmer",
            "unsupported_numerical_value", "model_unanswerable", "answerable_not_boolean_true",
            "answer_not_khmer", "passed", "unsupported_numerical_value", "model_unanswerable"])
        self.http.assert_not_called()
        self.assertEqual(REPORT.read_bytes(), before)

    def test_frozen_artifact_fingerprints_are_unchanged(self):
        oracle = json.loads((ROOT / "evaluation/oracle-evidence-manifest-v1.json").read_text(encoding="utf-8"))
        development = json.loads((ROOT / "evaluation/development-v2-manifest.json").read_text(encoding="utf-8"))
        for entry in [oracle["benchmark"], *oracle["configurations"].values(), oracle["source_review"],
                      development["historical_benchmark"], development["revised_benchmark"]]:
            self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
