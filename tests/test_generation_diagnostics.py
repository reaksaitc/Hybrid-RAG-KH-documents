"""Generation diagnostics and control-flow regressions, with no live inference."""

import io
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import answer


SINGLE = "តើអំណានមានប៉ុន្មានភាគរយ?"
MULTIPLE = "តើអំណាន និងគណិតវិទ្យាមានប៉ុន្មានភាគរយរៀងគ្នា?"
DESCRIPTIVE = "តើការសិក្សាមានន័យដូចម្តេច?"
TEXT = "៨% លើអំណាន និង ១០% លើគណិតវិទ្យា។"
COMPLETE = "អំណាន ៨% និងគណិតវិទ្យា ១០%"
DESCRIPTION = "ការសិក្សាជួយអភិវឌ្ឍចំណេះដឹង។"


def response(text="៨%", citations=None, answerable=True):
    return {"answer": text, "citations": ["P1"] if citations is None else citations,
            "answerable": answerable}


class TestGenerationDiagnostics(unittest.TestCase):
    def setUp(self):
        self.passages = [{"passage_id": "synthetic-1", "text": TEXT}]
        transport = patch("answer.urlopen")
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        # An unexpected third request must fail, never reach a real service.
        self.transport.side_effect = AssertionError("unexpected model request")
        extraction = patch("answer.ask_text", side_effect=AssertionError(
            "model extraction fallback must not run"))
        extraction.start()
        self.addCleanup(extraction.stop)

    def respond(self, *responses):
        self.transport.reset_mock()
        self.transport.side_effect = [io.StringIO(json.dumps({
            "response": item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        }, ensure_ascii=False)) for item in responses]

    def events(self, records, name):
        return [event for event in records if event["event"] == name]

    def requests(self):
        return [json.loads(call.args[0].data) for call in self.transport.call_args_list]

    def test_disabled_preserves_existing_positional_calls_and_requests(self):
        before = deepcopy(self.passages)
        self.respond(response())
        baseline = answer.generate("mock-model", SINGLE, self.passages)
        baseline_requests = self.requests()
        self.assertEqual(baseline, ("៨%", self.passages))
        self.assertIs(baseline[1][0], self.passages[0])

        self.respond(response())
        self.assertEqual(answer.generate("mock-model", SINGLE, self.passages, False), baseline)
        self.assertEqual(self.requests(), baseline_requests)

        self.respond(response())
        records = []
        self.assertEqual(answer.generate(
            "mock-model", SINGLE, self.passages, False, diagnostics=records), baseline)
        self.assertEqual(self.requests(), baseline_requests)
        self.assertEqual(self.passages, before)
        self.assertTrue(records)

        self.respond(response())
        with patch("answer.perf_counter", side_effect=AssertionError("disabled timer")), \
                patch("answer.detect_intent", side_effect=AssertionError("disabled intent")):
            self.assertEqual(answer.generate(
                "mock-model", SINGLE, self.passages, diagnostics=None), baseline)

    def test_success_records_raw_parsed_citations_context_and_latency(self):
        raw = json.dumps(response(), ensure_ascii=False, indent=2)
        self.respond(raw)
        records = []
        with patch("answer.perf_counter", side_effect=[10.0, 10.25]):
            result = answer.generate("mock-model", SINGLE, self.passages,
                                     enhanced=True, diagnostics=records)
        self.assertEqual(result, ("៨%", self.passages))
        self.assertEqual(records[0]["question_intent"], "single_value")
        self.assertEqual(records[0]["original_passage_ids"], ["synthetic-1"])
        context = self.events(records, "context_filtered")[0]["passages"]
        self.assertEqual(context, [{"citation_id": "P1", "passage_id": "synthetic-1",
                                    "text": TEXT}])
        self.assertEqual(self.events(records, "model_response")[0]["raw_response"], raw)
        parsed = self.events(records, "response_parsed")[0]
        self.assertEqual(parsed["decoded_response"], response())
        self.assertEqual(parsed["parsed_response"], {
            "answer": "៨%", "passage_ids": ["synthetic-1"]})
        self.assertEqual(parsed["parsed_citation_ids"], ["P1"])
        self.assertEqual(self.events(records, "standard_numerical_validation")[0]["status"], "passed")
        self.assertEqual(self.events(records, "enhanced_grounding_validation")[0]["status"], "passed")
        self.assertTrue(self.events(records, "attempt_started")[0]["instruction"])
        self.assertEqual(records[-1]["status"], "success")
        self.assertIsNone(records[-1]["abstention_reason"])
        self.assertEqual(records[-1]["attempts"], 1)
        self.assertEqual(records[-1]["latency_seconds"], 0.25)

    def test_unsupported_number_rejected_before_enhanced_validation(self):
        self.respond(response("៩៩%"), response("៩៩%"))
        records = []
        with patch("answer.validate_percentage_association") as enhanced_validator:
            result = answer.generate("mock-model", SINGLE, self.passages,
                                     enhanced=True, diagnostics=records)
        self.assertEqual(result, (answer.ABSTAIN, []))
        enhanced_validator.assert_not_called()
        checks = self.events(records, "standard_numerical_validation")
        self.assertEqual([check["status"] for check in checks], ["failed", "failed"])
        self.assertTrue(all(check["reason"] == answer.UNSUPPORTED_RETRY for check in checks))
        self.assertTrue(all(check["status"] == "skipped" for check in
                            self.events(records, "enhanced_grounding_validation")))
        self.assertEqual(records[-1]["abstention_reason"], answer.UNSUPPORTED_RETRY)

    def test_incomplete_multiple_values_rejected(self):
        self.respond(response(), response())
        records = []
        self.assertEqual(answer.generate("mock-model", MULTIPLE, self.passages,
                                        enhanced=True, diagnostics=records), (answer.ABSTAIN, []))
        self.assertEqual(records[0]["question_intent"], "multiple_values")
        self.assertEqual([check["status"] for check in
                          self.events(records, "standard_numerical_validation")], ["passed", "passed"])
        self.assertEqual([check["status"] for check in
                          self.events(records, "enhanced_grounding_validation")], ["failed", "failed"])
        self.assertIn("attribute-value association", records[-1]["abstention_reason"])
        self.assertIn("Include every requested value", self.events(records, "retry")[0]["instruction"])

    def test_retry_then_success_preserves_instructions(self):
        self.respond(response("៩៩%"), response())
        records = []
        self.assertEqual(answer.generate("mock-model", SINGLE, self.passages,
                                        diagnostics=records), ("៨%", self.passages))
        attempts = self.events(records, "attempt_started")
        self.assertEqual([event["attempt"] for event in attempts], [1, 2])
        expected = answer.UNSUPPORTED_RETRY + " " + answer.NUMERIC_FOCUSED_RETRY
        self.assertEqual(attempts[1]["instruction"], expected)
        retry = self.events(records, "retry")
        self.assertEqual(len(retry), 1)
        self.assertEqual(retry[0]["reason"], answer.UNSUPPORTED_RETRY)
        self.assertEqual(retry[0]["next_attempt"], 2)
        self.assertIn(expected, self.requests()[1]["prompt"])
        self.assertEqual(records[-1]["status"], "success")
        self.assertIsNone(records[-1]["abstention_reason"])

    def test_retry_exhaustion_has_two_attempts_and_one_retry(self):
        self.respond(response(answerable=False), response(answerable=False))
        records = []
        self.assertEqual(answer.generate("mock-model", SINGLE, self.passages,
                                        diagnostics=records), (answer.ABSTAIN, []))
        self.assertEqual(self.transport.call_count, 2)
        self.assertEqual(len(self.events(records, "retry")), 1)
        self.assertEqual(records[-1]["attempts"], 2)
        self.assertEqual(records[-1]["status"], "abstained")
        self.assertEqual(records[-1]["abstention_reason"], "model_unanswerable")
        for event in self.events(records, "standard_numerical_validation"):
            self.assertEqual(event["status"], "skipped")

    def test_all_existing_direct_extraction_routes(self):
        cases = [
            ("subject_headcount", "តើសិស្សសាលាចំនួនប៉ុន្មាននាក់បញ្ចូលសាលារៀន?",
             "សិស្សសាលាចំនួន១២នាក់បញ្ចូលសាលារៀន។", "១២នាក់។"),
            ("direct_headcount", "តើសិស្សសាលាប៉ុន្មាននាក់ចូលរៀននៅសាលានេះ?",
             "សិស្សសាលា១២នាក់ចូលរៀននៅសាលានេះ។", "សិស្សសាលា១២នាក់ចូលរៀននៅសាលានេះ។"),
            ("percentage_sentence", "តើសិស្សសាលាបឋមបានប៉ុន្មានភាគរយដែលចូលរៀន?",
             "សិស្សសាលាបឋមបាន ៨% ចូលរៀន។", "សិស្សសាលាបឋមបាន ៨% ចូលរៀន។"),
        ]
        for route, question, text, expected in cases:
            with self.subTest(route=route):
                passages = [{"passage_id": "direct-synthetic", "text": text}]
                records = []
                self.assertEqual(answer.generate("mock-model", question, passages,
                                                diagnostics=records), (expected, passages))
                self.assertEqual(records[-1]["route"], route)
                self.assertEqual(records[-1]["attempts"], 0)
                self.assertEqual(records[-1]["status"], "success")
                self.assertEqual(self.events(records, "context_filtered")[0]["status"], "skipped")
        self.transport.assert_not_called()

    def test_failed_direct_candidate_falls_through_to_model(self):
        self.respond(response())
        records = []
        with patch("answer.subject_headcount", return_value=("៩៩%", self.passages)):
            result = answer.generate("mock-model", SINGLE, self.passages, diagnostics=records)
        self.assertEqual(result, ("៨%", self.passages))
        checks = self.events(records, "standard_numerical_validation")
        self.assertEqual([(e["route"], e["status"]) for e in checks],
                         [("subject_headcount", "failed"), ("model", "passed")])

    def test_records_are_json_serializable_and_caller_owned(self):
        self.passages[0]["local_metadata"] = Path("synthetic/path")
        before = deepcopy(self.passages)
        records = [{"event": "existing"}]
        self.respond(response())
        answer.generate("mock-model", SINGLE, self.passages, diagnostics=records)
        self.assertEqual(json.loads(json.dumps(records, ensure_ascii=False, allow_nan=False)), records)
        self.assertEqual(records[0], {"event": "existing"})
        self.assertEqual(self.passages, before)
        self.assertNotIn("local_metadata", json.dumps(records))
        self.assertEqual(self.events(records, "generation_started")[0]["original_passage_ids"],
                         ["synthetic-1"])

    def test_retry_control_regression_matrix_with_and_without_diagnostics(self):
        # Invalid descriptive responses break; numeric responses retry only when
        # evidence has numbers. Validation failures retry even for descriptive Qs.
        cases = [
            (DESCRIPTIVE, TEXT, [response(answerable=False)], 1),
            (SINGLE, TEXT, [response(answerable=False)] * 2, 2),
            (SINGLE, "គ្មានទិន្នន័យ។", [response(answerable=False)], 1),
            (DESCRIPTIVE, TEXT, [response("លទ្ធផលមាន 99 ភាគរយ។")] * 2, 2),
            (SINGLE, TEXT, ["bad-json"] * 2, 2),
        ]
        for question, text, replies, calls in cases:
            with self.subTest(question=question, text=text, replies=replies):
                passages = [{"passage_id": "synthetic-1", "text": text}]
                self.respond(*replies)
                baseline = answer.generate("mock-model", question, passages)
                expected_requests = self.requests()
                self.assertEqual(baseline, (answer.ABSTAIN, []))
                self.assertEqual(self.transport.call_count, calls)
                self.respond(*replies)
                records = []
                self.assertEqual(answer.generate("mock-model", question, passages,
                                                diagnostics=records), baseline)
                self.assertEqual(self.requests(), expected_requests)
                self.assertEqual(self.transport.call_count, calls)
                self.assertEqual(len(self.events(records, "retry")), calls - 1)

    def test_enhanced_instructions_and_results_unchanged(self):
        for replies in ([response(COMPLETE)], [response(), response(COMPLETE)]):
            with self.subTest(replies=replies):
                self.respond(*replies)
                baseline = answer.generate("mock-model", MULTIPLE, self.passages, True)
                expected_requests = self.requests()
                self.assertEqual(baseline, (COMPLETE, self.passages))
                self.respond(*replies)
                records = []
                self.assertEqual(answer.generate("mock-model", MULTIPLE, self.passages,
                                                True, diagnostics=records), baseline)
                self.assertEqual(self.requests(), expected_requests)

    def test_not_applicable_is_distinct_from_skipped(self):
        for enhanced, expected in ((False, "skipped"), (True, "not_applicable")):
            with self.subTest(enhanced=enhanced):
                self.respond(response(DESCRIPTION))
                records = []
                self.assertEqual(answer.generate("mock-model", DESCRIPTIVE, self.passages,
                                                enhanced, diagnostics=records), (DESCRIPTION, self.passages))
                self.assertEqual(self.events(records, "standard_numerical_validation")[0]["status"], "passed")
                self.assertEqual(self.events(records, "enhanced_grounding_validation")[0]["status"], expected)

    def test_empty_and_currency_filtered_evidence_abstain_without_model(self):
        for question, passages in ((SINGLE, []), ("តើថវិកាប៉ុន្មាន USD?", self.passages)):
            with self.subTest(question=question):
                records = []
                self.assertEqual(answer.generate("mock-model", question, passages,
                                                diagnostics=records), (answer.ABSTAIN, []))
                self.assertEqual(records[-1]["abstention_reason"], "no_matching_evidence")
                self.assertEqual(records[-1]["attempts"], 0)
        self.transport.assert_not_called()

    def test_filtered_context_and_original_cited_source_are_distinct(self):
        filtered = [{**self.passages[0], "text": "៨% លើអំណាន។"}]
        self.respond(response())
        records = []
        with patch("answer.filter_passages", return_value=filtered):
            result = answer.generate("mock-model", SINGLE, self.passages, diagnostics=records)
        self.assertEqual(result, ("៨%", self.passages))
        self.assertIs(result[1][0], self.passages[0])
        self.assertEqual(self.events(records, "context_filtered")[0]["passages"][0]["text"],
                         filtered[0]["text"])
        self.assertIn(filtered[0]["text"], self.requests()[0]["prompt"])

    def test_invalid_citation_ids_are_recorded_and_rejected(self):
        self.respond(response(citations=["P99"]), response(citations=["P99"]))
        records = []
        self.assertEqual(answer.generate("mock-model", SINGLE, self.passages,
                                        diagnostics=records), (answer.ABSTAIN, []))
        for event in self.events(records, "response_parsed"):
            self.assertEqual(event["parsed_citation_ids"], ["P99"])
            self.assertIsNone(event["parsed_response"])

    def test_handled_decode_exceptions_are_recorded_without_changing_retries(self):
        for envelope, expected in (({"response": "not-json"}, "JSONDecodeError"), ({}, "KeyError")):
            with self.subTest(expected=expected):
                self.transport.reset_mock()
                self.transport.side_effect = [io.StringIO(json.dumps(envelope)) for _ in range(2)]
                records = []
                self.assertEqual(answer.generate("mock-model", SINGLE, self.passages,
                                                diagnostics=records), (answer.ABSTAIN, []))
                errors = self.events(records, "exception")
                self.assertEqual(len(errors), 2)
                self.assertTrue(all(e["exception_type"] == expected and e["handled"] for e in errors))
                self.assertEqual(self.transport.call_count, 2)
                json.dumps(records, allow_nan=False)

    def test_exceptions_propagate_with_and_without_diagnostics(self):
        for diagnostics in (None, []):
            with self.subTest(enabled=diagnostics is not None):
                error = OSError("synthetic transport failure")
                self.transport.side_effect = error
                with self.assertRaises(OSError) as caught:
                    answer.generate("mock-model", SINGLE, self.passages, diagnostics=diagnostics)
                self.assertIs(caught.exception, error)
                if diagnostics is not None:
                    event = self.events(diagnostics, "exception")[0]
                    self.assertEqual(event["exception_type"], "OSError")
                    self.assertEqual(event["operation"], "model_generation")
                    self.assertFalse(event["handled"])
                    self.assertEqual(diagnostics[-1]["status"], "error")
                    self.assertIsNone(diagnostics[-1]["abstention_reason"])
                    json.dumps(diagnostics, allow_nan=False)

    def test_malformed_transport_payload_preserves_exception_type(self):
        for diagnostics in (None, []):
            with self.subTest(enabled=diagnostics is not None):
                self.transport.side_effect = [io.StringIO("[]")]
                with self.assertRaises(TypeError):
                    answer.generate("mock-model", SINGLE, self.passages, diagnostics=diagnostics)
                if diagnostics is not None:
                    self.assertEqual(self.events(diagnostics, "exception")[0]["exception_type"], "TypeError")
                    self.assertEqual(diagnostics[-1]["status"], "error")

    def test_validation_and_filter_exceptions_propagate(self):
        for target, operation in (("answer.filter_passages", "context_filtering"),
                                  ("answer.numeric_issue", "answer_validation"),
                                  ("answer.validate_percentage_association", "answer_validation")):
            with self.subTest(target=target):
                self.respond(response())
                records = []
                error = ValueError("synthetic processing failure")
                with patch(target, side_effect=error), self.assertRaises(ValueError) as caught:
                    answer.generate("mock-model", SINGLE, self.passages,
                                    enhanced=True, diagnostics=records)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.events(records, "exception")[0]["operation"], operation)
                self.assertEqual(records[-1]["status"], "error")

    def test_invalid_diagnostic_sink_fails_before_inference(self):
        with self.assertRaisesRegex(TypeError, "list or None"):
            answer.generate("mock-model", SINGLE, self.passages, diagnostics=True)
        self.transport.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
