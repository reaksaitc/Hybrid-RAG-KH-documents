"""Conservative budget extraction and integration; all model calls mocked."""

import hashlib
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import answer
import document_scope
import monetary_extraction
import pipeline
from monetary_extraction import extract_strategy_budget


class TestDeterministicMonetaryExtraction(unittest.TestCase):
    def setUp(self):
        registry = {r["id"]: r for r in json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))}
        self.document = registry["inclusive-education-action-plan"]
        self.other = registry["education-strategic-plan"]
        self.question = ("តើថវិកាគ្រោងសម្រាប់យុទ្ធសាស្ត្រទី១៧ នៃផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន "
                         "ឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មានលានរៀល?")
        self.passage = {"passage_id": "synthetic-budget", "document_id": self.document["id"],
            "document_title": self.document["title"], "source_url": self.document["url"],
            "pdf_page": 42, "source_pages": [41, 42], "original_passage_ids": ["synthetic-original"],
            "text": "យុទ្ធសាស្ត្រ ១៧ ៖ គាំទ្រសិស្ស ២៤នាក់ ក្នុងឆ្នាំ២០២៦។ ថវិកាគ្រោង (លានរៀល)៖ ៧២៥។"}
        self.expected = "ថវិកាគ្រោងមានចំនួន ៧២៥ លានរៀល។"
        self.model = self.enterContext(patch("answer.ask_model", side_effect=AssertionError("generation forbidden")))
        self.enterContext(patch("answer.urlopen", side_effect=AssertionError("live inference forbidden")))
        self.enterContext(patch("verify.urlopen", side_effect=AssertionError("live verification forbidden")))

    def extract(self, text=None, question=None, passages=None):
        if passages is None:
            passages = [{**self.passage, "text": text}] if text is not None else [self.passage]
        return extract_strategy_budget(self.question if question is None else question, passages)

    def test_explicit_strategy_estimated_budget_and_unrelated_numbers(self):
        candidate = self.extract()
        self.assertEqual(candidate, (self.expected, [self.passage]))
        self.assertIs(candidate[1][0], self.passage)
        self.assertIsNone(answer.numeric_issue(self.question, *candidate))
        self.assertNotIn("២៤", candidate[0])
        self.assertNotIn("២០២៦", candidate[0])

    def test_arabic_and_khmer_strategy_identifiers_and_amounts(self):
        for strategy in ("១៧", "17", "១7"):
            with self.subTest(strategy=strategy):
                question = self.question.replace("១៧", strategy)
                candidate = self.extract(f"យុទ្ធសាស្ត្រ {strategy}៖ ថវិកាគ្រោង៖ 725 លានរៀល។", question)
                self.assertIn("725 លានរៀល", candidate[0])

    def test_english_labels_units_unicode_and_whitespace(self):
        text = "Strategy １７:\nEstimated\tbudget (million\u00a0KHR):\t725.5."
        candidate = self.extract(text)
        self.assertIn("725.5 million\u00a0KHR", candidate[0])
        self.assertIsNone(answer.numeric_issue(self.question, *candidate))
        self.assertIsNotNone(self.extract("យុទ្ធសាស្ត្រ\u200b១៧៖\nថវិកា គ្រោង (លាន រៀល)៖ ៧២៥។"))

    def test_explicit_source_currency_and_requested_magnitude_match(self):
        for question, unit in ((self.question, "លានរៀល"), (self.question, "million KHR"),
                               (self.question.replace("លានរៀល", "million USD"), "million USD")):
            with self.subTest(unit=unit):
                candidate = self.extract(f"Strategy 17: Estimated budget ({unit}): 725.", question)
                self.assertIsNotNone(candidate)
                self.assertIsNone(answer.numeric_issue(question, *candidate))
        base_question = self.question.replace("លានរៀល", "KHR")
        self.assertIsNotNone(self.extract("Strategy 17: Estimated budget: 725 KHR.", base_question))

    def test_wrong_strategy_in_same_document_rejects(self):
        self.assertIsNone(self.extract(self.passage["text"].replace("១៧", "១៨")))

    def test_same_strategy_in_wrong_document_rejects(self):
        wrong = {**self.passage, "document_id": self.other["id"], "document_title": self.other["title"], "source_url": self.other["url"]}
        self.assertIsNone(self.extract(passages=[wrong]))
        # A known other document cannot contaminate the accepted document.
        candidate = self.extract(passages=[wrong, self.passage])
        self.assertEqual(candidate[1], [self.passage])

    def test_multiple_strategy_sections_do_not_cross_associate(self):
        text = ("Strategy 16: Estimated budget (million KHR): 819.\n"
                "Strategy 17: Estimated budget (million KHR): 725.\n"
                "Strategy 18: Estimated budget (million KHR): 999.")
        candidate = self.extract(text)
        self.assertIn("725 million KHR", candidate[0])
        self.assertNotIn("819", candidate[0])
        self.assertNotIn("999", candidate[0])

    def test_later_strategy_budget_is_not_borrowed(self):
        text = "Strategy 17: Support schools.\nStrategy 18: Estimated budget (million KHR): 819."
        self.assertIsNone(self.extract(text))

    def test_overall_total_is_not_extracted_as_strategy_budget(self):
        candidate = self.extract(self.passage["text"] + " សរុប៖ ៨១៩។")
        self.assertEqual(candidate[0], self.expected)
        for tail in ("សរុប៖ ៨១៩។", "Total: Estimated budget (million KHR): 819."):
            self.assertIsNone(self.extract("Strategy 17: Support schools. " + tail))

    def test_unrelated_sections_and_subsections_are_not_crossed(self):
        for heading in ("Chapter 3", "Section 3", "Activity 3", "Other project", "ផ្នែកទី៣"):
            with self.subTest(heading=heading):
                text = f"Strategy 17: Support schools.\n{heading}: Another initiative.\nEstimated budget (million KHR): 725."
                self.assertIsNone(self.extract(text))

    def test_missing_currency_or_explicitly_requested_magnitude_rejects(self):
        for row in ("ថវិកាគ្រោង៖ 725។", "Estimated budget: 725 million.",
                    "Estimated budget (KHR): 725.", "Estimated budget: 725 KHR."):
            with self.subTest(row=row):
                self.assertIsNone(self.extract("Strategy 17: " + row))

    def test_currency_is_not_inferred_from_remote_heading(self):
        text = "Amounts in million KHR.\nStrategy 17: Estimated budget: 725."
        self.assertIsNone(self.extract(text))

    def test_wrong_currency_or_scale_rejects_without_conversion(self):
        for unit in ("million USD", "thousand KHR", "billion KHR", "million EUR"):
            with self.subTest(unit=unit):
                self.assertIsNone(self.extract(f"Strategy 17: Estimated budget ({unit}): 725."))

    def test_conflicting_amounts_across_passages_reject(self):
        other = {**self.passage, "passage_id": "synthetic-conflict", "text": self.passage["text"].replace("៧២៥", "៨១៩")}
        self.assertIsNone(self.extract(passages=[self.passage, other]))

    def test_repeated_identical_value_keeps_original_citations(self):
        other = {**self.passage, "passage_id": "synthetic-repeat", "pdf_page": 43}
        candidate = self.extract(passages=[self.passage, other])
        self.assertEqual(candidate[1], [self.passage, other])
        self.assertIs(candidate[1][1], other)
        self.assertIsNone(answer.numeric_issue(self.question, *candidate))

    def test_multiple_budget_labels_and_quantity_alternatives_reject(self):
        for row in ("Estimated budget (million KHR): 725. Estimated budget (million KHR): 819.",
                    "Estimated budget (million KHR): 725 or 819.",
                    "Estimated budget (million KHR): 725 and 819.",
                    "Estimated budget (million KHR): 725-819."):
            with self.subTest(row=row):
                self.assertIsNone(self.extract("Strategy 17: " + row))

    def test_missing_or_ambiguous_document_metadata_is_not_identity_proof(self):
        for field in ("document_id", "document_title"):
            p = {k: v for k, v in self.passage.items() if k != field}
            p["text"] += " ឆ្នាំ2024-2028"
            self.assertTrue(answer.matching_money_passages(self.question, [p]))
            self.assertIsNone(self.extract(passages=[p]))
        p = {**self.passage, "document_id": "unknown-document", "text": self.passage["text"] + " ឆ្នាំ2024-2028"}
        self.assertIsNone(self.extract(passages=[p]))
        p = {**self.passage, "document_title": self.other["title"]}
        self.assertIsNone(self.extract(passages=[p]))

    def test_ambiguous_document_question_and_wrong_publication_period_reject(self):
        self.assertIsNone(self.extract(question=self.question + " និងផែនការយុទ្ធសាស្ត្រវិស័យអប់រំ ឆ្នាំ២០២៤-២០២៨"))
        self.assertIsNone(self.extract(question=self.question.replace("២០២៨", "២០៣០")))

    def test_authoritative_registry_is_reused_and_unavailable_registry_rejects(self):
        with patch.object(document_scope, "REGISTRY_PATH", ROOT / "data/missing-registry.json"):
            self.assertIsNone(self.extract())
        synthetic = {"id": "synthetic-policy", "title": "Community Support Plan 2031–2035 (Khmer)"}
        with patch.object(Path, "read_text", return_value=json.dumps([synthetic])):
            p = {**self.passage, "document_id": synthetic["id"], "document_title": synthetic["title"],
                 "source_url": "https://example.invalid", "text": self.passage["text"]}
            question = "តើថវិកាគ្រោង strategy 17 នៃ Community Support Plan 2031-2035 មានប៉ុន្មានលានរៀល?"
            self.assertIsNotNone(self.extract(question=question, passages=[p]))

    def test_observation_year_constraints_remain_required(self):
        question = self.question + " សម្រាប់ឆ្នាំ២០២៥"
        self.assertIsNone(self.extract(question=question))
        self.assertIsNotNone(self.extract(self.passage["text"] + " ឆ្នាំ២០២៥", question))

    def test_original_quantity_tokens_are_copied_not_converted(self):
        for token in ("៧២៥", "725", "៧2៥", "1,234", "១.២៣៤", "12 345", "725.5", "៧២៥,៥", "1,234.50"):
            with self.subTest(token=token):
                text = "Strategy 17: Estimated budget (million KHR): " + token + "."
                candidate = self.extract(text)
                self.assertIsNotNone(candidate)
                self.assertIn(" " + token + " million KHR", candidate[0])
                self.assertIsNone(answer.numeric_issue(self.question, *candidate))

    def test_unsupported_ambiguous_or_malformed_numeric_formats_reject(self):
        for token in ("1.234", "1.234,56", "1,,234", "1.23.4", "725, 819", "1e6", "1.e6", "1/2", "-725", "−725", "725.1234", "７２５"):
            with self.subTest(token=token):
                self.assertIsNone(self.extract("Strategy 17: Estimated budget (million KHR): " + token + "."))

    def test_negated_conditional_hypothetical_and_uncertain_statements_reject(self):
        for prefix in ("មិន ", "ពុំ ", "គ្មាន ", "ប្រសិនបើ ", "បើ ", "សន្មត ",
                       "If approved, ", "Not ", "Hypothetical ", "Approximately ",
                       "Example ", "ឧទាហរណ៍ ", "Cancelled ", "លុបចោល "):
            with self.subTest(prefix=prefix):
                self.assertIsNone(self.extract("Strategy 17: " + prefix + "Estimated budget (million KHR): 725."))
        self.assertIsNone(self.extract("If funding arrives:\n" + self.passage["text"]))

    def test_conflicting_or_unsupported_strategy_identifiers_reject(self):
        for value in ("17-18", "17/18", "17.2", "0", "17 និង18"):
            with self.subTest(value=value):
                self.assertIsNone(self.extract(question=self.question.replace("១៧", value)))
                self.assertIsNone(self.extract("Strategy " + value + ": Estimated budget (million KHR): 725."))

    def test_ranges_multiple_values_and_non_estimated_questions_reject(self):
        for question in (self.question + " រៀងគ្នា", self.question.replace("ប៉ុន្មានលានរៀល", "ពីប៉ុន្មានទៅប៉ុន្មានលានរៀល"),
                         self.question + " យុទ្ធសាស្ត្រទី១៨", self.question.replace("ថវិកាគ្រោង", "ថវិកាចំណាយជាក់ស្តែង")):
            with self.subTest(question=question):
                self.assertIsNone(self.extract(question=question))

    def test_no_match_uses_existing_llm_fallback_and_full_context(self):
        p = {**self.passage, "text": "យុទ្ធសាស្ត្រ១៧៖ ថវិកាមាន ៧២៥ លានរៀល។"}
        self.assertIsNone(self.extract(passages=[p]))
        self.model.side_effect = None
        self.model.return_value = {"answerable": True, "answer": "ថវិកាមាន ៧២៥ លានរៀល។", "citations": ["P1"]}
        events = []
        result = answer.generate("mock-model", self.question, [p], enhanced=True, diagnostics=events)
        self.model.assert_called_once()
        self.assertEqual(self.model.call_args.args[2]["P1"]["text"], p["text"])
        self.assertEqual(result[1], [p])
        self.assertEqual(events[-1]["route"], "model")
        self.assertTrue(any(e.get("policy") == "preserve_full_monetary" for e in events))

    def test_successful_direct_generation_executes_validation_and_no_model(self):
        events = []
        before = deepcopy(self.passage)
        with patch("answer.numeric_issue", wraps=answer.numeric_issue) as numeric, \
             patch("answer.validate_percentage_association", wraps=answer.validate_percentage_association) as enhanced:
            result = answer.generate("mock-model", self.question, [self.passage], enhanced=True, diagnostics=events)
        self.assertEqual(result, (self.expected, [self.passage]))
        self.assertIs(result[1][0], self.passage)
        self.assertEqual(self.passage, before)
        numeric.assert_called_once_with(self.question, self.expected, [self.passage])
        enhanced.assert_called_once()
        self.model.assert_not_called()
        self.assertEqual(events[-1]["route"], "extract_strategy_budget")
        self.assertEqual(events[-1]["attempts"], 0)
        self.assertTrue(any(e["event"] == "standard_numerical_validation" and e["status"] == "passed" for e in events))
        json.dumps(events, allow_nan=False)

    def test_validation_rejection_prevents_accepting_direct_candidate(self):
        self.model.side_effect = None
        self.model.return_value = {"answerable": False, "answer": "", "citations": []}
        events = []
        with patch("answer.numeric_issue", return_value=answer.UNSUPPORTED_RETRY) as validation:
            result = answer.generate("mock-model", self.question, [self.passage], diagnostics=events)
        self.assertEqual(result, (answer.ABSTAIN, []))
        validation.assert_called_once()
        self.assertEqual(self.model.call_count, 2)
        self.assertTrue(any(e["event"] == "standard_numerical_validation" and e["status"] == "failed" for e in events))

    def test_pipeline_final_verifier_still_accepts_or_rejects_direct_answer(self):
        ranked = [(self.passage, 1.0)]
        for supported in (True, False):
            with self.subTest(supported=supported), patch("pipeline.rank", return_value=[ranked]), \
                 patch("pipeline.section_aware_rank", return_value=ranked), \
                 patch("pipeline.select_candidates", return_value=ranked), \
                 patch("pipeline.semantic_rerank", return_value=(ranked, {})), \
                 patch("pipeline.verify_answer", return_value=supported) as verifier:
                result = pipeline._ask_once(self.question, [self.passage], configuration="R03")
                verifier.assert_called_once_with("qwen2.5:3b", self.question, self.expected, [self.passage])
                self.assertEqual(result["status"], "answered" if supported else "abstained")
                self.assertEqual(result["answer"], self.expected if supported else answer.ABSTAIN)
        self.model.assert_not_called()

    def test_existing_nonmonetary_extraction_has_precedence_and_unchanged_result(self):
        question = "តើសិស្សសាលាចំនួនប៉ុន្មាននាក់បញ្ចូលសាលារៀន?"
        p = {"text": "សិស្សសាលាចំនួន១២នាក់បញ្ចូលសាលារៀន។"}
        with patch("answer.extract_strategy_budget", side_effect=AssertionError("headcount already resolved")):
            self.assertEqual(answer.generate("mock-model", question, [p]), ("១២នាក់។", [p]))

    def test_frozen_e03_candidates_pass_validation_without_generation_calls(self):
        directory = ROOT / "evaluation"
        questions = {q["question_id"]: q for q in map(json.loads, (directory / "development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines())}
        evidence = {r["question_id"]: r["passages"] for r in map(json.loads, (directory / "oracle-verified-evidence-v1.jsonl").read_text(encoding="utf-8").splitlines())}
        from evaluation.unit_aware import evaluate_numeric_answer
        successes = 0
        for number in range(25, 30):
            key = f"independent-{number:03}"
            question, passages = questions[key]["question"], evidence[key]
            before = deepcopy(passages)
            candidate = extract_strategy_budget(question, passages)
            self.assertIsNotNone(candidate)
            self.assertIsNone(answer.numeric_issue(question, *candidate))
            self.assertEqual([p["passage_id"] for p in candidate[1]], [p["passage_id"] for p in passages])
            self.assertEqual(answer.generate("mock-model", question, passages, enhanced=True), candidate)
            # Reference metadata is used only AFTER extraction for evaluation.
            self.assertEqual(evaluate_numeric_answer(candidate[0], questions[key], monetary_dot_thousands=True)["status"], "correct")
            self.assertEqual(passages, before)
            successes += 1
        self.assertEqual(successes, 5)
        self.model.assert_not_called()

    def test_frozen_e02_invokes_neither_extractor_nor_generation(self):
        directory = ROOT / "evaluation"
        questions = {q["question_id"]: q["question"] for q in map(json.loads, (directory / "development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines())}
        rows = {r["question_id"]: r["passages"] for r in map(json.loads, (directory / "oracle-ocr-evidence-v1.jsonl").read_text(encoding="utf-8").splitlines())}
        with patch("answer.extract_strategy_budget", side_effect=AssertionError("ineligible evidence")) as extraction:
            for number in range(25, 30):
                key = f"independent-{number:03}"
                self.assertEqual(answer.matching_money_passages(questions[key], rows[key]), [])
                self.assertEqual(answer.generate("mock-model", questions[key], rows[key], enhanced=True), (answer.ABSTAIN, []))
        extraction.assert_not_called()
        self.model.assert_not_called()

    def test_frozen_fingerprints_unchanged(self):
        directory = ROOT / "evaluation"
        oracle = json.loads((directory / "oracle-evidence-manifest-v1.json").read_text(encoding="utf-8"))
        development = json.loads((directory / "development-v2-manifest.json").read_text(encoding="utf-8"))
        for entry in [oracle["benchmark"], *oracle["configurations"].values(), oracle["source_review"],
                      development["historical_benchmark"], development["revised_benchmark"]]:
            self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])

    def parse_row(self, row):
        body, offsets = monetary_extraction._view(row)
        return monetary_extraction._row(body, row, offsets, 0, answer._MONETARY_UNIT, answer._monetary_units)

    def assert_ambiguous_row(self, row):
        self.assertIsNone(self.parse_row(row))
        self.assertIsNone(self.extract("Strategy 17:\n" + row))

    def test_original_five_case_row_termination_probe(self):
        for suffix, accepted in (("។", True), (" ដល់ ៩០០។", False),
                                 ("\nដល់ ៩០០។", False), ("\n៩០០។", False),
                                 ("-៩០០។", False)):
            with self.subTest(suffix=suffix):
                row = "ថវិកាគ្រោង (លានរៀល)៖ ៧២៥" + suffix
                self.assertEqual(self.parse_row(row) is not None, accepted)
                self.assertEqual(self.extract("Strategy 17:\n" + row) is not None, accepted)

    def test_multiline_english_range_rejects(self):
        for continuation in ("to 900.", "through 900.", "until 900.", "to\n900."):
            with self.subTest(continuation=continuation):
                self.assert_ambiguous_row("Estimated budget (million KHR): 725\n" + continuation)

    def test_multiline_hyphen_and_dash_ranges_reject(self):
        for dash in ("-", "−", "–", "—", "‐", "‑", "‒"):
            for ending in ("", "."):
                with self.subTest(dash=dash, ending=ending):
                    self.assert_ambiguous_row(f"Estimated budget (million KHR): 725{ending}\n{dash} 900.")

    def test_multiline_alternate_amounts_reject(self):
        for continuation in ("900.", "or 900.", "and 900.", "Alternative: 900.",
                             "(900).", "ឬ ៩០០។", "ជំនួស ៩០០។"):
            with self.subTest(continuation=continuation):
                self.assert_ambiguous_row("Estimated budget (million KHR): 725\n" + continuation)

    def test_split_numeric_continuations_reject(self):
        for quantity in ("1\n234.", "725\n.5", "725.\n5", "725\n,50", "1,\n234.",
                         "៧\n២៥។", "725\n/2.", "725\ne6."):
            with self.subTest(quantity=quantity):
                self.assert_ambiguous_row("Estimated budget (million KHR): " + quantity)

    def test_multiline_conflicting_currency_and_magnitude_reject(self):
        for continuation in ("million USD.", "billion KHR.", "ពាន់រៀល។", "USD.",
                             "900 million USD.", "Currency: USD.", "Magnitude: billion."):
            for ending in ("", "."):
                with self.subTest(continuation=continuation, ending=ending):
                    self.assert_ambiguous_row("Estimated budget (million KHR): 725" + ending + "\n" + continuation)

    def test_punctuation_does_not_hide_quantity_continuations(self):
        for terminator in ("។", ".", ";"):
            for continuation in ("900.", "ដល់ ៩០០។", "to 900.", "-900.", "Alternative: 900."):
                for separator in (" ", "\n", "\n\n"):
                    with self.subTest(terminator=terminator, continuation=continuation, separator=separator):
                        self.assert_ambiguous_row("Estimated budget (million KHR): 725" + terminator + separator + continuation)

    def test_continuations_before_separate_total_are_still_rejected(self):
        for continuation in ("900.", "ដល់ ៩០០។", "million USD."):
            with self.subTest(continuation=continuation):
                self.assert_ambiguous_row("Estimated budget (million KHR): 725.\n" + continuation
                                          + "\nOverall total (million KHR): 4000.")

    def test_explicit_terminators_preserve_scalar_and_unrelated_text(self):
        for terminator in ("។", ".", ";"):
            for tail in ("\nSupport schools.", "\nImplementation year: 2026.", " ឆ្នាំ២០២៥"):
                with self.subTest(terminator=terminator, tail=tail):
                    row = "ថវិកាគ្រោង (លានរៀល)៖ ៧២៥" + terminator + tail
                    self.assertEqual(self.parse_row(row), ("៧២៥", "លានរៀល", ("KHR", "million")))
                    self.assertEqual(self.extract("Strategy 17:\n" + row)[0], self.expected)
        # Unrelated prose cannot make an unterminated quantity complete.
        self.assert_ambiguous_row("Estimated budget (million KHR): 725\nSupport schools.")

    def test_scalar_followed_by_separate_overall_total_row(self):
        for total in ("សរុប៖ ៤០០០ លានរៀល។", "Overall total (million KHR): 4000.",
                      "Total: 4000 million KHR."):
            with self.subTest(total=total):
                row = "ថវិកាគ្រោង (លានរៀល)៖ ៧២៥។\n" + total
                self.assertEqual(self.parse_row(row), ("៧២៥", "លានរៀល", ("KHR", "million")))
                self.assertEqual(self.extract("Strategy 17:\n" + row)[0], self.expected)

    def test_unambiguous_multiline_amount_unit_formatting_is_preserved(self):
        for row in ("ថវិកាគ្រោង\n(លានរៀល)៖\n៧២៥។", "ថវិកាគ្រោង៖\n៧២៥\nលានរៀល។",
                    "ថវិកាគ្រោង (លានរៀល)៖\n៧២៥", "ថវិកាគ្រោង (លានរៀល)៖ ៧២៥\n"):
            with self.subTest(row=row):
                self.assertEqual(self.parse_row(row), ("៧២៥", "លានរៀល", ("KHR", "million")))
                candidate = self.extract("Strategy 17:\n" + row)
                self.assertEqual(candidate[0], self.expected)
                self.assertIsNone(answer.numeric_issue(self.question, *candidate))

    def test_ambiguous_multiline_candidates_preserve_llm_fallback(self):
        self.model.side_effect = None
        self.model.return_value = {"answerable": False, "answer": "", "citations": []}
        for suffix in ("\nដល់ ៩០០។", "\n៩០០។", ".\nto 900.", ".\nbillion KHR."):
            with self.subTest(suffix=suffix):
                self.model.reset_mock()
                passage = {**self.passage, "text": "Strategy 17: ថវិកាគ្រោង (លានរៀល)៖ ៧២៥" + suffix}
                self.assertIsNone(self.extract(passages=[passage]))
                events = []
                self.assertEqual(answer.generate("mock-model", self.question, [passage], enhanced=True,
                                                 diagnostics=events), (answer.ABSTAIN, []))
                self.assertEqual(self.model.call_count, 2)
                self.assertEqual(self.model.call_args.args[2]["P1"]["text"], passage["text"])
                self.assertEqual(events[-1]["route"], "model")


if __name__ == "__main__":
    unittest.main(verbosity=2)
