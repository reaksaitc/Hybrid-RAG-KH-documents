"""Offline unit-aware evaluation tests, including synthetic non-benchmark cases."""

import hashlib
import json
import sys
import unittest
from copy import deepcopy
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.unit_aware import evaluate_numeric_answer, extract_quantities, normalize_text


def target(value="73.25", unit="percent", **metadata):
    return {"category": "numerical", "expected_numeric_value": value,
            "expected_unit": unit, **metadata}


class TestUnitAwareEvaluation(unittest.TestCase):
    def check(self, answer, item, status="correct", **policy):
        result = evaluate_numeric_answer(answer, item, **policy)
        self.assertEqual(result["status"], status, msg=result)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        return result

    def test_khmer_digit_normalization(self):
        self.assertEqual(normalize_text("០១២៣៤៥៦៧៨៩"), "0123456789")
        self.check("៧៣.២៥%", target())

    def test_arabic_digit_normalization(self):
        self.assertEqual(normalize_text("0123456789"), "0123456789")
        self.check("73.25%", target())

    def test_mixed_digit_normalization(self):
        self.check("៧3.២5%", target())

    def test_unicode_and_reasonable_whitespace_normalization(self):
        self.assertEqual(normalize_text("\u200b ７３.２５\u00a0％\ufeff "), "73.25 %")
        self.check("７３.２５\u202f％", target())
        self.check("៧៣.២៥\nភាគរយ", target())

    def test_decimal_percentages_preserve_decimal_places(self):
        result = self.check("៦៤.៤៦%", target("64.46"))
        self.assertEqual(result["candidates"][0]["canonical_value"], "64.46")
        self.check("64.46%", target("6446"), "incorrect_value")
        self.check("1.234%", target("1.234"))

    def test_khmer_percentage_terminology(self):
        self.check("អត្រាមាន ៧៣.២៥ ភាគរយ។", target())

    def test_english_percentage_terminology(self):
        for unit in ("percent", "PERCENT", "percentage", "%"):
            with self.subTest(unit=unit):
                self.check("73.25 " + unit, target())

    def test_unambiguous_decimal_comma(self):
        self.check("73,25 percent", target())
        self.check("725,5 million KHR", target("725.5", "million_KHR"))

    def test_comma_separated_monetary_thousands(self):
        for answer in ("១,៤១០ លានរៀល", "1,410 million KHR", "1,410,000,000 KHR"):
            with self.subTest(answer=answer):
                self.check(answer, target(1410, "million_KHR"))
        self.check("12,345.67 KHR", target("12345.67", "KHR"))

    def test_context_supported_dot_separated_monetary_thousands(self):
        for answer in ("១.៤១០ លានរៀល", "1.410 million KHR", "1.410.000.000 KHR"):
            with self.subTest(answer=answer):
                result = self.check(answer, target(1410, "million_KHR"),
                                    monetary_dot_thousands=True)
                self.assertEqual(result["candidates"][0]["canonical_value"], "1410000000")
        self.check("73.250%", target("73.25"), monetary_dot_thousands=True)

    def test_dot_grouped_money_convention_requires_an_answer_unit(self):
        self.check("1.410", target(1410, "million_KHR"), "ambiguous_format",
                   monetary_dot_thousands=True)
        parsed = extract_quantities("1.410", monetary_dot_thousands=True)[0]
        self.assertIsNone(parsed["unit"])
        self.assertEqual(parsed["interpretations"], ["1.41", "1410"])

    def test_decimal_monetary_values(self):
        for answer in ("450.5 million KHR", "៤៥០.៥ លាន រៀល"):
            for policy in (False, True):
                with self.subTest(answer=answer, policy=policy):
                    result = self.check(answer, target("450.5", "million_KHR"),
                                        monetary_dot_thousands=policy)
                    self.assertEqual(result["candidates"][0]["canonical_value"], "450500000")
        self.check("0.125 million KHR", target("125000", "KHR"))
        self.check(".5 million KHR", target("500000", "KHR"))

    def test_khmer_monetary_units(self):
        for answer in ("៧២៥ លានរៀល", "៧២៥ លាន រៀល", "៧២៥០០០០០០ រៀល"):
            with self.subTest(answer=answer):
                self.check(answer, target(725, "million_KHR"))

    def test_english_monetary_units(self):
        for answer in ("725 million KHR", "725 MILLION KHR", "725 million riel",
                       "725 million riels", "725000000 KHR", "725000000 riel"):
            with self.subTest(answer=answer):
                self.check(answer, target(725, "million_KHR"))

    def test_equivalent_base_unit_conversion_both_directions(self):
        self.check("725000000 KHR", target(725, "million_KHR"))
        self.check("725 million KHR", target(725000000, "KHR"))
        self.check("725 រៀល", target(725, "million_KHR"), "incorrect_value")

    def test_conversion_is_exact_under_low_decimal_precision(self):
        value = "987654321098765432109876543210.123456789"
        with localcontext() as context:
            context.prec = 6
            result = self.check(value + " million KHR", target(Decimal(value), "million_KHR"))
        self.assertEqual(result["expected"]["canonical_value"],
                         "987654321098765432109876543210123456.789")

    def test_whitespace_grouping(self):
        self.check("1\u00a0410\u202f000\t000 KHR", target(1410, "million_KHR"))
        self.check("12 345.5 KHR", target("12345.5", "KHR"))

    def test_structurally_unambiguous_mixed_separators(self):
        self.check("1,234.56 KHR", target("1234.56", "KHR"))
        self.check("1.234,56 KHR", target("1234.56", "KHR"))

    def test_incorrect_numerical_value(self):
        result = self.check("73.26%", target(), "incorrect_value")
        self.assertFalse(result["numeric_correct"])
        self.assertEqual(result["reason"], "canonical_numerical_values_differ")

    def test_incorrect_and_incompatible_units(self):
        for answer, expected in (("73.25 KHR", target()),
                                 ("725 USD", target(725, "KHR")),
                                 ("725 dollars", target(725, "KHR")),
                                 ("725 million USD", target(725, "million_KHR")),
                                 ("725 million dollars", target(725, "million_KHR")),
                                 ("៧២៥ លានដុល្លារ", target(725, "million_KHR")),
                                 ("725 million EUR", target(725, "million_KHR")),
                                 ("725 EUR", target(725, "KHR")),
                                 ("725 kg", target(725, "KHR")),
                                 ("725%", target(725, "million_KHR"))):
            with self.subTest(answer=answer):
                result = self.check(answer, expected, "incorrect_unit")
                self.assertIsNotNone(result["candidates"][0]["unit"])

    def test_missing_units_are_not_inferred_from_question_or_reference(self):
        item = target(725, "million_KHR", question="How much, in million KHR?",
                      reference_answer="725 million KHR")
        result = self.check("725", item, "missing_unit")
        self.assertIsNone(result["candidates"][0]["unit"])
        self.check("73.25", target(), "missing_unit")

    def test_ambiguous_separators_report_alternatives(self):
        result = self.check("1.234 million KHR", target(1234, "million_KHR"), "ambiguous_format")
        self.assertIsNone(result["numeric_correct"])
        self.assertEqual(result["candidates"][0]["interpretations"], ["1.234", "1234"])
        for text in ("12,34,56 KHR", "1.23.4 KHR", "1,,234 KHR", "1234,567 KHR"):
            with self.subTest(text=text):
                self.check(text, target(1234, "KHR"), "ambiguous_format")

    def test_expected_answer_never_resolves_generated_ambiguity(self):
        answer = "1.234 million KHR"
        records = [self.check(answer, target(value, "million_KHR"), "ambiguous_format")
                   for value in (1234, "1.234", 1.234, Decimal("1.234"), 99)]
        self.assertTrue(all(r["candidates"] == records[0]["candidates"] for r in records))
        self.check(answer, target(1234, "million_KHR"), monetary_dot_thousands=True)
        self.check(answer, target("1.234", "million_KHR"), "incorrect_value",
                   monetary_dot_thousands=True)

    def test_missing_numerical_value(self):
        for answer in ("", "មិនមានចម្លើយ។", "No amount was supplied.", "KHR"):
            with self.subTest(answer=answer):
                result = self.check(answer, target(725, "million_KHR"), "missing_value")
                self.assertFalse(result["numeric_correct"])

    def test_multiple_conflicting_candidates(self):
        for answer in ("73.25% or 74%", "73.25% and 725 KHR", "725 or 726 million KHR",
                       "73.25% 74", "8% 10"):
            with self.subTest(answer=answer):
                result = self.check(answer, target(), "conflicting_values")
                self.assertIsNone(result["numeric_correct"])
        self.assertIsNone(extract_quantities("8% 10")[1]["unit"])

    def test_repeated_equivalent_candidates(self):
        self.check("73.25%, that is 73.250 percent", target())
        self.check("0.75 million KHR equals 750000 KHR", target(750000, "KHR"))
        self.check("725, or 725 million KHR", target(725, "million_KHR"), "conflicting_values")

    def test_distractor_years_ages_and_strategy_identifiers(self):
        cases = ["In 2037, Strategy 15 has a budget of 725 million KHR.",
                 "Strategy 15, year 2037: 725 million KHR.",
                 "យុទ្ធសាស្ត្រទី៩ ឆ្នាំ២០៣១ មានថវិកា ៧២៥ លានរៀល។",
                 "Age 15, grade 6: 73.25%", "P725 Q725: 73.25%"]
        for answer in cases:
            with self.subTest(answer=answer):
                expected = target() if "%" in answer else target(725, "million_KHR")
                result = self.check(answer, expected)
                self.assertTrue(any(q["role"] != "quantity" for q in result["candidates"]))

    def test_expected_number_in_identifier_is_not_a_correct_quantity(self):
        self.check("Strategy 725 has a budget of 17 million KHR.",
                   target(725, "million_KHR"), "incorrect_value")
        self.check("Strategy 725 has no stated budget.", target(725, "million_KHR"), "missing_value")
        self.check("The value is 73.25%, or possibly 90%.", target(), "conflicting_values")

    def test_unlabelled_distractors_require_review(self):
        self.check("2037: 725 million KHR", target(725, "million_KHR"), "conflicting_values")

    def test_unsupported_multiple_value_and_attribute_sensitive_evaluation(self):
        cases = [target([8, 10]), target(8, category="multiple"),
                 target(8, numeric_intent="multiple_values"), target(8, attribute_sensitive=True),
                 target(8, question="Reading and mathematics percentages respectively?"),
                 target(8, question="What are the percentages for reading and mathematics?"),
                 target(8, question="តើអំណាន និងគណិតវិទ្យាមានប៉ុន្មានភាគរយ?"),
                 {"category": "numerical", "reference_answer": "Reading 8% and mathematics 10%"}]
        for item in cases:
            with self.subTest(item=item):
                result = self.check("8%", item, "unsupported")
                self.assertIsNone(result["numeric_correct"])

    def test_ranges_are_unsupported(self):
        self.check("8%", target(8, numeric_intent="range"), "unsupported")
        self.check("8%", target(8, question="What is the range?"), "unsupported")
        self.check("8%", target(8, question="Does the rate go from 8% to 10%?"), "unsupported")

    def test_compound_institution_name_does_not_imply_multiple_values(self):
        self.check("73.25%", target(question="តើសាលាគរុកោសល្យនិងវិក្រឹតការមានប៉ុន្មានភាគរយ?"))

    def test_non_numerical_questions_and_strategy_names_not_applicable(self):
        for item in ({"category": "fact", "question": "What is strategy 4?",
                      "reference_answer": "Teacher management"},
                     {"category": "fact", "reference_answer": "21st-century education"},
                     {"category": "multiple", "reference_answer": "Management and leadership"},
                     {"answerable": False, "reference_answer": None},
                     {"reference_answer": "Teacher management"}):
            with self.subTest(item=item):
                result = self.check("Strategy 4", item, "not_applicable")
                self.assertIsNone(result["numeric_correct"])

    def test_json_serialization_all_result_statuses(self):
        cases = [("73.25%", target()), ("72%", target()), ("73.25 KHR", target()),
                 ("73.25", target()), ("none", target()), ("1.234 KHR", target(1, "KHR")),
                 ("73.25% or 1%", target()), ("fact", {"category": "fact"}),
                 ("8%", target([8, 10])), (None, target())]
        statuses = set()
        for text, item in cases:
            result = evaluate_numeric_answer(text, item)
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            statuses.add(result["status"])
        self.assertEqual(len(statuses), 10)

    def test_metadata_takes_precedence_without_mutation(self):
        item = target(725, "million_KHR", reference_answer="999 million KHR")
        before = deepcopy(item)
        result = self.check("725 million KHR", item)
        self.assertEqual(result["expected"]["source"], "metadata")
        self.assertEqual(item, before)
        self.check("999 million KHR", item, "incorrect_value")

    def test_reference_fallback_and_partial_metadata(self):
        item = {"category": "numerical", "reference_answer": "៩១.៣៧ ភាគរយ"}
        self.check("91.37 percent", item)
        self.check("91.37%", {**item, "expected_numeric_value": "91.37"})
        self.check("91.37%", {**item, "expected_unit": "percent"})

    def test_unit_prefixes_and_local_table_heading(self):
        for text in ("KHR 725000000", "ថវិកា (លានរៀល)៖ ៧២៥", "million KHR: 725"):
            with self.subTest(text=text):
                self.check(text, target(725, "million_KHR"))
        self.check("ថវិកា (លានរៀល)៖ ១.៤១០", target(1410, "million_KHR"),
                   monetary_dot_thousands=True)

    def test_zero_negative_and_decimal_metadata(self):
        self.check("0%", target(0))
        self.check("-2.5%", target(Decimal("-2.5")))
        self.check("450.5 million KHR", target(450.5, "million_KHR"))
        self.check("1,234 KHR", target("1,234", "KHR"))

    def test_unsupported_expected_units_and_missing_reference_unit(self):
        self.check("725 USD", target(725, "USD"), "unsupported")
        self.check("725 widgets", target(725, "widgets"), "unsupported")
        self.check("725 KHR", {"category": "numerical", "reference_answer": "725"}, "unsupported")
        self.check("1.234 KHR", {"category": "numerical", "reference_answer": "1.234 KHR"},
                   "ambiguous_format")

    def test_evaluation_errors_are_structured(self):
        cases = [(None, target()), ("73.25%", None), ("73.25%", target(True)),
                 ("73.25%", target(float("nan"))), ("73.25%", target("infinity")),
                 ("73.25%", target("one")), ("73.25%", target(expected_unit=42)),
                 ("73.25%", {"reference_answer": 42})]
        for text, item in cases:
            with self.subTest(item=item):
                result = self.check(text, item, "evaluation_error")
                self.assertIsNone(result["numeric_correct"])
                self.assertTrue(result["error"]["type"])
                self.assertTrue(result["error"]["message"])
        self.check("73.25%", target(), "evaluation_error", monetary_dot_thousands="auto")

    def test_scientific_notation_and_fractions_require_review(self):
        self.check("1e6 KHR", target(1000000, "KHR"), "unsupported")
        self.check("1/2 percent", target("0.5"), "unsupported")

    def test_frozen_benchmark_reference_parsing_smoke_only(self):
        # These are development reference-format checks, not model accuracy or
        # independent held-out evaluation. No generated benchmark answers exist.
        rows = [json.loads(line) for line in (ROOT / "evaluation/development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines()]
        counts = {}
        for row in rows:
            result = evaluate_numeric_answer(row["reference_answer"] or "", row)
            counts[result["status"]] = counts.get(result["status"], 0) + 1
        self.assertEqual(counts, {"correct": 10, "unsupported": 2, "not_applicable": 28})

    def test_benchmark_and_oracle_fingerprints_match_manifests(self):
        oracle = json.loads((ROOT / "evaluation/oracle-evidence-manifest-v1.json").read_text(encoding="utf-8"))
        development = json.loads((ROOT / "evaluation/development-v2-manifest.json").read_text(encoding="utf-8"))
        entries = [oracle["benchmark"], *oracle["configurations"].values(), oracle["source_review"],
                   development["historical_benchmark"], development["revised_benchmark"]]
        for entry in entries:
            with self.subTest(path=entry["path"]):
                self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(),
                                 entry["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
