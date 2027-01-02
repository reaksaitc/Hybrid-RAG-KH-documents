"""Deterministic document/observation-year filtering; no live inference."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import answer
import document_scope


KHMER_TITLE = "ផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្ន"
QUESTION = f"តើថវិកានៃ{KHMER_TITLE} ឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មានលានរៀល?"


class TestMonetaryEvidenceFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = {row["id"]: row for row in json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))}

    def setUp(self):
        self.inclusive = self.registry["inclusive-education-action-plan"]
        self.strategic = self.registry["education-strategic-plan"]
        self.passage = {"passage_id": "synthetic-budget", "document_id": self.inclusive["id"],
                        "document_title": self.inclusive["title"], "source_url": self.inclusive["url"],
                        "text": "ថវិកាមាន ៧២៥ លានរៀល។", "pdf_page": 42,
                        "source_pages": [41, 42], "original_passage_ids": ["synthetic-original"]}
        self.enterContext(patch("answer.urlopen", side_effect=AssertionError("live inference forbidden")))

    def selected(self, question=QUESTION, passages=None):
        return answer.matching_money_passages(question, [self.passage] if passages is None else passages)

    def test_explicit_khmer_title_matching_period_and_khr(self):
        self.assertEqual(self.selected(), [self.passage])
        self.assertIs(self.selected()[0], self.passage)

    def test_digits_dash_unicode_and_whitespace_normalization(self):
        for period in ("២០២៤-២០២៨", "2024–2028", "２０２４—２０２８", "២០២4 − 202៨"):
            with self.subTest(period=period):
                question = f"តើថវិកានៃ{KHMER_TITLE} ឆ្នាំ{period} មានប៉ុន្មានលានរៀល?"
                self.assertEqual(self.selected(question), [self.passage])
        spaced = QUESTION.replace("ស្តីពី", "ស្តីពី\u200b ")
        self.assertEqual(self.selected(spaced), [self.passage])

    def test_english_registered_title_and_explicit_year(self):
        question = f"តើថវិកា {self.inclusive['title']} មានប៉ុន្មាន KHR?"
        self.assertEqual(self.selected(question), [self.passage])
        self.assertEqual(self.selected(question + " in 2026"), [])
        self.assertEqual(self.selected(question + " in 2026", [{**self.passage, "text": "ឆ្នាំ2026 ថវិកា 725 KHR។"}]),
                         [{**self.passage, "text": "ឆ្នាំ2026 ថវិកា 725 KHR។"}])

    def test_all_registered_khmer_title_families(self):
        cases = [("education-strategic-plan", "ផែនការយុទ្ធសាស្ត្រវិស័យអប់រំ", "២០២៤-២០២៨"),
                 ("teacher-policy-action-plan", "ផែនការសកម្មភាពគោលនយោបាយស្តីពីគ្រូបង្រៀន", "២០២៤-២០៣០")]
        for identity, title, period in cases:
            with self.subTest(identity=identity):
                registered = self.registry[identity]
                p = {**self.passage, "document_id": identity, "document_title": registered["title"], "source_url": registered["url"]}
                self.assertEqual(self.selected(f"តើថវិកា {title} ឆ្នាំ{period} មានប៉ុន្មានរៀល?", [p]), [p])

    def test_different_document_with_same_period_is_rejected_even_with_years(self):
        wrong = {**self.passage, "document_id": self.strategic["id"], "document_title": self.strategic["title"],
                 "source_url": self.strategic["url"], "text": "ឆ្នាំ2024-2028 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(passages=[wrong, self.passage]), [self.passage])

    def test_wrong_question_document_period_is_rejected(self):
        question = QUESTION.replace("២០២៨", "២០៣០")
        p = {**self.passage, "text": "ឆ្នាំ2024-2030 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [p]), [])

    def test_missing_metadata_keeps_passage_year_requirements(self):
        for field in ("document_id", "document_title"):
            with self.subTest(field=field):
                p = {k: v for k, v in self.passage.items() if k != field}
                self.assertEqual(self.selected(passages=[p]), [])
                dated = {**p, "text": "ឆ្នាំ2024-2028 ថវិកា 725 KHR។"}
                self.assertEqual(self.selected(passages=[dated]), [dated])
        self.assertEqual(self.selected(passages=[{"text": "725 KHR"}]), [])

    def test_unknown_or_malformed_identity_metadata_does_not_exempt_years(self):
        for value in ("unknown-document", None, [], 42):
            with self.subTest(value=value):
                self.assertEqual(self.selected(passages=[{**self.passage, "document_id": value}]), [])
        for value in ("Unknown publication", None, 42):
            with self.subTest(title=value):
                self.assertEqual(self.selected(passages=[{**self.passage, "document_title": value}]), [])

    def test_known_conflicting_metadata_is_rejected(self):
        dated = {**self.passage, "text": "ឆ្នាំ2024-2028 ថវិកា 725 KHR។"}
        cases = [{**dated, "document_id": self.strategic["id"]},
                 {**dated, "document_title": self.strategic["title"]},
                 {**dated, "source_url": self.strategic["url"]},
                 {**dated, "document_title": self.inclusive["title"].replace("2028", "2030")}]
        for p in cases:
            with self.subTest(p=p):
                self.assertEqual(self.selected(passages=[p]), [])

    def test_title_without_period_cannot_supply_document_period(self):
        p = {**self.passage, "document_title": KHMER_TITLE}
        self.assertEqual(self.selected(passages=[p]), [])
        khmer_metadata = {**p, "document_title": KHMER_TITLE + " ឆ្នាំ២០២៤-២០២៨"}
        self.assertEqual(self.selected(passages=[khmer_metadata]), [khmer_metadata])

    def test_observation_year_without_document_period_must_be_in_text(self):
        question = "តើថវិកាប្រចាំឆ្នាំ២០២៦ មានប៉ុន្មានលានរៀល?"
        self.assertEqual(self.selected(question), [])
        p = {**self.passage, "text": "ឆ្នាំ២០២៦ ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [p]), [p])

    def test_combined_document_period_and_observation_year(self):
        question = QUESTION + " សម្រាប់ឆ្នាំ២០២៦"
        self.assertEqual(self.selected(question), [])
        p = {**self.passage, "text": "ឆ្នាំ2026 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [p]), [p])
        wrong_year = {**p, "text": "ឆ្នាំ2027 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [wrong_year]), [])

    def test_observation_year_equal_to_document_start_is_not_removed(self):
        question = QUESTION + " សម្រាប់ឆ្នាំ២០២៤"
        self.assertEqual(self.selected(question), [])
        p = {**self.passage, "text": "ឆ្នាំ2024 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [p]), [p])

    def test_observation_range_endpoints_remain_required(self):
        question = QUESTION + " សម្រាប់ឆ្នាំ២០២៥-២០២៦"
        p = {**self.passage, "text": "ឆ្នាំ2025 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [p]), [])
        both = {**p, "text": "ឆ្នាំ2025-2026 ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(question, [both]), [both])

    def test_annual_or_school_year_phrase_does_not_become_document_period(self):
        for marker in ("ប្រចាំឆ្នាំ", "ឆ្នាំសិក្សា"):
            with self.subTest(marker=marker):
                question = f"តើថវិកា {KHMER_TITLE} {marker}២០២៤-២០២៨ មានប៉ុន្មានរៀល?"
                self.assertEqual(self.selected(question), [])

    def test_ambiguous_or_generic_scope_cannot_use_metadata(self):
        ambiguous = QUESTION + " និងផែនការយុទ្ធសាស្ត្រវិស័យអប់រំ ឆ្នាំ២០២៤-២០២៨"
        generic = "តើថវិកាក្នុងផែនការ ឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មានរៀល?"
        period_only = "តើថវិកា ឆ្នាំ២០២៤-២០២៨ មានប៉ុន្មាន KHR?"
        for question in (ambiguous, generic, period_only):
            with self.subTest(question=question):
                self.assertEqual(self.selected(question), [])
                dated = {**self.passage, "text": "ឆ្នាំ2024-2028 ថវិកា 725 KHR។"}
                self.assertEqual(self.selected(question, [dated]), [dated])

    def test_explicit_currency_is_required_in_each_passage(self):
        for text in ("ថវិកា 725។", "ថវិកា 725 USD។", "ថវិកា 725 ដុល្លារ។"):
            with self.subTest(text=text):
                self.assertEqual(self.selected(passages=[{**self.passage, "text": text}]), [])
        explicit = {**self.passage, "text": "ថវិកា 725 KHR។"}
        self.assertEqual(self.selected(passages=[explicit]), [explicit])
        usd_question = QUESTION.replace("លានរៀល", "USD")
        self.assertEqual(self.selected(usd_question, [explicit]), [])
        usd = {**explicit, "text": "ថវិកា 725 USD។"}
        self.assertEqual(self.selected(usd_question, [usd]), [usd])

    def test_currency_is_not_borrowed_from_another_passage(self):
        unitless = {**self.passage, "text": "ថវិកា 725។"}
        unrelated = {**self.passage, "document_id": self.strategic["id"], "document_title": self.strategic["title"],
                     "source_url": self.strategic["url"], "text": "KHR"}
        self.assertEqual(self.selected(passages=[unitless, unrelated]), [])

    def test_nonmonetary_and_nonnumerical_calls_remain_unchanged(self):
        passages = [self.passage]
        for question in ("តើសិស្សមានប៉ុន្មាននាក់?", "តើថវិកា KHR ប្រើសម្រាប់អ្វី?"):
            with self.subTest(question=question), patch.object(document_scope, "_load_registry", side_effect=AssertionError("unneeded registry")):
                self.assertIs(self.selected(question, passages), passages)

    def test_input_order_objects_and_provenance_are_preserved(self):
        second = {**self.passage, "passage_id": "synthetic-second", "text": "ថវិកា 819 KHR។"}
        rejected = {**self.passage, "text": "725"}
        passages = [second, rejected, self.passage]
        before = deepcopy(passages)
        selected = self.selected(passages=passages)
        self.assertEqual(selected, [second, self.passage])
        self.assertIs(selected[0], second)
        self.assertIs(selected[1], self.passage)
        self.assertEqual(passages, before)

    def test_registry_access_is_independent_of_working_directory(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertEqual(self.selected(), [self.passage])
            finally:
                os.chdir(previous)

    def test_unavailable_or_invalid_registry_retains_year_constraints(self):
        for error in (FileNotFoundError("missing"), OSError("unreadable"), ValueError("bad JSON")):
            with self.subTest(error=type(error).__name__), patch.object(Path, "read_text", side_effect=error):
                self.assertEqual(self.selected(), [])
                dated = {**self.passage, "text": "ឆ្នាំ2024-2028 ថវិកា 725 KHR។"}
                self.assertEqual(self.selected(passages=[dated]), [dated])
        with patch.object(Path, "read_text", return_value='{"invalid":"registry"}'):
            self.assertEqual(self.selected(), [])

    def test_registry_supplies_identity_and_period_instead_of_fixed_dates(self):
        row = {"id": "synthetic-community", "title": "Community Health Plan 2031–2035 (Khmer)"}
        with patch.object(Path, "read_text", return_value=json.dumps([row])):
            p = {**self.passage, "document_id": row["id"], "document_title": row["title"], "source_url": "https://example.invalid"}
            question = "តើថវិកា Community Health Plan 2031-2035 មានប៉ុន្មាន KHR?"
            self.assertEqual(self.selected(question, [p]), [p])
            self.assertEqual(self.selected(question.replace("2035", "2036"), [p]), [])

    def test_generate_evidence_selection_diagnostics_remain_available(self):
        records = []
        def model(*args, **kwargs):
            return {"answer": "ថវិកាមាន ៧២៥ លានរៀល។", "answerable": True, "citations": ["P1"]}
        with patch("answer.ask_model", side_effect=model) as generation:
            text, sources = answer.generate("mock-model", QUESTION, [self.passage], enhanced=True, diagnostics=records)
        self.assertEqual(text, "ថវិកាមាន ៧២៥ លានរៀល។")
        self.assertIs(sources[0], self.passage)
        self.assertEqual(generation.call_count, 1)
        selected = [e for e in records if e["event"] == "evidence_selected"]
        self.assertEqual(selected[0]["passage_ids"], [self.passage["passage_id"]])
        filtered = [e for e in records if e["event"] == "context_filtered"]
        self.assertEqual(filtered[0]["passages"][0]["passage_id"], self.passage["passage_id"])
        self.assertEqual(records[-1]["status"], "success")
        json.dumps(records, allow_nan=False)

    def test_frozen_oracle_eligibility_without_reference_answer_inputs(self):
        directory = ROOT / "evaluation"
        questions = {q["question_id"]: q["question"] for q in map(json.loads,
            (directory / "development-questions-v2.jsonl").read_text(encoding="utf-8").splitlines())}
        ids = [f"independent-{i:03}" for i in range(25, 30)]
        for filename, expected in (("oracle-ocr-evidence-v1.jsonl", 0), ("oracle-verified-evidence-v1.jsonl", 5)):
            lookup = {r["question_id"]: r for r in map(json.loads, (directory / filename).read_text(encoding="utf-8").splitlines())}
            eligible = 0
            for identity in ids:
                passages = lookup[identity]["passages"]
                before = deepcopy(passages)
                accepted = answer.matching_money_passages(questions[identity], passages)
                eligible += bool(accepted)
                self.assertEqual(passages, before)
                if expected:
                    self.assertEqual([p["passage_id"] for p in accepted], lookup[identity]["passage_ids"])
            self.assertEqual(eligible, expected)

    def test_frozen_artifact_fingerprints_match_manifests(self):
        directory = ROOT / "evaluation"
        oracle = json.loads((directory / "oracle-evidence-manifest-v1.json").read_text(encoding="utf-8"))
        development = json.loads((directory / "development-v2-manifest.json").read_text(encoding="utf-8"))
        for entry in [oracle["benchmark"], *oracle["configurations"].values(), oracle["source_review"],
                      development["historical_benchmark"], development["revised_benchmark"]]:
            self.assertEqual(hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
