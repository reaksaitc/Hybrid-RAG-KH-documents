import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from answer import subject_headcount


class SubjectHeadcountTests(unittest.TestCase):

    def setUp(self):
        self.question = "តើគ្រូជនជាតិដើមភាគតិចចំនួនប៉ុន្មាននាក់ ត្រូវបានបញ្ចូលក្នុងក្របខ័ណ្ឌរដ្ឋ?"
        self.source = "បញ្ចូលគ្រូជនជាតិដើមភាគតិចចំនួន ៥០នាក់ចូលក្នុងក្របខ័ណ្ឌរដ្ឋ។"

    def extract(self, text):
        return subject_headcount(self.question, [{"text": text}])

    def test_correct_evidence(self):
        result = self.extract(self.source)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "៥០នាក់។")

    def test_wrong_subject(self):
        self.assertIsNone(self.extract(
            self.source.replace("គ្រូ", "សិស្ស")
        ))

    def test_wrong_destination(self):
        self.assertIsNone(self.extract(
            self.source.replace("ក្របខ័ណ្ឌរដ្ឋ", "ក្របខ័ណ្ឌឯកជន")
        ))

    def test_ambiguous_counts(self):
        self.assertIsNone(self.extract(
            self.source + self.source.replace("៥០", "៦០")
        ))

    def test_negated_statement(self):
        self.assertIsNone(self.extract("មិនបាន" + self.source))

    def test_unrelated_evidence(self):
        self.assertIsNone(self.extract("សិស្សចំនួន ១០០នាក់។"))


if __name__ == "__main__":
    unittest.main()
