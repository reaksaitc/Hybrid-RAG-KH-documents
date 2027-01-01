"""Regression tests for attribute-aware numerical grounding."""

import sys
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from numeric_grounding import validate_percentage_association


SINGLE = "តើអំណានមានប៉ុន្មានភាគរយ?"

MULTIPLE = (
    "តើអំណាន និងគណិតវិទ្យា"
    "មានប៉ុន្មានភាគរយរៀងគ្នា?"
)

EVIDENCE = [
    "មានតែ ៨% នៃកុមារអាយុ១៥ឆ្នាំ "
    "ដែលមានចំណេះដឹងអប្បបរមាលើអំណាន "
    "និង ១០% លើគណិតវិទ្យា។"
]


CASES = [
    # Original eight tests
    (
        "Correct percentage",
        SINGLE, "៨%", EVIDENCE, True
    ),
    (
        "Wrong percentage",
        SINGLE, "១០%", EVIDENCE, False
    ),
    (
        "Invented percentage",
        SINGLE, "៩៩%", EVIDENCE, False
    ),
    (
        "Complete answer",
        MULTIPLE,
        "អំណាន ៨% និងគណិតវិទ្យា ១០%",
        EVIDENCE, True
    ),
    (
        "Incomplete answer",
        MULTIPLE, "៨%", EVIDENCE, False
    ),
    (
        "Reversed association",
        MULTIPLE,
        "គណិតវិទ្យា ៨% និងអំណាន ១០%",
        EVIDENCE, False
    ),
    (
        "Wrong explicit subject",
        SINGLE, "គណិតវិទ្យា ១០%",
        EVIDENCE, False
    ),
    (
        "Outside supported scope",
        "តើថវិកាមានចំនួនប៉ុន្មាន?",
        "៥០០", EVIDENCE, None
    ),

    # Extended ten tests
    (
        "Attribute-first evidence",
        SINGLE, "៨%",
        ["អំណាន ៨% និងគណិតវិទ្យា ១០%។"],
        True
    ),
    (
        "Value-first evidence",
        SINGLE, "៨%",
        ["៨% លើអំណាន និង ១០% លើគណិតវិទ្យា។"],
        True
    ),
    (
        "Decimal percentage",
        SINGLE, "៦៤.៤៦%",
        ["៦៤,៤៦% លើអំណាន។"],
        True
    ),
    (
        "Conflicting evidence",
        SINGLE, "៨%",
        ["៨% លើអំណាន។", "១០% លើអំណាន។"],
        None
    ),
    (
        "Separate passages",
        MULTIPLE,
        "អំណាន ៨% និងគណិតវិទ្យា ១០%",
        ["៨% លើអំណាន។", "១០% លើគណិតវិទ្យា។"],
        True
    ),
    (
        "Duplicate evidence",
        SINGLE, "៨%",
        ["៨% លើអំណាន។", "៨% លើអំណាន។"],
        True
    ),
    (
        "Missing requested attribute",
        SINGLE, "១០%",
        ["១០% លើគណិតវិទ្យា។"],
        None
    ),
    (
        "Wrong year",
        "តើអំណានឆ្នាំ២០២១ មានប៉ុន្មានភាគរយ?",
        "៨%",
        ["ឆ្នាំ២០១៩ មាន ៨% លើអំណាន។"],
        False
    ),
    (
        "Negative statement",
        SINGLE, "៨%",
        ["មិនមែន ៨% លើអំណានទេ។"],
        False
    ),
    (
        "Additional unrelated percentage",
        SINGLE,
        "អំណាន ៨% និងគណិតវិទ្យា ១០%",
        EVIDENCE, False
    )
]


class TestNumericGrounding(unittest.TestCase):
    pass


def make_test(case):
    name, question, answer, texts, expected = case

    def test(self):
        sources = [{"text": text} for text in texts]

        actual = validate_percentage_association(
            question, answer, sources
        )

        self.assertIs(actual, expected, msg=name)

    return test


for index, case in enumerate(CASES, 1):
    setattr(
        TestNumericGrounding,
        f"test_{index:02d}_{case[0].lower().replace(' ', '_').replace('-', '_')}",
        make_test(case)
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
