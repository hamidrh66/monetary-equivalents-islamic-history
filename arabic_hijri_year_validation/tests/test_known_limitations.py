"""Known OCR false acceptances in the current recognition rules.

These are executable limitation records, not evidence of correct recognition.
The desired behavior is to avoid accepting a number parsed only from a suffix
after an unrecognized word. No corrected reading is assumed. The expected
failures document recognition limitations; they are not passing validations.
"""

import unittest

from validate_years import ARABIC_FIELD, DIGITS_FIELD, YearValidator


class TestKnownLimitations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise ordinary recognition without item-specific approvals.
        cls.validator = YearValidator(None)

    @unittest.expectedFailure
    def test_unknown_prefix_does_not_validate_suffix_130(self):
        result = self.validator.check({
            ARABIC_FIELD: "سنة اشنين وثلاثين ومائة",
            DIGITS_FIELD: "130",
        })
        self.assertNotEqual(
            result.status,
            "True",
            "An unrecognized word before the numeric suffix needs review; "
            "the recognized suffix alone must not confirm the stored year.",
        )

    @unittest.expectedFailure
    def test_unknown_prefix_does_not_validate_suffix_190(self):
        result = self.validator.check({
            ARABIC_FIELD: "سنة حمس وتسعين ومائة",
            DIGITS_FIELD: "190",
        })
        self.assertNotEqual(
            result.status,
            "True",
            "An unrecognized word before the numeric suffix needs review; "
            "the recognized suffix alone must not confirm the stored year.",
        )


if __name__ == "__main__":
    unittest.main()
