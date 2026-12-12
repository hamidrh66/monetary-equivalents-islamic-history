"""Behavior checks for tolerant year comparison and preserved input values."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from validate_years import (
    ARABIC_FIELD, DIGITS_FIELD, ID_FIELD, STATUS_FIELD, YearValidator,
)


class TestTolerantValidation(unittest.TestCase):
    def setUp(self):
        self.validator = YearValidator(None)

    def compare(self, stored, candidates):
        """Isolate comparison policy from extraction using explicit candidates."""
        item = {
            ID_FIELD: "comparison-fixture", ARABIC_FIELD: "سنة مذكورة",
            DIGITS_FIELD: stored, STATUS_FIELD: "existing status",
            "other": {"values": [True, None, 2, "unchanged"]},
        }
        original = copy.deepcopy(item)
        with patch("validate_years._ordinary_candidates",
                   return_value=(tuple(candidates), "fixture_candidates")):
            result = self.validator.check(item)
        self.assertEqual(item, original, "Comparison must not change the item.")
        self.assertIs(type(item[DIGITS_FIELD]), type(stored))
        self.assertIs(type(result.status), str)
        self.assertEqual(result.accepted_years, tuple(candidates),
                         "Tolerance must not invent or replace parsed candidates.")
        return result

    def assert_comparison_cases(self, cases):
        for stored, candidates, expected in cases:
            with self.subTest(stored=stored, candidates=candidates):
                self.assertEqual(self.compare(stored, candidates).status, expected)

    def test_short_year_comparison_examples(self):
        self.assert_comparison_cases([
            (756, [56], "True"), (756, [50], "True"),
            (756, [29, 56], "True"), (756, [29, 50], "True"),
            (94, [4, 90], "True"), (367, [7], "True"),
            (1127, [7], "True"),
        ])

    def test_absolute_difference_boundary_is_strict(self):
        self.assert_comparison_cases([
            (151, [165], "True"), (150, [165], "False"),
            (179, [165], "True"), (180, [165], "False"),
            (268, [200, 254], "True"), (269, [200, 254], "False"),
            (20, [7], "True"), (22, [7], "False"),
        ])

    def test_short_year_suffix_difference_boundary_is_strict(self):
        self.assert_comparison_cases([
            (756, [42], "True"), (756, [41], "False"),
            (756, [70], "True"), (756, [71], "False"),
            (756, [29, 42], "True"), (756, [29, 41], "False"),
            (100, [14], "True"), (100, [15], "False"),
        ])

    def test_short_suffix_rule_includes_single_digit_candidates(self):
        self.assert_comparison_cases([
            (107, [8], "True"), (107, [7, 29], "True"),
            (107, [8, 29], "True"), (107, [7, 8], "True"),
            (10007, [7], "True"), (10056, [50], "True"),
        ])

    def test_short_suffix_rule_does_not_wrap_or_ignore_sign(self):
        self.assert_comparison_cases([
            (700, [99], "False"), (799, [10], "False"),
            (-756, [56], "False"), (756, [-56], "False"),
            (-756, [-56], "False"),
        ])

    def test_last_digit_fallback_requires_three_or_four_digits(self):
        self.assert_comparison_cases([
            (367, [7], "True"), (1127, [7], "True"),
            (9999, [9], "True"), (67, [7], "False"),
            (10067, [7], "False"), (1000077, [7], "False"),
            (-367, [7], "False"), (367, [-7], "False"),
            (-367, [-7], "False"),
        ])

    def test_last_digit_fallback_is_exact_and_requires_one_candidate(self):
        self.assert_comparison_cases([
            (367, [8], "False"), (368, [7], "False"),
            (1127, [8], "False"), (367, [7, 8], "False"),
            (1127, [7, 9], "False"), (367, [7, 307], "False"),
            # A separate ordinary comparison may still accept an alternative.
            (1127, [7, 1113], "True"),
        ])

    def test_negative_years_use_signed_absolute_difference(self):
        self.assert_comparison_cases([
            (-53, [-39], "True"), (-53, [-38], "False"),
            (-53, [-67], "True"), (-53, [-68], "False"),
            (-7000, [-6986], "True"), (-7000, [-6985], "False"),
            (7, [-7], "True"), (8, [-7], "False"),
        ])

    def test_exact_match_preserves_candidate_reason(self):
        for stored, candidates in ((165, [150, 165, 179]), (756, [56, 756])):
            with self.subTest(stored=stored):
                result = self.compare(stored, candidates)
                self.assertEqual(result.status, "True")
                self.assertEqual(result.reason, "fixture_candidates")

    def test_supported_digit_types_keep_their_original_values(self):
        for stored, candidates in ((165, [165]), ("179", [165]),
                                   (" 0179 ", [165]), ("-00039", [-53]),
                                   (756, [50]), ("01127", [7])):
            with self.subTest(stored=stored):
                self.assertEqual(self.compare(stored, candidates).status, "True")

    def test_malformed_targets_are_rejected_even_when_numerically_near(self):
        for stored, candidates in (
            (165.0, [165]), (True, [7]), (False, [7]), (0, [7]),
            ("0", [7]), (None, [7]), ("null", [7]), ("", [7]),
            ("١٦٥", [165]), ("۱۶۵", [165]), ("165.0", [165]),
            ("165,166", [165]), ("165-166", [165]), ("1.65e2", [165]),
            ([165], [165]), ({"year": 165}, [165]),
        ):
            with self.subTest(stored=stored):
                self.assertEqual(self.compare(stored, candidates).status, "False")

    def test_null_and_unextractable_fields_have_distinct_statuses(self):
        cases = [
            ({ARABIC_FIELD: None, DIGITS_FIELD: "7"}, "null"),
            ({ARABIC_FIELD: " null ", DIGITS_FIELD: 7}, "null"),
            ({DIGITS_FIELD: "7"}, "no_year"),
            ({ARABIC_FIELD: "", DIGITS_FIELD: "7"}, "no_year"),
            ({ARABIC_FIELD: True, DIGITS_FIELD: "7"}, "no_year"),
            ({ARABIC_FIELD: "عمره خمسون سنة", DIGITS_FIELD: "50"}, "no_year"),
            ({ARABIC_FIELD: "سنة 165"}, "False"),
        ]
        for item, expected in cases:
            with self.subTest(item=item):
                original = copy.deepcopy(item)
                result = self.validator.check(item)
                self.assertEqual(result.status, expected)
                self.assertEqual(item, original)

    def test_actual_arabic_year_phrases(self):
        cases = [
            ("سنة ست وخمسين", "756", "True"),
            ("سنة خمسين", "756", "True"),
            ("سنة تسع وعشرين أو ست وخمسين", "756", "True"),
            ("سنة تسع وعشرين أو خمسين", "756", "True"),
            ("سنة أربع أو تسعين", "94", "True"),
            ("سنة سبع", "367", "True"), ("سنة سبع", "1127", "True"),
            ("سنة ثمان", "367", "False"), ("سنة سبع", "10067", "False"),
            ("سنة 165", "179", "True"), ("سنة 165", "180", "False"),
            ("قبل الهجرة بثلاث وخمسين سنة", "-39", "True"),
            ("قبل الهجرة بثلاث وخمسين سنة", "-38", "False"),
        ]
        for text, stored, expected in cases:
            with self.subTest(text=text, stored=stored):
                item = {ARABIC_FIELD: text, DIGITS_FIELD: stored}
                original = copy.deepcopy(item)
                self.assertEqual(self.validator.check(item).status, expected)
                self.assertEqual(item, original)

    def test_approved_reference_exact_match_keeps_reference_reason(self):
        ledger = {"item_references": {"approved": {
            "match_year_of_transaction_final_Arabic": "مرجع مؤرخ",
            "accepted_hijri_years": [165, 179],
            "rule": "approved_fixture_rule", "reason": "Reviewed fixture.",
        }}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "references.json"
            path.write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
            validator = YearValidator(path)
            result = validator.check({ID_FIELD: "approved", ARABIC_FIELD: "مرجع مؤرخ",
                                      DIGITS_FIELD: "179"})
        self.assertEqual(result.status, "True")
        self.assertEqual(result.reason, "approved_fixture_rule")
        self.assertEqual(result.details, "Reviewed fixture.")


if __name__ == "__main__":
    unittest.main()
