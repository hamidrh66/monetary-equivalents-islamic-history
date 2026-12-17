"""Offline tests for eligibility, preserved metadata, and result validation.

All passages are synthetic software fixtures, not historical evidence.
"""
import unittest

from century_revision import helpers as h
from century_revision.prompts import OUTPUT_FIELDS


YEAR, EVIDENCE, QUOTE, CONFIDENCE, REASON = OUTPUT_FIELDS
TEXT = "دفع الرجل عشرة دراهم في سنة إحدى وعشرين ومائة."


def resolved(value="121", *, evidence="explicit_text", quote=TEXT):
    return {
        "monetary_index": 0,
        YEAR: value,
        EVIDENCE: evidence,
        QUOTE: quote,
        CONFIDENCE: 0.9,
        REASON: "The synthetic passage explicitly gives the full year.",
    }


class EligibilityTests(unittest.TestCase):
    def test_accepts_integers_and_numeric_strings(self):
        for value, expected in [
            (1, 1), (21, 21), (99, 99), ("1", 1), ("21", 21),
            ("99", 99), (" 21 ", 21), ("01", 1), ("٢١", 21),
            ("۲۱", 21), ("٩٩", 99),
        ]:
            with self.subTest(value=value):
                self.assertEqual(h.parse_short_final_year(value), expected)

    def test_rejects_noneligible_or_ambiguous_values(self):
        for value in [
            None, "null", "NULL", "", " ", "invalid", "سنة إحدى وعشرين",
            0, "0", "00", -1, "-1", 100, "100", 349, "349", "021",
            True, False, 21.0, 21.5, "21.0", "21-23", "+21", [], {},
        ]:
            with self.subTest(value=value):
                self.assertIsNone(h.parse_short_final_year(value))

    def test_headers_are_numbered_sorted_and_do_not_include_page_tags(self):
        obj = {"head": {"h10": "ten", "page_tag": "PageV01P005",
                        "h2": "two", "h1": "one", "h3": "null",
                        "other": "private", "h0": "zero"}}
        self.assertEqual(h.clean_head_for_llm(obj),
                         {"h1": "one", "h2": "two", "h10": "ten"})

    def test_nested_monetary_list_has_precedence(self):
        nested = [{"monetary_item_id": "nested"}]
        top = [{"monetary_item_id": "top"}]
        self.assertIs(h.get_monetary_list({"ann": {"monetary_info": nested},
                                         "monetary_info": top}), nested)
        self.assertIs(h.get_monetary_list({"monetary_info": top}), top)


class PreservationTests(unittest.TestCase):
    def test_appends_only_generated_fields_and_preserves_item_id(self):
        original = {"monetary_item_id": "synthetic:0", "year_of_transaction_final_in_digits": "21",
                    "untouched": {"nested": [1, "Arabic العربية"]},
                    YEAR: "old-output"}
        generated = h.not_sent_revision_result()
        updated = h.append_generated_fields(original, generated)
        self.assertEqual(updated["monetary_item_id"], "synthetic:0")
        self.assertEqual(updated["year_of_transaction_final_in_digits"], "21")
        self.assertEqual(updated["untouched"], original["untouched"])
        self.assertEqual(list(updated)[-5:], OUTPUT_FIELDS)
        self.assertEqual(updated[YEAR], "not_sent")
        self.assertEqual(original[YEAR], "old-output")
        updated["untouched"]["nested"].append(2)
        self.assertEqual(len(original["untouched"]["nested"]), 2)

    def test_sentinel_results_use_literal_strings(self):
        self.assertEqual(h.unresolved_revision_result(),
                         {field: "null" for field in OUTPUT_FIELDS})
        result = h.not_sent_revision_result()
        self.assertEqual(result[YEAR], "not_sent")
        self.assertTrue(all(result[field] == "null" for field in OUTPUT_FIELDS[1:]))


class ValidationTests(unittest.TestCase):
    def validate(self, item, *, txt=TEXT, head=None):
        return h.validate_revision_result(item, short_year=21, txt=txt, head=head or {})

    def test_restoration_preserves_last_two_digits(self):
        for value in ["121", "221", "621", "9921"]:
            with self.subTest(value=value):
                result, errors, _ = self.validate(resolved(value))
                self.assertEqual(errors, [])
                self.assertEqual(result[YEAR], value)

    def test_wrong_suffix_and_numeric_first_century_fail(self):
        for value in ["625", "21", "99", "10000", "121-221", "not_sent"]:
            with self.subTest(value=value):
                result, errors, _ = self.validate(resolved(value))
                self.assertIsNone(result)
                self.assertTrue(errors)

    def test_correct_sentinel_is_valid_for_first_century(self):
        result, errors, _ = self.validate(resolved("correct"))
        self.assertEqual(errors, [])
        self.assertEqual(result[YEAR], "correct")

    def test_numeric_wrappers_can_be_normalized(self):
        result, errors, repairs = self.validate(resolved("سنة ١٢١ هـ"))
        self.assertEqual(errors, [])
        self.assertEqual(result[YEAR], "121")
        self.assertTrue(repairs)

    def test_unresolved_result_is_canonicalized(self):
        result, errors, repairs = self.validate(resolved("null"))
        self.assertEqual(result, h.unresolved_revision_result())
        self.assertEqual(errors, [])
        self.assertTrue(repairs)

    def test_invented_quote_fails(self):
        result, errors, _ = self.validate(resolved(quote="نص مختلف لا وجود له"))
        self.assertIsNone(result)
        self.assertTrue(any("quote" in error for error in errors))

    def test_header_evidence_must_be_found_in_a_header(self):
        item = resolved(evidence="header", quote="سنة إحدى وعشرين ومائة")
        result, errors, _ = self.validate(item)
        self.assertIsNone(result)
        self.assertTrue(errors)
        result, errors, _ = self.validate(item, head={"h1": item[QUOTE]})
        self.assertEqual(errors, [])
        self.assertEqual(result[EVIDENCE], "header")

    def test_confidence_must_be_numeric_and_in_range(self):
        for value in [True, "0.9", "null", None, -0.1, 1.1, float("nan")]:
            with self.subTest(value=value):
                item = resolved()
                item[CONFIDENCE] = value
                result, errors, _ = self.validate(item)
                self.assertIsNone(result)
                self.assertTrue(errors)

    def test_missing_field_or_non_english_reason_is_rejected(self):
        item = resolved()
        del item[REASON]
        self.assertIsNone(self.validate(item)[0])
        item = resolved()
        item[REASON] = "سبب عربي فقط"
        self.assertIsNone(self.validate(item)[0])

    def test_http_errors_and_refusals_are_not_results(self):
        for wrapper in [
            {"error": {"code": "test_error"}},
            {"response": {"status_code": 400, "body": {}}},
            {"response": {"status_code": 200, "body": {"status": "incomplete"}}},
            {"response": {"status_code": 200, "body": {"status": "completed", "output": [
                {"type": "message", "content": [{"type": "refusal", "refusal": "test"}]}]}}},
        ]:
            with self.subTest(wrapper=wrapper), self.assertRaises(RuntimeError):
                h.extract_response_output_text(wrapper)


class LocatorTests(unittest.TestCase):
    def test_monetary_substrings_and_whole_metal_tokens(self):
        self.assertTrue(h.is_strong_monetary_token("بالدنانير"))
        self.assertTrue(h.is_strong_monetary_token("الذهب"))
        self.assertFalse(h.is_strong_monetary_token("ذهبت"))
        self.assertFalse(h.is_strong_monetary_token("الفلسفة"))

    def test_recovery_returns_verbatim_source_slice(self):
        phrase = "دفع الرجل عشرة دراهم"
        source = "ثم دَفع الرجلُ عشرةَ دراهم إلى صاحبه."
        recovered, method = h.recover_transaction_locator(phrase, source)
        self.assertIsNotNone(recovered)
        self.assertIn(recovered, source)
        self.assertIsNotNone(method)

    def test_ambiguous_near_verbatim_quote_fails(self):
        quote = "دفع الرجل عشرة دراهم"
        source = "دفع الرجل عشرة دراهم ثم دفع الرجل عشرة دراهم"
        recovered, _ = h.recover_unique_arabic_span(quote, [("txt", source)])
        self.assertIsNone(recovered)


if __name__ == "__main__":
    unittest.main()
