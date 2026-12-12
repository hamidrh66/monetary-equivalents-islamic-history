"""Regression tests for period representations; standard library only."""

import unittest

from validate_years import extract_period_years


class TestPeriods(unittest.TestCase):
    def assert_years(self, phrase, expected):
        result = extract_period_years(phrase)
        self.assertIsNotNone(result, phrase)
        self.assertEqual(result["years"], expected, phrase)
        self.assertTrue(result["reason"], phrase)

    def test_period_representatives(self):
        examples = {
            "العشرون الأولى من المائة الثالثة": (220,),
            "العشرون الثانية من المائة الثالثة": (240,),
            "العشرون الثالثة من المائة الرابعة": (360,),
            "العشرون الخامسة من المائة السابعة": (700,),
            "القرن السادس": (600,),
            "المائة الثالثة": (300,),
            "منتصف المائة الخامسة من الهجرة": (450,),
            "العشر الثالث من القرن التاسع": (830,),
            "فى أوائل العشر الثالث من القرن التاسع": (821,),
            "أوائل النصف الثاني من القرن السابع": (651,),
            "على رأس القرن الحادي عشر": (1000,),
            "فيما بين الستينات": (60,),
            "السنة الرابعة من المائة الثامنة": (704,),
            "السنة العشرون من المائة الثانية": (120,),
            "السنة الثامنة عشرة من المائة الثالثة": (218,),
            "القرن الثالث بعد العشرة": (1300,),
            "القرن الرابع عشر": (1400,),
            "آخر القرن الثالث الهجري": (300,),
        }
        for phrase, years in examples.items():
            with self.subTest(phrase=phrase):
                self.assert_years(phrase, years)

    def test_fasl_phrase_uses_sixth_century_representative(self):
        self.assert_years("في الفصل الثاني من القرن السادس", (600,))
        self.assert_years("إذا عاش في الفصل الثاني من القرن السادس للهجرة", (600,))
        self.assert_years("الفصل الثاني من القرن السابع", ())
        self.assert_years("الفصل الأول من القرن السادس", ())

    def test_explicit_years_take_precedence(self):
        examples = (
            "سنة إحدى وثمانمائة وهي أول القرن التاسع من الهجرة",
            "سنة 801 وهي أول القرن التاسع من الهجرة",
            "[وفيات المائة الثامنة من سنة 701 إلى سنة 751 ]",
            "القرن الأول 1-100 ه",
        )
        for phrase in examples:
            with self.subTest(phrase=phrase):
                self.assertIsNone(extract_period_years(phrase))

    def test_calendar_scope_and_elided_century(self):
        self.assert_years(
            "عاش في أواخر القرن الأول ثم أوائل الثاني للهجرة وفي النصف الأول "
            "من القرن الثامن للمسيح في عهد الوليد بن عبد الملك وخلفه عمر بن عبد العزيز .",
            (100, 101),
        )
        self.assert_years("القرن السادس للهجرة والثامن للميلاد", (600,))
        self.assert_years("القرن السادس الميلادي والسابع", ())
        self.assert_years("القرن السادس للهجرة (سنة 1187 م)", (600,))
        self.assert_years("القرن السادس للهجرة (1187 - 1188 م)", (600,))
        for phrase in (
            "القرن السادس الميلادي", "القرن السادس بعد الميلاد",
            "القرن السادس قبل الميلاد", "القرن السادس القبطي",
            "عاش أبو قابوس في عهد هارون الرشيد في أواخر القرن الثامن للميلاد",
        ):
            with self.subTest(phrase=phrase):
                self.assert_years(phrase, ())

    def test_before_hijra_periods_are_negative(self):
        self.assert_years("القرن الثالث قبل الهجرة", (-300,))
        self.assert_years("منتصف القرن الثالث قبل الهجرة", (-250,))
        self.assert_years("القرن الثالث ق. ه", (-300,))
        self.assert_years("فيما بين الستينات قبل الهجرة", (-60,))

    def test_unsupported_subdivision_blocks_ordinal_fallback(self):
        for phrase in (
            "الثلث الثاني من القرن السادس",
            "العشرون السادسة من المائة الثالثة",
            "النصف الثالث من القرن السابع",
            "القرن غير المحدد",
        ):
            with self.subTest(phrase=phrase):
                self.assert_years(phrase, ())

    def test_normalization(self):
        self.assert_years("الْقَرْنُ السَّادِسُ", (600,))
        self.assert_years("القرن ۶", (600,))
        self.assert_years("العشرين الاولي من المائة الرابعة", (320,))

    def test_non_period_text_is_delegated(self):
        for phrase in (
            "توفي سنة ثلاث وخمسين ومائتين", "سنة تسع وعشرين", "سنة المائة",
            "توفي علاء الدين بن قرناص سنة سبعمائة",
            "- الطبقة العشرون 191- 200 ه V04P1025 tab20",
            "", "null",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(extract_period_years(phrase))


if __name__ == "__main__":
    unittest.main()
