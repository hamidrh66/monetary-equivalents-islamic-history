#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Rule-based validation of Arabic Hijri year fields in monetary records.

Compare an Arabic year expression with one stored Hijri integer. The only
corpus-field assignment is year_of_transaction_final_Arabic_conversion_status.
The year fields and all other existing field values are preserved.

Configure the paths below and run: python validate_years.py
Python 3.9+; standard library only. Configuration is defined in this file.

The four output statuses are strings: "True", "False", "null", "no_year".
"True" records acceptance under an exact match, an absolute difference below
15, or the missing-century/decade comparison rules. Signed differences are used
literally, including across zero. The audit distinguishes these bases. A
True result does not establish historical correctness. Unsupported
or partially parsed Arabic remains a research limitation; see README.md and
the expected-failure tests.

Arabic normalization and vocabulary incorporate components of the EIS1600
Temporal Entity Recogniser under the MIT license. Period expressions use
documented representative values, including 600 for
في الفصل الثاني من القرن السادس.

Optional references provide reviewed candidate years or non-year decisions
for matching item identifiers and normalized Arabic phrases.
"""
from __future__ import annotations

from pathlib import Path

__version__ = "2.0.1"
RULESET_VERSION = "arabic-hijri-2026-12-12"
COMPARISON_RULES_VERSION = "hijri-year-tolerance-15"
YEAR_DIFFERENCE_LIMIT = 15  # Exclusive: 14 passes; 15 does not.

# ========================== EDIT PATHS HERE ==========================
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_JSON = SCRIPT_DIR / "data" / "corpus.json"
OUTPUT_DIR = SCRIPT_DIR / "results"

OUTPUT_JSON = OUTPUT_DIR / (INPUT_JSON.stem + "_years_checked.json")
INCORRECT_CSV = OUTPUT_DIR / (INPUT_JSON.stem + "_incorrect_years.csv")
NO_YEAR_CSV = OUTPUT_DIR / (INPUT_JSON.stem + "_no_year.csv")
AUDIT_CSV = OUTPUT_DIR / (INPUT_JSON.stem + "_year_validation_audit.csv")
SUMMARY_JSON = OUTPUT_DIR / (INPUT_JSON.stem + "_year_check_summary.json")

# Optional references must match both the item identifier and the Arabic phrase.
# For a reference file beside this script, set:
# APPROVED_EXCEPTIONS_JSON = SCRIPT_DIR / "approved_exceptions.json"
APPROVED_EXCEPTIONS_JSON = None

PROGRESS_EVERY = 5000
READ_CHUNK_SIZE = 1024 * 1024
# ===================================================================

# The complete license remains in this single file when it is copied alone.
LICENSE_TEXT = """MIT License

Copyright (c) 2026 Hamid Reza Hakimi (validator adaptations)
Copyright 2026 EIS1600 (incorporated normalization and vocabulary)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""

# BEGIN_RECOGNITION_AND_IO_CODE


# ==========================================================================
# ARABIC NORMALIZATION
# ==========================================================================

# Self-contained Arabic normalization helpers.
#
# Vendored and adapted from ``openiti.helper.ara`` and
# ``eis1600.helper.ar_normalization`` so this package has no dependency on
# either project.
import re
from typing import Dict, Iterable

# Character replacements applied by heavy normalization: unify alif variants,
# alif maqsura, remove hamzas, unify ta marbuta.
_NORMALIZE_REPLACEMENTS = [
    ('أ', 'ا'), ('ٱ', 'ا'), ('آ', 'ا'), ('إ', 'ا'),  # alifs
    ('ى', 'ي'),                                      # alif maqsura
    ('ؤ', ''), ('ئ', ''), ('ء', ''),                 # hamzas
    ('ة', 'ه'),                                      # ta marbuta
]

# Arabic combining diacritics (signs, harakat, tanwīn, shadda, sukūn, superscript
# alif, Quranic annotation marks) and the tatweel/kashida — all removed. Built
# from explicit codepoint ranges so the Arabic-Indic digits (U+0660–0669),
# punctuation and letters between 0660–066F are NOT swept up.
_DIACRITIC_RANGES = [
    (0x0610, 0x061A), (0x0640, 0x0640), (0x064B, 0x065F), (0x0670, 0x0670),
    (0x06D6, 0x06DC), (0x06DF, 0x06E4), (0x06E7, 0x06E8), (0x06EA, 0x06ED),
]
_DIACRITICS_RE = re.compile(
    '[' + ''.join(f'{chr(a)}-{chr(b)}' if a != b else chr(a)
                  for a, b in _DIACRITIC_RANGES) + ']'
)
# Character-level input canonicalization (letters/digits are mapped 1:1 to their
# Arabic form; invisible marks are removed; unusual spaces become a plain space).
_INPUT_MAP = {
    # Persian/Urdu & presentation look-alikes -> Arabic
    'ی': 'ي', 'ﯼ': 'ي', 'ﯽ': 'ي',            # yeh
    'ک': 'ك', 'ﮎ': 'ك', 'ﮏ': 'ك', 'ﻙ': 'ك',   # kaf
    'ۀ': 'ة', 'ہ': 'ه', 'ﻫ': 'ه', 'ﻩ': 'ه',   # heh variants
    # Persian digits -> Arabic-Indic
    '۰': '٠', '۱': '١', '۲': '٢', '۳': '٣', '۴': '٤',
    '۵': '٥', '۶': '٦', '۷': '٧', '۸': '٨', '۹': '٩',
}
# Bidi/formatting controls, BOM and soft hyphen -> removed (they never separate
# tokens, so deleting them must not merge words).
for _cp in (0x00AD, 0x200E, 0x200F,
            0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
            0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF):
    _INPUT_MAP[chr(_cp)] = None
# Zero-width spaces/joiners and non-breaking/unusual spaces -> a plain space, so a
# token boundary marked by them is preserved (e.g. 'ثمان<ZWNJ>وأربعين').
for _cp in (0x200B, 0x200C, 0x200D,
            0x00A0, 0x2007, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000):
    _INPUT_MAP[chr(_cp)] = ' '
_INPUT_TRANSLATE = str.maketrans(_INPUT_MAP)


def normalize_input(text: str) -> str:
    """Canonicalize raw text before recognition.

    Strips Arabic diacritics and the tatweel; removes zero-width/bidi controls;
    normalizes non-breaking and other unusual spaces to a plain space; and maps
    non-Arabic look-alikes (Persian/Urdu yeh, kaf, heh; Persian digits) to their
    Arabic equivalents. Only removals change length; on already-clean,
    undiacritized text the mapping is 1:1, so character offsets are preserved.
    """
    return _DIACRITICS_RE.sub('', text).translate(_INPUT_TRANSLATE)


# Inline markers that break spelled-out numbers but carry no date meaning.
#  * Latin-script tokens — EIS1600 milestone markers (``ms027``), source ids
#    (``JK000412``, ``ara1``), page markers: a run with a letter is dropped
#    (``ست ms027 وسبعين`` would read as 6 instead of 76), a pure-digit run
#    (``748``) is kept.
#  * Editorial brackets/braces ``[ ]`` and ``{ }`` — critical editions wrap an
#    editor-supplied part of a date in them: ``سنة أربع عشرة [وثلاثمائة]`` would read
#    as 14 instead of 314, and ``سنة ست و { ثمانين ومائة }`` as 6, because the number
#    connector does not span the bracket.
_LATIN_TOKEN_RE = re.compile(r'[0-9A-Za-z]+')
_EDITORIAL_BRACKETS_RE = re.compile(r'[\[\]{}]')
_WHITESPACE_RE = re.compile(r'\s+')


def clean_text(text: str) -> str:
    """Strip inline markers that break number recognition, then collapse spaces.

    Removes Latin-script tokens (milestone/source/page markers, keeping pure-digit
    runs) and editorial square brackets, collapses whitespace and trims the ends.

    Unlike :func:`normalize_input`, this **changes the text length**, so character
    offsets no longer line up with the original text. Use it only when original
    character offsets are not required.
    """
    cleaned = _LATIN_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(0).isdigit() else ' ', text)
    cleaned = _EDITORIAL_BRACKETS_RE.sub(' ', cleaned)
    return _WHITESPACE_RE.sub(' ', cleaned).strip()


_ALIFS_REG = '[إأٱآا]'
# Includes the bare hamza 'ء' in the character class so that a denormalized
# pattern still matches its own source string (e.g. 'ماءة').
_HAMZAS_REG = '(?:[ؤئء]|[وي]ء)'


def normalize_ara_heavy(text: str) -> str:
    """Normalize Arabic text by simplifying alifs, alif maqsura, hamzas and
    ta marbuta, e.g. ``normalize_ara_heavy('قهوة') == 'قهوه'``."""
    for old, new in _NORMALIZE_REPLACEMENTS:
        text = text.replace(old, new)
    return text


def denormalize(text: str) -> str:
    """Replace normalizable characters with a regex snippet covering all
    spelling variants, e.g. ``denormalize('يحيى') == 'يحي[يى]'``."""
    text = re.sub(_ALIFS_REG, _ALIFS_REG, text)
    text = re.sub(r'[يى]\b', '[يى]', text)
    text = re.sub(r'[هة]\b', '[هة]', text)
    text = re.sub('[ؤئء]', _HAMZAS_REG, text)
    return text


def normalize_dict(vocabulary: Dict[str, int]) -> Dict[str, int]:
    """Return a copy of *vocabulary* with heavily-normalized keys.

    Entries are inserted in descending order of value so that when two keys
    collapse onto the same normalized form, the smaller value wins.
    """
    normalized = {}
    for key, val in sorted(vocabulary.items(), key=lambda item: item[1], reverse=True):
        normalized[normalize_ara_heavy(key)] = val
    return normalized


def create_opt_pattern(values: Iterable[str]) -> str:
    """Build a regex alternation of denormalized variants, longest first."""
    return '|'.join(sorted((denormalize(value) for value in values), key=len, reverse=True))



# ==========================================================================
# TEMPORAL VOCABULARY
# ==========================================================================

# Arabic vocabularies for temporal expressions.
#
# Dictionaries map Arabic (spelled-out) number words, month names, weekdays and
# date-category trigger words to their numeric values / category codes. The
# ``*_NOR`` variants have heavily-normalized keys and are used to look up
# matched (raw) text after normalizing it.
#
# Vocabulary adapted from ``eis1600.dates.date_patterns``.

ONES = {
        'واحد': 1, 'الواحد': 1, 'احدى': 1, 'احد': 1,
        'اثنين': 2, 'الاثنين': 2, 'اثنتين': 2, 'الاثنتين': 2, 'اثني': 2, 'اثنتي': 2,
        'ثنين': 2, 'ثنتين': 2, 'ثني': 2, 'ثنتي': 2,
        'أثنا': 2, 'اثنتان': 2,
        'ثلاث': 3, 'ثلث': 3, 'ثلاثة': 3, 'الثلاثة': 3,
        'اربع': 4, 'اربعة': 4, 'الاربعة': 4, 'أربع': 4, 'أربعة': 4, 'الأربعة': 4,
        'خمس': 5, 'خمسة': 5, 'الخمسة': 5,
        # نيف / بضع ("odd", "a few") are indeterminate approximators, not the value 5:
        # 'نيف وأربعين وثلاثمائة' is "three-hundred-and-forty-odd". Valued 0 so they are
        # consumed (the phrase still parses to its determinate 340) without inventing a 5,
        # and a bare 'سنة نيف' yields no year rather than 5.
        'نيف': 0, 'بضع': 0,
        'ست': 6, 'ستة': 6, 'الستة': 6,
        'سبع': 7, 'سبعة': 7, 'السبعة': 7,
        'ثماني': 8, 'ثمان': 8, 'ثمانية': 8, 'الثمانية': 8,
        'تسع': 9, 'تسعة': 9, 'التسعة': 9
}
ONES_NOR = normalize_dict(ONES)

# Feminine ordinal ones used in ordinal-year headings ('السنة السادسة والأربعون
# وست مئة' = 646). العاشرة = 10th; الحادية / الأولى = 1st; a following 'عشرة' makes a
# teen ('الحادية عشرة' = 11), a following 'والعشرين' a compound ('الحادية والعشرين'
# = 21). The tens/hundreds reuse TEN/HUNDRED.
YEAR_ORDINAL_ONES = {
        'الأولى': 1, 'الاولى': 1, 'الحادية': 1, 'الثانية': 2, 'الثالثة': 3, 'الرابعة': 4,
        'الخامسة': 5, 'السادسة': 6, 'السابعة': 7, 'الثامنة': 8, 'التاسعة': 9, 'العاشرة': 10
}
YEAR_ORDINAL_ONES_NOR = normalize_dict(YEAR_ORDINAL_ONES)

# Named years — years referred to by their event rather than a number. Opt-in
# (the recogniser only matches these when gazetteer mode is on) because a name is
# a weaker signal than a spelled/ digit year. Only well-established post-hijra
# names are listed; pre-hijra ones (عام الفيل، عام الحزن) are omitted since they
# have no positive Hijri year.
NAMED_YEARS = {
        'عام الفتح': 8, 'سنة الفتح': 8,                    # conquest of Mecca
        'عام الوفود': 9, 'سنة الوفود': 9,                  # year of delegations
        'عام حجة الوداع': 10, 'سنة حجة الوداع': 10, 'حجة الوداع': 10,  # farewell pilgrimage
        'عام الرمادة': 18, 'سنة الرمادة': 18,              # famine under Umar
        'عام الجماعة': 41, 'سنة الجماعة': 41               # accession of Muawiya
}
NAMED_YEARS_NOR = normalize_dict(NAMED_YEARS)

TEN = {
        'عشرة': 10, 'العشرة': 10, 'عشري': 10, 'عشر': 10,
        'عشرين': 20, 'عشرون': 20, 'العشرين': 20, 'العشرون': 20,
        'ثلاثين': 30, 'ثلاثون': 30, 'الثلاثين': 30, 'الثلاثون': 30,
        'اربعين': 40, 'اربعون': 40, 'الاربعين': 40, 'الاربعون': 40,
        'أربعين': 40, 'أربعون': 40, 'الأربعين': 40, 'الأربعون': 40,
        'خمسين': 50, 'خمسون': 50, 'الخمسين': 50, 'الخمسون': 50,
        'ستين': 60, 'ستون': 60, 'الستين': 60, 'الستون': 60,
        'سبعين': 70, 'سبعون': 70, 'السبعين': 70, 'السبعون': 70,
        'ثمانين': 80, 'ثمانون': 80, 'الثمانين': 80, 'الثمانون': 80,
        'تسعين': 90, 'تسعون': 90, 'التسعين': 90, 'التسعون': 90
}
TEN_NOR = normalize_dict(TEN)

HUNDRED = {
        'مائة': 100, 'ماية': 100, 'مية': 100, 'مئة': 100, 'ماءة': 100,
        'المائة': 100, 'الماية': 100, 'المية': 100, 'المئة': 100,
        'مائتين': 200, 'مئتين': 200, 'مايتين': 200, 'ميتين': 200, 'المائتين': 200,
        'ثلاثمائة': 300, 'ثلاث مائة': 300, 'ثلثمائة': 300, 'ثلث مائة': 300, 'ثلاثماية': 300, 'ثلاث ماية': 300,
        'ثلثماية': 300, 'ثلث ماية': 300, 'ثلاثمية': 300, 'ثلاث مية': 300, 'ثلثمية': 300, 'ثلث مية': 300,
        'ثلاثمئة': 300, 'ثلاث مئة': 300, 'ثلثمئة': 300, 'ثلث مئة': 300,
        'اربعمائة': 400, 'اربع مائة': 400, 'اربعماية': 400, 'اربع ماية': 400, 'اربعمية': 400, 'اربع مية': 400,
        'اربعمئة': 400, 'اربع مئة': 400,
        'خمسمائة': 500, 'خمس مائة': 500, 'خمسماية': 500, 'خمس ماية': 500, 'خمسمية': 500, 'خمس مية': 500, 'خمسمئة': 500,
        'خمس مئة': 500,
        'ستمائة': 600, 'ست مائة': 600, 'ستماية': 600, 'ست ماية': 600, 'ستمية': 600, 'ست مية': 600, 'ستمئة': 600,
        'ست مئة': 600,
        'سبعمائة': 700, 'سبع مائة': 700, 'سبعماية': 700, 'سبع ماية': 700, 'سبعمية': 700, 'سبع مية': 700, 'سبعمئة': 700,
        'سبع مئة': 700,
        'ثمانمائة': 800, 'ثمان مائة': 800, 'ثمانيمائة': 800, 'ثماني مائة': 800, 'ثمانماية': 800, 'ثمان ماية': 800,
        'ثمانيماية': 800, 'ثماني ماية': 800, 'ثمانمية': 800, 'ثمان مية': 800, 'ثمانيمية': 800, 'ثماني مية': 800,
        'ثمانمئة': 800, 'ثمان مئة': 800, 'ثمانيمئة': 800, 'ثماني مئة': 800,
        'تسعمائة': 900, 'تسع مائة': 900, 'تسعماية': 900, 'تسع ماية': 900, 'تسعمية': 900, 'تسع مية': 900, 'تسعمئة': 900,
        'تسع مئة': 900
}
HUNDRED_NOR = normalize_dict(HUNDRED)

THOUSAND = {'ألف': 1000, 'الف': 1000}
THOUSAND_NOR = normalize_dict(THOUSAND)

# Day-of-month ordinals: 'خامس عشر' = 5 + 10 = 15. ('خميس' is NOT included: it is
# the weekday الخميس (Thursday), not the ordinal "fifth" (خامس) — including it made
# 'الخميس الثلاثين' parse as 5 + 30 = 35.)
DAY_ONES = {
        'واحد': 1, 'حادي': 1, 'ثاني': 2, 'ثالث': 3, 'رابع': 4, 'خامس': 5, 'سادس': 6, 'سابع': 7,
        'ثامن': 8, 'تاسع': 9, 'عاشر': 10
}
DAY_ONES_NOR = normalize_dict(DAY_ONES)

DAY_TEN = {'عشرة': 10, 'عشري': 10, 'عشر': 10, 'عشرين': 20, 'عشرون': 20, 'ثلاثين': 30, 'ثلاثون': 30}
DAY_TEN_NOR = normalize_dict(DAY_TEN)

# Day-within-month formulas (exact-day forms only):
# * "elapsed" — 'لثلاث خلون من رجب' = "three (nights) elapsed of Rajab" => day 3.
#   The count uses cardinal ONES (+ a DAY_TEN), e.g. 'لخمس عشرة خلت' = 15.
# * "start" — 'غرة رمضان' / 'مستهل رمضان' => day 1.
# * "middle" — 'النصف من شعبان' / 'منتصف شعبان' => day 15.
# * "remaining" — 'لسبع بقين من رجب' = "seven (nights) remaining of Rajab" => the
#   day is (month length − count + 1), using the month's length (exact for the
#   year via convertdate, else the standard tabular length).
# * "last" — 'سلخ رمضان' = the last day of the month => its length.
# When the length is genuinely unknown (Dhū al-Ḥijja with no year: 29 or 30), the
# day is set to the sentinel -1 (see ``UNKNOWN_DAY`` in ``recogniser``).
DAY_ELAPSED = ('خلون', 'خلت', 'مضت', 'مضين', 'خلوت', 'خلا')
DAY_FIRST = ('غرة', 'مستهل')
DAY_MID = ('النصف', 'منتصف', 'نصف')
DAY_REMAINING = ('بقين', 'بقيت', 'بقيتا')
DAY_LAST = ('سلخ',)

# 1 = Sunday ... 7 = Saturday. Both 'يوم <day>' (day of) and 'ليلة <day>' (eve
# of) are recognized; classical texts date events to the night preceding a day,
# and 'ليلة الأربعاء' is conventionally associated with that weekday (Wednesday).
WEEKDAYS = {
        'يوم الأحد': 1, 'يوم الاثنين': 2, 'يوم الثلاثاء': 3, 'يوم الأربعاء': 4, 'يوم الخميس': 5, 'يوم الجمعة': 6,
        'يوم السبت': 7,
        'ليلة الأحد': 1, 'ليلة الاثنين': 2, 'ليلة الثلاثاء': 3, 'ليلة الأربعاء': 4, 'ليلة الخميس': 5,
        'ليلة الجمعة': 6, 'ليلة السبت': 7
}
WEEKDAYS_NOR = normalize_dict(WEEKDAYS)

# Bare weekday names (no يوم/ليلة prefix). These are trusted only *inside* a full
# year-anchored date phrase, right before the day/month (الخميس الثلاثين من رمضان),
# never on their own — a lone الجمعة is usually the Friday prayer, not a date. The
# ordinal day words (الحادي، الثاني، ...) differ from these, so they do not collide.
BARE_WEEKDAYS = {
        'الأحد': 1, 'الاثنين': 2, 'الثلاثاء': 3, 'الأربعاء': 4, 'الخميس': 5, 'الجمعة': 6, 'السبت': 7
}
BARE_WEEKDAYS_NOR = normalize_dict(BARE_WEEKDAYS)
# Lookup used by the year-anchored date parser, which may match either form.
WEEKDAYS_ALL_NOR = {**WEEKDAYS_NOR, **BARE_WEEKDAYS_NOR}

# Century ordinals: 'القرن الثامن' = the 8th century. Masculine ordinal forms with
# the article; compound teens through the 15th (the current Hijri century).
CENTURY_ORDINALS = {
        'الأول': 1, 'الثاني': 2, 'الثالث': 3, 'الرابع': 4, 'الخامس': 5, 'السادس': 6, 'السابع': 7,
        'الثامن': 8, 'التاسع': 9, 'العاشر': 10, 'الحادي عشر': 11, 'الثاني عشر': 12, 'الثالث عشر': 13,
        'الرابع عشر': 14, 'الخامس عشر': 15
}
CENTURY_ORDINALS_NOR = normalize_dict(CENTURY_ORDINALS)

# Islamic (Hijri) months, including common honorific variants.
# 'اخر' ("end [of]") is not a month; it is kept with the sentinel value -1 so
# the date regex still consumes it, but it is never emitted as a month value.
MONTHS = {
        'محرم': 1, 'شهر الله المحرم': 1, 'صفر': 2, 'صفر الخير': 2, 'ربيع': 3, 'ربيع الاول': 3, 'ربيع الثاني': 4,
        'ربيع الاخر': 4, 'جمادى الاول': 5, 'جمادى الاولى': 5, 'جمادى الاخرة': 6, 'جمادى الاخر': 6, 'جمادى الثانية': 6,
        'رجب': 7, 'رجب الفرد': 7, 'رجب المبارك': 7, 'شعبان': 8, 'شعبان المكرم': 8, 'رمضان': 9,
        'رمضان المعظم': 9, 'شوال': 10, 'ذي القعدة': 11, 'ذي قعدة': 11, 'ذي الحجة': 12, 'ذي حجة': 12, 'ذو القعدة': 11,
        'ذو قعدة': 11, 'ذو الحجة': 12, 'ذو حجة': 12, 'اخر': -1
}
MONTHS_NOR = normalize_dict(MONTHS)

# Standard (tabular) length of each Hijri month, used only as a fallback for the
# day-in-month sanity check when no year is known (with a year, the exact length
# is taken from ``convertdate``). Odd months have 30 days, even months 29; ذو
# الحجة is 29 or 30 (leap), so its maximum, 30, is used to avoid false warnings.
MONTH_STANDARD_LENGTH = {
        1: 30, 2: 29, 3: 30, 4: 29, 5: 30, 6: 29,
        7: 30, 8: 29, 9: 30, 10: 29, 11: 30, 12: 30,
}

# Words introducing a year statement ("in the year ..."), including the common
# proclitics و/ل/ب/ف on سنة/عام ('لسنة خمس' = "for the year 5", 'بعام'). The
# definite 'السنة' is included but treated as a weak cue in ``parse_year`` (it also
# heads "per year" rates and reign years), so it is trusted only with a digit year
# or a hundreds/thousands component.
SANA = sorted([
    'سنة', 'وسنة', 'لسنة', 'بسنة', 'فسنة', 'السنة',
    'عام', 'وعام', 'لعام', 'بعام', 'فعام',
    'في حدود سنة', 'في حدود',
], key=len, reverse=True)

# Trigger words in the context preceding a date, mapped to the date class:
# B = birth, D = death, P = pilgrimage (hajj), K = knowledge transmission
# (heard/narrated/read/licensed), O = office/appointment. X = unclassified.
DATE_CATEGORIES_DICT = {
       # Birth. 'ولاد'/'ميلاد' are stems that also match ولادته / ميلاده.
       'ولد': 'B', 'مولد': 'B', 'ولاد': 'B', 'ميلاد': 'B',
       # Death. 'وفات' matches the suffixed noun وفاته / وفاتها; 'متوفى' the
       # participle المتوفى (the ال is consumed by DATE_CATEGORY_PATTERN).
       'مات': 'D', 'موت': 'D', 'توفي': 'D', 'وفاة': 'D', 'وفات': 'D', 'متوفى': 'D',
       'حج': 'P',
       'سمع': 'K', 'روى': 'K', 'روا': 'K', 'قرا': 'K', 'قرئ': 'K', 'قراء': 'K', 'اجاز': 'K', 'حدث': 'K',
       'استقر': 'O', 'انفصل': 'O', 'ولي': 'O', 'قاضي': 'O', 'نائب': 'O', 'صاحب': 'O', 'أعمال': 'O'
}
DATE_CATEGORIES_NOR = normalize_dict(DATE_CATEGORIES_DICT)

DATE_CATEGORIES = sorted(set(DATE_CATEGORIES_DICT.values())) + ['X']



# ==========================================================================
# NUMERIC YEAR EXTRACTION
# ==========================================================================

# Numeric year extraction for the transaction-year field.
#
# Numeric recognition uses the EIS1600 normalization and number vocabularies.
# It does not infer an omitted century from a stored target value, consult a
# gazetteer, or convert other calendar eras.  The caller handles approved
# item-specific exceptions and period representatives before calling this module.
#
# The input is a year *field*, which may nevertheless contain a complete sentence,
# an age, a day, a source marker, or several alternative dates.  Recognition and
# context filtering are deliberately separate so those other numbers are not
# silently accepted as calendar years.


import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple



def _norm(value: str) -> str:
    return normalize_ara_heavy(normalize_input(value))


_CARDINAL: Dict[str, int] = {
    **ONES_NOR, **TEN_NOR, **HUNDRED_NOR, **THOUSAND_NOR,
}
# Regular inflections supplement, rather than replace, the supplied dictionary.
_CARDINAL.update({_norm(k): v for k, v in {
    "اثنان": 2, "اثنا": 2, "اثنتا": 2, "ثنتان": 2,
    "واحدة": 1,
    "مائتان": 200, "مئتان": 200, "ماتين": 200,
    "ألفان": 2000, "ألفين": 2000,
}.items()})
for _word in ("احد", "واحد", "اثنين", "ثلاث", "اربع", "خمس", "ست", "سبع", "ثمان", "ثماني", "تسع", "عشر"):
    if _word in _CARDINAL:
        _CARDINAL.setdefault(_word + "ا", _CARDINAL[_word])
_ORDINAL: Dict[str, int] = {**YEAR_ORDINAL_ONES_NOR, **DAY_ONES_NOR}
_ORDINAL.update({_norm(k): v for k, v in {"الأول": 1, "اول": 1}.items()})
for _table in (_CARDINAL, _ORDINAL):
    for _word, _value in list(_table.items()):
        if " " not in _word and not _word.startswith("ال"):
            _table.setdefault("ال" + _word, _value)
_LEXICON = {**_CARDINAL, **_ORDINAL}
_HUNDREDS = dict(HUNDRED_NOR)
for _word, _value in list(_HUNDREDS.items()):
    if not _word.startswith("ال"):
        _HUNDREDS.setdefault("ال" + _word, _value)

_TOKEN_RE = re.compile(r"[ء-ي]+|[0-9]+|[^\s]", re.UNICODE)
_PUNCT = set(".,،؛:;!?؟()[]{}*#@\"'«»")
_DASHES = {"-", "–", "—", "−"}
_YEAR_CUES = {"سنه", "السنه", "سنتي", "سنتا", "سني", "عام", "العام", "عامي", "سن"}
_DATE_MODIFIERS = {
    "في", "فيها", "من", "نحو", "حوالي", "قرابه", "حدود", "الحدود",
    "اوائل", "اواخر", "اخر", "اول", "منتصف", "نصف", "قرب", "تقريبا",
    "بعد", "قبل", "بين", "الي", "و", "او", "قيل", "وقيل", "حتي",
    "ه", "هجري", "هجريه", "الهجريه", "الهجري", "الهجره", "للهجره",
    "ق", "م", "للميلاد", "للمسيح", "ميلادي", "ميلاديه",
}
_AGE_PREFIX = re.compile(
    r"(?:\b(?:عمره|عمرها|عمر|سنه|سنها|سنهما|بلغ|بلغت|له|لها|عن|ابن|بن|ابو|ابي|ابا|بنت)\s*)$"
)
_OTHER_ERA = re.compile(
    r"^(?:\s|[.,،؛:;()\[\]\-–—])*"
    r"(?:من\s+(?:النبوه|المبعث|البعثه|ملكه|ملك|خلافته|خلافه|ولايته|ولايه|"
    r"سلطنته|سلطنه|دولته|دوله|امارته|اماره|مولد(?:ه|ها)?|ميلاد(?:ه|ها)?)|"
    r"من\s+حين\s+(?:نب|نبي|بعث|ارسل)\b|ل?غلبه\s+(?:ال)?اسكندر|"
    r"من\s+غلبه\s+(?:ال)?اسكندر|رباني\b)"
)
_CE_SUFFIX = re.compile(
    r"^(?:\s|[.,،:;()\[\]])*(?:ق\s*\.?\s*م\b|م\b|"
    r"ميلادي(?:ه)?\b|الميلادي(?:ه)?\b|للميلاد\b|للمسيح\b|"
    r"(?:ال)?(?:قبطي|قبطيه|شمسي|شمسيه|رومي|روميه|سرياني|سريانيه|يوناني|يونانيه)\b|"
    r"(?:قبل|بعد)\s+(?:الميلاد|المسيح)\b)"
)
_CE_PREFIX = re.compile(
    r"\b(?:الميلاد|المسيح|ميلادي(?:ه)?|الميلادي(?:ه)?|للميلاد|للمسيح|"
    r"(?:ال)?(?:قبطي|قبطيه|شمسي|شمسيه|رومي|روميه|سرياني|سريانيه|يوناني|يونانيه))"
    r"\s*(?:(?:سنه|عام)\s*)?(?:ب|بنحو\s*)?$"
)
_AH_SUFFIX = re.compile(
    r"^(?:\s|[.,،:;()\[\]])*(?:ه\b|هجري(?:ه)?\b|الهجري(?:ه)?\b|"
    r"للهجره\b|من\s+(?:ال)?هجره\b|ق\s*\.?\s*ه\b|قبل\s+(?:ال)?هجره\b)"
)
_BH_SUFFIX = re.compile(
    r"^(?:\s|[.,،:;()\[\]])*(?:ق\s*\.?\s*ه\b|"
    r"(?:(?:سنه|سنين|سنوات|عام|عاما|اعوام)\s+)?قبل\s+(?:ال)?هجره\b|"
    r"قبل\s+ان\s+يهاجر\b)"
)
_BH_PREFIX = re.compile(r"قبل\s+(?:ال)?هجره\s*(?:ب|بنحو\s*)?$")
_MONEY_SUFFIX = re.compile(
    r"^\s*(?:الف\s+)?(?:دينار|دنانير|درهم|دراهم|فلس|فلوس|قيراط|قراريط|"
    r"مثقال|مثاقيل|رطل|ارطال|قنطار|قناطير|جنيه|دولار)\b"
)
_DURATION_SUFFIX = re.compile(
    r"^\s*(?:سنه|سنين|سنون|سنوات|عاما|اعوام|عامين|شهرا|شهر|اشهر|شهور|"
    r"يوما|ايام|ليله|ليال|ليالي|ليال)\b"
)
_SOLAR_MONTHS = re.compile(
    r"\b(?:يناير|فبراير|مارس|ابريل|مايو|يونيو|يوليو|اغسطس|سبتمبر|اكتوبر|"
    r"نوفمبر|ديسمبر|كانون|تشرين|شباط|اذار|نيسان|ايار|حزيران|تموز|ايلول|"
    r"مسرى|مسري|برموده|برمودة|القبطي|السرياني)\b"
)
_DATE_VERB = re.compile(
    r"\b[وف]?(?:توفي|توفيت|توفى|مات|ماتت|ولد|ولدت|مولده|مولدها|وفاته|وفاتها|"
    r"وفاه|وفاة|قتل|مقتله|استشهد|هلك|ارخ|استهل|استهلت|عام|سنه|حدود)\b"
)
_WEEKDAYS = {"الاحد", "الاثنين", "الثلاثاء", "الاربعاء", "الخميس", "الجمعه", "السبت"}
_MONTHS = sorted((m for m, value in MONTHS_NOR.items() if value > 0), key=len, reverse=True)
_MONTH_RE = re.compile(r"(?<![ء-ي])(?:" + "|".join(re.escape(m) for m in _MONTHS) + r")(?![ء-ي])")


@dataclass(frozen=True)
class Token:
    word: str
    start: int
    end: int


@dataclass(frozen=True)
class Atom:
    value: int
    start: int
    end: int
    rank: int
    digit: bool = False
    ordinal: bool = False
    prefix: str = ""


@dataclass(frozen=True)
class Number:
    value: int
    start: int
    end: int
    parts: Tuple[Tuple[int, int], ...]
    digit: bool = False
    ordinal: bool = False
    prefix: str = ""
    note: str = ""


def _rank(value: int) -> int:
    if value >= 1000:
        return 3
    if value >= 100:
        return 2
    if value >= 10:
        return 1
    return 0


def _prepare(text: str) -> str:
    text = normalize_input(text)
    # Edition-supplied biographical date ranges remain recognizable after the
    # upstream cleaner removes their square brackets.  A lone leading dash in
    # a biographical bracket is an absent first endpoint, not a minus sign.
    text = re.sub(r"\[\s*(\d{1,4})\s*[-–—]\s*(\d{1,4})\s*\]", r" سنة \1 - \2 ", text)
    text = re.sub(r"(?<=[ء-ي])\s*\[\s*[-–—]\s*(\d{1,4})\s*\]", r" سنة \1 ", text)

    def bracket_reference(match: re.Match) -> str:
        # [392] after an already written-out year is reference markup.  By
        # contrast [165] alone and سنة [165] contain the actual numeric year.
        if text.strip() == match.group().strip():
            return match.group()
        before = _norm(text[:match.start()]).rstrip()
        if re.search(r"(?:سنه|عام)\s*$", before):
            return match.group()
        preceding = re.findall(r"[ء-ي]+", before)
        if preceding:
            last_word = preceding[-1]
            if last_word in _LEXICON or (last_word.startswith("و") and last_word[1:] in _LEXICON):
                return " "
        return match.group()

    text = re.sub(r"\[\s*\d+\s*\]", bracket_reference, text)
    # Preserve explicit English era labels before clean_text removes Latin tokens.
    text = re.sub(r"(?i)(?<![A-Za-z])B\.?\s*C\.?(?:\s*E\.?)?(?![A-Za-z])", " قبل الميلاد ", text)
    text = re.sub(r"(?i)(?<![A-Za-z])(?:A\.?\s*D\.?|C\.?\s*E\.?)(?![A-Za-z])", " ميلادي ", text)
    text = _norm(clean_text(text))
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    # Clear date formats: only the year survives, not the day and month.
    text = re.sub(r"\b([0-3]?[0-9])[/\.]([01]?[0-9])[/\.](\d{3,4})\b", r" سنه \3 ", text)
    text = re.sub(r"\b(\d{3,4})[-/]([01]?[0-9])[-/]([0-3]?[0-9])\b", r" سنه \1 ", text)

    def footnote(match: re.Match) -> str:
        if text.strip() == match.group().strip():
            return match.group()
        before = text[:match.start()].rstrip()
        after = text[match.end():].lstrip()
        word = re.match(r"[ء-ي]+", after)
        follows_number_word = bool(word and (word.group() in _LEXICON or word.group().lstrip("و") in _LEXICON))
        if re.search(r"(?:سنه|عام)\s*$", before) and not follows_number_word:
            return match.group()
        return " "

    text = re.sub(r"\(\s*[0-9]+\s*\)", footnote, text)
    # Common extraction/OCR joins, only when a known numeric word follows.
    words = sorted((w for w in _LEXICON if " " not in w), key=len, reverse=True)
    text = re.sub(r"\b(سنه|عام)(?=(?:" + "|".join(map(re.escape, words)) + r")(?![ء-ي]))", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def _atom(tokens: Sequence[Token], index: int) -> Optional[Atom]:
    if index >= len(tokens):
        return None
    raw = tokens[index].word
    if raw.isdecimal():
        return Atom(int(raw), index, index + 1, 4, digit=True)
    variants = [(raw, "")]
    if len(raw) > 1 and raw[0] in "وبلف":
        variants.append((raw[1:], raw[0]))
    for word, prefix in variants:
        if index + 1 < len(tokens):
            # No conjunction may intervene: خمس مائة = 500; خمس ومائة = 105.
            compound = word + " " + tokens[index + 1].word
            if compound in _HUNDREDS:
                value = _HUNDREDS[compound]
                return Atom(value, index, index + 2, 2, prefix=prefix)
        if word in _LEXICON:
            value = _LEXICON[word]
            return Atom(value, index, index + 1, _rank(value), ordinal=word in _ORDINAL, prefix=prefix)
    return None


def _numbers(tokens: Sequence[Token]) -> List[Number]:
    result: List[Number] = []
    index = 0
    while index < len(tokens):
        first = _atom(tokens, index)
        if first is None:
            index += 1
            continue
        atoms = [first]
        end = first.end
        invalid = False
        while not first.digit and end < len(tokens):
            cursor = end
            connector = False
            # Commas and a closing alternative dash may interrupt a joined suffix.
            if tokens[cursor].word in {",", "،", "-", "–", "—"}:
                cursor += 1
            if cursor < len(tokens) and tokens[cursor].word == "و":
                connector = True
                cursor += 1
            next_atom = _atom(tokens, cursor)
            if next_atom is None or next_atom.digit:
                break
            connector = connector or next_atom.prefix == "و"
            if cursor != end and not connector:
                break
            if next_atom.prefix not in {"", "و"}:
                break
            if next_atom.rank in {a.rank for a in atoms}:
                break
            if next_atom.ordinal and not connector:
                break
            if next_atom.rank == 3 and not connector and atoms:
                # N ألف with no conjunction is multiplication, normally an amount.
                invalid = True
            atoms.append(next_atom)
            end = next_atom.end
        value = sum(a.value for a in atoms)
        if invalid:
            value = 0
        result.append(Number(value, first.start, end,
                             tuple((a.rank, a.value) for a in atoms),
                             first.digit, first.ordinal, first.prefix,
                             "multiplicative amount" if invalid else ""))
        index = end
    return result


def _slice(text: str, tokens: Sequence[Token], start: int, end: int) -> str:
    if start >= end or not tokens:
        return ""
    return text[tokens[start].start:tokens[end - 1].end]


def _gap(tokens: Sequence[Token], first: Number, second: Number) -> List[str]:
    return [t.word for t in tokens[first.end:second.start]]


def _joined_years(tokens: Sequence[Token], first: Number, second: Number) -> Optional[str]:
    gap = _gap(tokens, first, second)
    meaningful = [w for w in gap if w not in _PUNCT]
    # A slash after an era marker switches calendars rather than sharing an era.
    if "/" in meaningful and any(w in {"ه", "م", "هجري", "ميلادي"} for w in meaningful):
        return None
    alt = any(w in {"او", "قيل", "وقيل"} for w in meaningful)
    ranged = any(w in _DASHES or w in {"الي", "/"} for w in meaningful)
    allowed = _YEAR_CUES | {"او", "قيل", "وقيل", "الي", "ه", "هجري", "هجريه", "و", "/"} | _DASHES
    if meaningful and all(w in allowed for w in meaningful):
        if alt:
            return "alternative"
        if ranged:
            return "range"
        if any(w in {"و", "وسنه", "وعام"} for w in meaningful):
            return "range"
    if (any(w in {"فرغ", "وفرغ", "ففرغ"} for w in meaningful)
            and all(w in _YEAR_CUES | {"فرغ", "وفرغ", "ففرغ", "ثم", "في", "من", "و"} for w in meaningful)):
        return "range"
    return None


def _specific_arithmetic(text: str, tokens: Sequence[Token], numbers: List[Number]) -> List[Number]:
    """Compose ordinal offsets and explicit before/after arithmetic only."""
    output: List[Number] = []
    index = 0
    while index < len(numbers):
        number = numbers[index]
        if index + 2 < len(numbers):
            hundred, century = numbers[index + 1:index + 3]
            if (_gap(tokens, number, hundred) == ["من"] and hundred.value == 100
                    and century.ordinal and not _gap(tokens, hundred, century)
                    and 1 <= century.value <= 20 and 1 <= number.value <= 100):
                value = 100 * (century.value - 1) + number.value
                output.append(replace(number, value=value, end=century.end,
                                      parts=((4, value),), note="year within numbered century"))
                index += 3
                continue
        if index + 1 < len(numbers):
            base = numbers[index + 1]
            gap = _gap(tokens, number, base)
            gap_words = [w for w in gap if w not in _PUNCT]
            if (gap_words in (["في"], ["يعني"], ["اعني"])
                    and not number.digit and not base.digit
                    and number.value > 0 and base.value >= 10
                    and max(rank for rank, value in number.parts) < min(rank for rank, value in base.parts)):
                value = number.value + base.value
                output.append(replace(number, value=value, end=base.end,
                                      parts=number.parts + base.parts,
                                      note="explicit additive number components"))
                index += 2
                continue
            if (gap in (["بعد"], ["قبل"]) and 0 < number.value < 100
                    and base.value >= 100 and base.value % 100 == 0):
                value = base.value + number.value if gap == ["بعد"] else base.value - number.value
                output.append(replace(number, value=value, end=base.end,
                                      parts=((4, value),), note="explicit before/after arithmetic"))
                index += 2
                continue
        before = text[:tokens[number.start].start]
        after = text[tokens[number.end - 1].end:]
        relation = re.search(r"\b(قبل|بعد)\s+(?:(?:سنه|عام)\s+)?$", before)
        if relation:
            offset = re.match(r"\s*ب(?:نحو\s*)?(سنه|عام|سنتين|عامين)\b", after)
            if offset:
                delta = 2 if offset.group(1) in {"سنتين", "عامين"} else 1
                value = number.value + (delta if relation.group(1) == "بعد" else -delta)
                number = replace(number, value=value, parts=((4, value),), note="explicit before/after arithmetic")
            elif index + 1 < len(numbers):
                offset_number = numbers[index + 1]
                between = _gap(tokens, number, offset_number)
                tail = text[tokens[offset_number.end - 1].end:]
                if (offset_number.prefix == "ب" and not between
                        and re.match(r"\s*(?:سنين|سنوات|اعوام|سنه|عاما)\b", tail)):
                    value = number.value + (offset_number.value if relation.group(1) == "بعد" else -offset_number.value)
                    number = replace(number, value=value, parts=((4, value),), note="explicit before/after arithmetic")
        output.append(number)
        index += 1
    return output


def _year_cue(tokens: Sequence[Token], number: Number) -> bool:
    before = [t.word for t in tokens[max(0, number.start - 5):number.start] if t.word not in _PUNCT]
    for word in reversed(before):
        if word in _YEAR_CUES or (len(word) > 1 and word[0] in "وبلف" and word[1:] in _YEAR_CUES):
            return True
        if word not in _DATE_MODIFIERS and word not in _DASHES:
            return False
    return False


def _suffix(text: str, tokens: Sequence[Token], number: Number) -> str:
    return text[tokens[number.end - 1].end:]


def _prefix(text: str, tokens: Sequence[Token], number: Number) -> str:
    return text[:tokens[number.start].start]


def _plain_numeric_field(tokens: Sequence[Token], numbers: Sequence[Number]) -> bool:
    occupied = {i for n in numbers for i in range(n.start, n.end)}
    for i, token in enumerate(tokens):
        if i in occupied or token.word in _PUNCT or token.word in _DASHES or token.word == "/":
            continue
        word = token.word
        if word in _YEAR_CUES | _DATE_MODIFIERS:
            continue
        if len(word) > 1 and word[0] in "وفب" and word[1:] in _YEAR_CUES | _DATE_MODIFIERS:
            continue
        return False
    return bool(numbers)


def _context_rejection(text: str, tokens: Sequence[Token], number: Number,
                       month_spans: Sequence[Tuple[int, int]]) -> Optional[str]:
    start = tokens[number.start].start
    end = tokens[number.end - 1].end
    before, after = text[:start], text[end:]
    cue = _year_cue(tokens, number)
    if number.value <= 0 or number.value > 9999:
        return "zero, missing endpoint, or non-year amount"
    if any(start < stop and end > begin for begin, stop in month_spans):
        return "month name or ordinal within a month name"
    if tokens[number.start].word in _WEEKDAYS:
        return "weekday"
    if _OTHER_ERA.match(after):
        return "regnal, mission, or other non-Hijri era"
    if _CE_SUFFIX.match(after):
        return "explicit non-Hijri calendar"
    if _CE_PREFIX.search(before):
        return "explicit non-Hijri calendar"
    if _MONEY_SUFFIX.match(after):
        return "monetary or measured amount"
    if not cue and not _BH_PREFIX.search(before) and not _BH_SUFFIX.match(after):
        if _DURATION_SUFFIX.match(after):
            return "age, day, or elapsed duration"
        if _AGE_PREFIX.search(before[-70:]):
            return "age or elapsed duration"
        if re.search(r"\b(?:الطبقه|طبقه|الجزء|جزء|الفصل|فصل|الباب|باب|المجلد|رقم)\s*$", before):
            return "section or entry number"
        if number.value <= 31:
            tail = re.sub(r"^\s*(?:من\s+)?(?:شهر\s+)?", "", after)
            if _MONTH_RE.match(tail) or re.match(r"^(?:خلون|خلت|بقين|بقيت|مضين|مضت)\b", tail):
                return "day of month"
        if re.search(r"\b(?:يوم|ليله|ليلة)\s*$", before):
            return "day of month"
    # Solar month + a year belongs to another era unless explicitly marked AH.
    preceding_words = " ".join(t.word for t in tokens[max(0, number.start - 12):number.start])
    if _SOLAR_MONTHS.search(preceding_words) and not _AH_SUFFIX.match(after):
        # A later Islamic month/year cue overrides the earlier solar date context.
        solar = list(_SOLAR_MONTHS.finditer(preceding_words))[-1]
        remainder = preceding_words[solar.end():]
        if not _MONTH_RE.search(remainder):
            return "solar-month or other-calendar date"
    if not cue and number.digit and not before.strip(" -–—([{"):
        if re.match(r"\s*[-–—]\s*[ء-ي]", after) and not _AH_SUFFIX.match(after):
            return "leading numbered-entry label"
    return None


def extract_numeric_years(text: str) -> dict:
    """Return independently extracted Hijri candidates and a diagnostic reason.

    ``years`` is a sorted tuple of integers.  Ranges contribute endpoints only.
    Explicit before-Hijra values are negative.  No target digit value is accepted
    by this function, so an omitted century cannot be reverse-engineered from it.
    """
    if not isinstance(text, str) or not text.strip():
        return {"years": (), "reason": "No text from which to extract a numeric Hijri year."}
    normalized = _prepare(text)
    if (re.search(r"\b\d+\s*[-–—]\s*\d+\s*/\s*\d+\s*[-–—]\s*\d+\b", normalized)
            and not re.search(r"(?<![ء-ي])ه(?![ء-ي])|هجر|ميلاد|للمسيح", normalized)):
        return {"years": (), "reason": "Unlabelled dual numeric ranges: their calendars cannot be assigned independently."}
    if re.fullmatch(r"\s*\d{1,2}\s*/\s*\d{1,2}\s*", normalized):
        return {"years": (), "reason": "An unlabelled short slash expression may be a page reference or day/month, not an identifiable year."}
    tokens = [Token(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(normalized)]
    numbers = _specific_arithmetic(normalized, tokens, _numbers(tokens))
    if not numbers:
        return {"years": (), "reason": "No numeric year expression was recognized in the supplied field."}
    for i, n in enumerate(numbers):
        if i and not n.digit and not numbers[i - 1].digit:
            previous = numbers[i - 1]
            gap_words = _gap(tokens, previous, n)
            conjunction = n.prefix == "و" or "و" in gap_words
            repeated_ranks = {rank for rank, part in previous.parts}.intersection(rank for rank, part in n.parts)
            if (conjunction and repeated_ranks
                    and all(word in {"و", ",", "،"} for word in gap_words)):
                return {"years": (), "reason": "ambiguous_compound_number: connected written number components repeat a unit, tens, hundreds, or thousands rank without an explicit alternative, range, or repeated year cue; no partial year or guessed sum is accepted."}
        if i and n.digit and numbers[i - 1].digit:
            previous = numbers[i - 1]
            if previous.value >= 100 and n.value >= 100 and not _gap(tokens, previous, n):
                return {"years": (), "reason": "ambiguous_calendar_pairs: adjacent full numeric years lack calendar labels or an explicit separator."}
        if 0 < i < len(numbers) - 1 and n.digit:
            previous, following = numbers[i - 1], numbers[i + 1]
            if (not previous.digit and not following.digit
                    and not _gap(tokens, previous, n) and not _gap(tokens, n, following)):
                return {"years": (), "reason": "ambiguous_inline_digit: an unmarked digit interrupts a written-out number; no partial component is accepted as a year."}
        if i:
            previous = numbers[i - 1]
            gap_words = [word for word in _gap(tokens, previous, n) if word not in _PUNCT]
            if gap_words == ["وقبل"] and previous.value < 100 <= n.value:
                return {"years": (), "reason": "malformed_alternative_connector: وقبل separates an incomplete year from a fuller number; no correction to وقيل or guessed year is made."}
    month_spans = [(m.start(), m.end()) for m in _MONTH_RE.finditer(normalized)]
    plain = _plain_numeric_field(tokens, numbers)
    rejections = [_context_rejection(normalized, tokens, n, month_spans) for n in numbers]
    for i in range(1, len(numbers)):
        n, previous = numbers[i], numbers[i - 1]
        if (previous.digit and not n.digit and not n.prefix
                and len([part for rank, part in n.parts if part > 0]) == 1
                and not _gap(tokens, previous, n)):
            rejections[i] = "unconnected written fragment after a complete numeric year"
    cues = [_year_cue(tokens, n)
            or bool(_AH_SUFFIX.match(_suffix(normalized, tokens, n)))
            or bool(_BH_SUFFIX.match(_suffix(normalized, tokens, n)))
            or bool(_BH_PREFIX.search(_prefix(normalized, tokens, n)))
            for n in numbers]
    links = [_joined_years(tokens, numbers[i], numbers[i + 1]) for i in range(len(numbers) - 1)]
    groups: List[List[int]] = []
    for i in range(len(numbers)):
        if i and links[i - 1] is not None:
            groups[-1].append(i)
        else:
            groups.append([i])
    results = set()
    notes = set()
    excluded = set()
    for group in groups:
        # The last endpoint's explicit era also applies to unlabelled endpoints.
        last = group[-1]
        ce_group = bool(_CE_SUFFIX.match(_suffix(normalized, tokens, numbers[last])))
        bh_group = bool(_BH_SUFFIX.match(_suffix(normalized, tokens, numbers[last])))
        shared_cue = any(cues[i] for i in group)
        alternative = len(group) > 1 and any(links[i] == "alternative" for i in group[:-1])
        for i in group:
            n = numbers[i]
            rejection = rejections[i]
            if ce_group and not _AH_SUFFIX.match(_suffix(normalized, tokens, n)):
                rejection = "explicit non-Hijri calendar"
            if rejection:
                excluded.add(rejection)
                continue
            before = _prefix(normalized, tokens, n)
            after = _suffix(normalized, tokens, n)
            date_context = bool(_DATE_VERB.search(" ".join(t.word for t in tokens[max(0, n.start - 7):n.start])))
            if n.value < 10 and len(n.parts) < 2:
                date_context = False
            if n.digit and n.value > 31 and _MONTH_RE.search(before[-100:]):
                date_context = True
            if not (plain or shared_cue or date_context):
                excluded.add("number lacks a calendar-year context")
                continue
            value = n.value
            if alternative and not n.digit and n.parts:
                max_rank = max(rank for rank, part in n.parts if part > 0) if value else -1
                inherited = {}
                ambiguous = False
                for other_i in group:
                    other = numbers[other_i]
                    # A single complete hundred/thousand is an alternative in
                    # its own right, not a shared suffix (ثلاث أو ثلاثمائة).
                    if other.digit or len([part for rank, part in other.parts if part > 0]) < 2:
                        continue
                    for rank, part in other.parts:
                        if max_rank < rank < 4:
                            if rank in inherited and inherited[rank] != part:
                                ambiguous = True
                            inherited[rank] = part
                if ambiguous:
                    excluded.add("ambiguous shared components across alternative years")
                    continue
                if inherited:
                    value += sum(inherited.values())
                    notes.add("explicit number components shared across alternatives")
            elif len(group) > 1 and not n.digit and value < 100:
                # A connected range may share an explicitly written century in
                # either direction.  Do not invent a century rollover: retain a
                # literal short endpoint if inheritance reverses the range.
                earlier = [numbers[j] for j in group if j < i and not numbers[j].digit and numbers[j].value >= 100]
                later = [numbers[j] for j in group if j > i and not numbers[j].digit and numbers[j].value >= 100]
                anchor = earlier[-1] if earlier else (later[0] if later else None)
                if anchor is not None and len([part for rank, part in anchor.parts if part > 0]) >= 2:
                    shared = sum(part for rank, part in anchor.parts if rank in {2, 3})
                    proposed = value + shared
                    ordered = proposed >= anchor.value if earlier else proposed <= anchor.value
                    if shared and ordered:
                        value = proposed
                        notes.add("explicit century shared across range endpoints")
            if _BH_SUFFIX.match(after) or _BH_PREFIX.search(before) or (bh_group and not _AH_SUFFIX.match(after)):
                value = -abs(value)
            # A leading minus is a sign only at the start or immediately after a year cue.
            if n.start and tokens[n.start - 1].word in {"-", "−"}:
                preceding = tokens[:n.start - 1]
                if not preceding or preceding[-1].word in _YEAR_CUES:
                    value = -abs(value)
            results.add(value)
            if n.note:
                notes.add(n.note)
    years = tuple(sorted(results))
    if years:
        reason = "Recognized numeric Hijri year candidate(s); ranges use endpoints only."
        if notes:
            reason += " Applied: " + "; ".join(sorted(notes)) + "."
        if excluded:
            reason += " Ignored: " + "; ".join(sorted(excluded)) + "."
    else:
        reason = "No independently identifiable numeric Hijri year in the supplied field."
        if excluded:
            reason += " Excluded: " + "; ".join(sorted(excluded)) + "."
    return {"years": years, "reason": reason}



# ==========================================================================
# PERIOD REPRESENTATIVES
# ==========================================================================

# Represent year periods using the conventions documented in README.md.
#
# These are representative numbers, not claims that an event occurred in the
# last year of its century.  An empty ``years`` tuple means that a period was
# present but could not supply a supported Hijri representative.  ``None`` lets
# the caller continue with its ordinary year parser.

import re
from typing import Dict, List, Optional, Tuple



def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_ara_heavy(normalize_input(text))).strip()


def _alternation(words) -> str:
    return "(?:" + "|".join(
        re.escape(word).replace(r"\ ", r"\s+")
        for word in sorted(set(words), key=len, reverse=True)
    ) + ")"


# Use the temporal vocabulary for component values.
# Generate grammatical combinations rather than listing corpus phrases.
_ORDINALS = dict(CENTURY_ORDINALS_NOR)
_ORDINALS.update(YEAR_ORDINAL_ONES_NOR)
for _period_vocab_word, _period_vocab_value in DAY_ONES_NOR.items():
    if _period_vocab_word != _normalise("واحد"):
        _ORDINALS.setdefault("ال" + _period_vocab_word, _period_vocab_value)
_UNIT_ORDINALS = {word: value for word, value in _ORDINALS.items()
                  if " " not in word and 1 <= value <= 9}
for _period_vocab_word, _period_vocab_value in _UNIT_ORDINALS.items():
    for _teen in (_normalise("عشر"), _normalise("عشرة")):
        _ORDINALS[_period_vocab_word + " " + _teen] = _period_vocab_value + 10
    for _ten, _ten_value in TEN_NOR.items():
        if _ten.startswith("ال") and _ten_value >= 20:
            _ORDINALS[_period_vocab_word + " و" + _ten] = _period_vocab_value + _ten_value
            _ORDINALS[_period_vocab_word + " و " + _ten] = _period_vocab_value + _ten_value
for _period_vocab_word, _period_vocab_value in TEN_NOR.items():
    if _period_vocab_word.startswith("ال"):
        _ORDINALS.setdefault(_period_vocab_word, _period_vocab_value)
_ORDINAL_PATTERN = "(?:" + _alternation(_ORDINALS) + r"|\d{1,2})(?!\w)"


def _ordinal(text: str) -> Optional[int]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if cleaned.isdigit():
        value = int(cleaned)
        return value if 1 <= value <= 99 else None
    return _ORDINALS.get(cleaned)


_CENTURY_NOUNS = {_normalise(word) for word in
                  ("القرن", "قرن", "المائة", "المئة", "الماية", "المية")}
_NOUN_FORMS = set()
for _noun in _CENTURY_NOUNS:
    for _period_word_prefix in ("", "و", "ف", "ب", "ك", "وب", "فب"):
        _NOUN_FORMS.add(_period_word_prefix + _noun)
    if _noun.startswith("ال"):
        for _period_word_prefix in ("", "و", "ف"):
            _NOUN_FORMS.add(_period_word_prefix + "ل" + _noun[1:])
_CENTURY_RE = re.compile(
    r"(?<!\w)(?P<noun>" + _alternation(_NOUN_FORMS) + r")\s+"
    r"(?P<ordinal>" + _ORDINAL_PATTERN + r")"
    r"(?P<after_ten>\s+" + re.escape(_normalise("بعد العشرة")) + r")?"
)
_CENTURY_CUE_RE = re.compile(r"(?<!\w)(?:و|ف|ب)?" +
                             re.escape(_normalise("القرن")) + r"(?!\w)")

_START_WORDS = tuple(map(_normalise, ("أول", "أوائل", "بداية", "بدايات", "مطلع")))
_END_WORDS = tuple(map(_normalise, ("آخر", "أواخر", "نهاية", "ختام", "منتهى")))
_MIDDLE_WORDS = tuple(map(_normalise, ("منتصف", "وسط", "أوسط", "أواسط")))
_HEAD_WORDS = tuple(map(_normalise, ("رأس", "راس")))
_MODIFIER_RE = re.compile(
    r"(?<!\w)(?P<modifier>" + _alternation(
        _START_WORDS + _END_WORDS + _MIDDLE_WORDS + _HEAD_WORDS
    ) + r")(?:\s+من)?\s*$"
)
_ELLIPTICAL_RE = re.compile(
    r"^\s*[,،؛]?\s*(?:ثم\s+|و\s*|او\s+|الي\s+)"
    r"(?:" + _alternation(_START_WORDS + _END_WORDS + _MIDDLE_WORDS) + r"\s+)?"
    r"(?P<ordinal>" + _ORDINAL_PATTERN + r")"
)


def _prefix_pattern(words) -> re.Pattern:
    return re.compile(
        r"(?<!\w)(?:" + _alternation(map(_normalise, words)) + r")\s+"
        r"(?P<ordinal>" + _ORDINAL_PATTERN + r")\s+(?:من|في)\s*$"
    )


_YEAR_WITHIN_RE = _prefix_pattern(("السنة", "سنة", "العام", "عام"))
_SUBPERIODS = (
    ("twenty_year_block", 20, 5, _prefix_pattern(("العشرون", "العشرين"))),
    ("decade", 10, 10, _prefix_pattern(("العشر", "العشرة"))),
    ("half", 50, 2, _prefix_pattern(("النصف", "نصف"))),
    ("quarter", 25, 4, _prefix_pattern(("الربع", "ربع"))),
)
_FASL_RE = _prefix_pattern(("الفصل", "فصل"))
_UNSUPPORTED_SUBPERIOD_RE = re.compile(
    r"(?<!\w)(?:" + _alternation(map(_normalise, (
        "الثلث", "الثلثان", "الفصل", "النصف", "الربع", "العشر", "العشرون", "العشرين"
    ))) + r")\b[^،؛.]{0,60}\s+(?:من|في)\s*$"
)

_CE_RE = re.compile(
    r"(?<!\w)(?:" + _alternation(map(_normalise, (
        "للميلاد", "ميلادي", "ميلادية", "الميلادي", "الميلادية",
        "للمسيح", "المسيحي", "المسيحية", "الغريغوري", "اليولياني",
        "ميلاديا", "الميلاد", "قبل الميلاد", "بعد الميلاد", "مسيحي", "مسيحية",
        "القبطي", "القبطية", "قبطي", "للقبط", "للروم", "رومي",
        "للإسكندر", "لغلبة الإسكندر", "م", "CE", "AD", "BCE", "BC",
    ))) + r")(?!\w)", re.IGNORECASE
)
_BH_RE = re.compile(
    r"(?<!\w)(?:" + re.escape(_normalise("قبل الهجرة")) + r"|ق\s*\.?\s*ه)(?!\w)"
)
_AH_RE = re.compile(
    r"(?<!\w)(?:" + _alternation(map(_normalise, (
        "للهجرة", "هجرية", "هجري", "الهجري", "الهجرية", "الهجرة", "هـ", "ه"
    ))) + r")(?!\w)"
)
_YEAR_NUMBER_WORDS = {**ONES_NOR, **TEN_NOR, **HUNDRED_NOR, **THOUSAND_NOR}
_EXPLICIT_YEAR_RE = re.compile(
    r"(?<!\w)(?:و|ف|ل|ب)?(?:" + _alternation(map(_normalise, (
        "سنة", "السنة", "عام", "العام"
    ))) + r")\s+(?:\d+|" + _alternation(_YEAR_NUMBER_WORDS) + r")(?!\w)"
)
_DIGIT_RANGE_RE = re.compile(r"(?<!\w)\d+\s*(?:[-–—]|الي|الى)\s*\d+(?!\w)")
_DIGIT_AH_RE = re.compile(r"(?<!\w)\d+\s*(?:ه|هجري|هجريه)(?!\w)")
_DECADE_BASES = {_normalise(word): value for word, value in (
    ("العشرينات", 20), ("العشرينيات", 20), ("الثلاثينات", 30), ("الثلاثينيات", 30),
    ("الأربعينات", 40), ("الأربعينيات", 40), ("الخمسينات", 50), ("الخمسينيات", 50),
    ("الستينات", 60), ("الستينيات", 60), ("السبعينات", 70), ("السبعينيات", 70),
    ("الثمانينات", 80), ("الثمانينيات", 80), ("التسعينات", 90), ("التسعينيات", 90),
)}
_VAGUE_DECADE_RE = re.compile(r"(?<!\w)" + _alternation(_DECADE_BASES) + r"(?!\w)")


def _era_after(text: str, start: int, end: int) -> Optional[str]:
    """Read an era attached to this expression, before the next period."""
    tail = text[start:min(end, start + 110)]
    # A new sentence or semicolon does not attach its era to an earlier date.
    tail = re.split(r"[؛;\n]", tail, maxsplit=1)[0]
    ce, ah, bh = _CE_RE.search(tail), _AH_RE.search(tail), _BH_RE.search(tail)
    if bh and (not ce or bh.start() < ce.start()):
        return "BH"
    if ce and (not ah or ce.start() < ah.start()):
        return "CE"
    if ah:
        return "AH"
    return None


def _modifier(prefix: str) -> str:
    match = _MODIFIER_RE.search(prefix)
    if not match:
        return "end"
    word = match.group("modifier")
    if word in _START_WORDS:
        return "start"
    if word in _MIDDLE_WORDS:
        return "middle"
    if word in _HEAD_WORDS:
        return "head"
    return "end"


def _represent(base: int, width: int, modifier: str) -> int:
    if modifier == "start":
        return base + 1
    if modifier == "middle":
        return base + width // 2
    if modifier == "head":
        return base
    return base + width


def _period_value(text: str, start: int, century: int) -> Tuple[Optional[int], str, int]:
    """Return representative, explanation, and the expression's start offset."""
    prefix_start = max(0, start - 160)
    prefix = text[prefix_start:start]
    base = (century - 1) * 100
    within = _YEAR_WITHIN_RE.search(prefix)
    if within:
        year = _ordinal(within.group("ordinal"))
        expression_start = prefix_start + within.start()
        if year is None or not 1 <= year <= 100:
            return None, "Unsupported year within a century.", expression_start
        return base + year, "Ordinal year within its written century.", expression_start
    fasl = _FASL_RE.search(prefix)
    if fasl:
        expression_start = prefix_start + fasl.start()
        if century == 6 and _ordinal(fasl.group("ordinal")) == 2:
            return 600, "Second fasl of the sixth century represented by year 600.", expression_start
        return None, "No supported representative for this fasl expression.", expression_start
    for name, width, maximum, pattern in _SUBPERIODS:
        match = pattern.search(prefix)
        if not match:
            continue
        number = _ordinal(match.group("ordinal"))
        expression_start = prefix_start + match.start()
        if number is None or not 1 <= number <= maximum:
            return None, "Invalid or unsupported " + name + " number.", expression_start
        lead = prefix[:match.start()]
        if _UNSUPPORTED_SUBPERIOD_RE.search(lead):
            return None, "Nested period subdivisions require review.", expression_start
        mod = _modifier(lead)
        value = _represent(base + (number - 1) * width, width, mod)
        return value, name.capitalize() + " representative (" + mod + ").", expression_start
    if _UNSUPPORTED_SUBPERIOD_RE.search(prefix):
        return None, "Unsupported subdivision of a century.", prefix_start
    mod = _modifier(prefix)
    return _represent(base, 100, mod), "Century representative (" + mod + ").", start


def _ordinary_year_present(text: str, protected: List[Tuple[int, int]]) -> bool:
    for match in _EXPLICIT_YEAR_RE.finditer(text):
        if any(start <= match.start() < end for start, end in protected):
            continue
        # A year given only in another calendar must not suppress an AH period.
        if _era_after(text, match.end(), len(text)) != "CE":
            return True
    for match in _DIGIT_RANGE_RE.finditer(text):
        if _era_after(text, match.end(), len(text)) != "CE":
            return True
    return bool(_DIGIT_AH_RE.search(text))


def extract_period_years(rawtext: str) -> Optional[Dict[str, object]]:
    """Extract supported Hijri representatives of centuries and their parts.

    This function never reads an existing digit value.  Explicit ordinary
    calendar years are delegated to the ordinary parser, including dates that
    explain the beginning of a century.  Unsupported or explicitly non-Hijri
    period expressions return an empty tuple to prevent an ordinal (e.g. 6 in
    ``القرن السادس``) from being mistaken for year 6.
    """
    if not isinstance(rawtext, str) or not rawtext.strip():
        return None
    text = _normalise(rawtext)
    matches = list(_CENTURY_RE.finditer(text))
    vague = list(_VAGUE_DECADE_RE.finditer(text))
    if not matches and not vague:
        if not _CENTURY_CUE_RE.search(text):
            return None
        if _ordinary_year_present(text, []):
            return None
        return {"years": (), "reason": "Century mentioned without a supported ordinal or structure."}

    records = []
    for index, match in enumerate(matches):
        century = _ordinal(match.group("ordinal"))
        if match.group("after_ten"):
            century = century + 10 if century is not None and century < 10 else None
        records.append({"start": match.start(), "end": match.end(), "century": century,
                        "elided": False})
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        cursor = match.end()
        while cursor < next_start:
            ellipsis = _ELLIPTICAL_RE.match(text[cursor:next_start])
            if not ellipsis:
                break
            records.append({"start": cursor + ellipsis.start("ordinal"),
                            "end": cursor + ellipsis.end("ordinal"),
                            "century": _ordinal(ellipsis.group("ordinal")), "elided": True})
            cursor += ellipsis.end()
    records.sort(key=lambda record: record["start"])
    protected = []
    for record in records:
        century = record["century"]
        if century is None:
            record["value"], record["reason"] = None, "Unsupported century ordinal."
            continue
        value, reason, expression_start = _period_value(text, record["start"], century)
        record["value"], record["reason"] = value, reason
        # Protect ordinal years such as السنة العشرون من المائة الثانية from
        # being delegated as an ordinary standalone year 20.
        if expression_start < record["start"]:
            protected.append((expression_start, record["end"]))
    if _ordinary_year_present(text, protected):
        return None

    years, reasons = [], []
    previous_era = "AH"
    for index, record in enumerate(records):
        next_start = records[index + 1]["start"] if index + 1 < len(records) else len(text)
        explicit_era = _era_after(text, record["end"], next_start)
        era = explicit_era or (previous_era if record["elided"] else "AH")
        previous_era = era
        if era == "CE":
            reasons.append("Explicit non-Hijri century excluded; no calendar conversion performed.")
            continue
        if record["value"] is not None:
            years.append(-record["value"] if era == "BH" else record["value"])
            if era == "BH":
                reasons.append("Explicit before-Hijra period represented with a negative number.")
        reasons.append(record["reason"])
    for match in vague:
        era = _era_after(text, match.end(), len(text))
        if era == "CE":
            reasons.append("Explicit non-Hijri decade excluded.")
        else:
            value = _DECADE_BASES[match.group(0)]
            years.append(-value if era == "BH" else value)
            reasons.append("Vague-decade base; no unwritten century added.")
    return {"years": tuple(sorted(set(years))), "reason": " ".join(dict.fromkeys(reasons))}



# ==========================================================================
# YEAR COMPARISON
# ==========================================================================

# Compare one year field with supported Hijri years; never alter date values.

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any



ID_FIELD = "monetary_item_id"
ARABIC_FIELD = "year_of_transaction_final_Arabic"
DIGITS_FIELD = "year_of_transaction_final_in_digits"
STATUS_FIELD = "year_of_transaction_final_Arabic_conversion_status"


@dataclass(frozen=True)
class ValidationResult:
    status: str
    accepted_years: tuple[int, ...]
    reason: str
    details: str


def _match_text(text: str) -> str:
    return " ".join(normalize_ara_heavy(normalize_input(text)).split())


def _single_integer(value: Any) -> tuple[int | None, str]:
    """Accept a JSON integer or an ASCII integer string, never booleans/floats."""
    if type(value) is int:
        return (value, "") if value != 0 else (None, "year_zero_is_not_allowed")
    if not isinstance(value, str):
        return None, "digit_field_is_not_one_integer"
    stripped = value.strip()
    if not re.fullmatch(r"-?[0-9]+", stripped):
        return None, "digit_field_is_not_one_ASCII_integer"
    try:
        parsed = int(stripped)
    except ValueError:
        return None, "digit_field_is_not_one_integer"
    return (parsed, "") if parsed != 0 else (None, "year_zero_is_not_allowed")


@lru_cache(maxsize=20000)
def _ordinary_candidates(text: str) -> tuple[tuple[int, ...], str]:
    period = extract_period_years(text)
    result = period if period is not None else extract_numeric_years(text)
    years = tuple(sorted({int(value) for value in result.get("years", ()) if int(value) != 0}))
    return years, str(result.get("reason", "numeric_year" if years else "no_identifiable_hijri_year"))


def _relaxed_match(value: int, years: tuple[int, ...]) -> tuple[str, str] | None:
    """Return an acceptance reason/details, or None; require valid years first.

    The general tolerance uses the actual signed integers. Suffix restoration
    concerns positive Hijri years.
    A short candidate (1..99) may match the last-two-digit tolerance. If that
    does not match, a singleton one-digit candidate has an additional rule:
    it must match the final digit of a three- or four-digit stored year exactly.
    """
    nearest = min(years, key=lambda year: (abs(value - year), year))
    difference = abs(value - nearest)
    if difference < YEAR_DIFFERENCE_LIMIT:
        return (
            "accepted_within_year_tolerance",
            f"Stored year {value} differs from candidate {nearest} by {difference}, "
            f"which is less than {YEAR_DIFFERENCE_LIMIT}. The stored year is retained.",
        )

    # Compare short candidates with the stored year's final two digits.
    # For example, 756 and candidate 50 have a suffix difference of six.
    short_candidates = tuple(year for year in years if 1 <= year <= 99)
    if value >= 100 and short_candidates:
        suffix = value % 100
        nearest = min(short_candidates, key=lambda year: (abs(suffix - year), year))
        difference = abs(suffix - nearest)
        if difference < YEAR_DIFFERENCE_LIMIT:
            return (
                "accepted_omitted_century",
                f"The final two digits of stored year {value} are {suffix:02d}; "
                f"their difference from short candidate {nearest} is {difference}, "
                f"less than {YEAR_DIFFERENCE_LIMIT}. The stored year is retained "
                "under the omitted-century comparison rule.",
            )

    if (100 <= value <= 9999 and len(years) == 1 and
            1 <= years[0] <= 9 and value % 10 == years[0]):
        return (
            "accepted_omitted_century_and_decade",
            f"The only candidate is {years[0]}, matching the final digit of the "
            f"three- or four-digit stored year {value}. The stored year is retained "
            "under the omitted-century-and-decade comparison rule.",
        )
    return None


class YearValidator:
    """Apply phrase-guarded approved exceptions, then independent year parsing."""

    def __init__(self, exceptions_path: Path | None = None):
        self.references = {}
        self.non_year_markers = {}
        if exceptions_path is None:
            return
        with Path(exceptions_path).open(encoding="utf-8-sig") as handle:
            data = json.load(handle, object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
        if not isinstance(data, dict):
            raise ValueError("The approved-reference file must be a JSON object.")
        self.references = data.get("item_references", {})
        self.non_year_markers = data.get("confirmed_non_year_markers", {})
        for table_name, table in (("item_references", self.references),
                                  ("confirmed_non_year_markers", self.non_year_markers)):
            if not isinstance(table, dict):
                raise ValueError(table_name + " must be an object keyed by monetary_item_id.")
            for item_id, entry in table.items():
                if not isinstance(item_id, str) or not item_id:
                    raise ValueError("Approved-reference IDs must be nonempty strings.")
                if not isinstance(entry, dict) or not isinstance(
                    entry.get("match_year_of_transaction_final_Arabic"), str
                ) or not entry["match_year_of_transaction_final_Arabic"].strip():
                    raise ValueError("Invalid Arabic phrase guard for " + item_id)
                for field_name in ("rule", "reason"):
                    if field_name in entry and not isinstance(entry[field_name], str):
                        raise ValueError(field_name + " must be a string for " + item_id)
                if table_name == "item_references":
                    values = entry.get("accepted_hijri_years")
                    if not isinstance(values, list) or not values:
                        raise ValueError("An approved year reference needs at least one candidate: " + item_id)
                    if any(_single_integer(value)[0] is None for value in values):
                        raise ValueError("Invalid approved Hijri candidate for " + item_id)
        if set(self.references).intersection(self.non_year_markers):
            raise ValueError("An ID cannot be both an approved year reference and a non-year marker.")

    @staticmethod
    def _matches(entry: Any, text: str) -> bool:
        return isinstance(entry, dict) and isinstance(entry.get("match_year_of_transaction_final_Arabic"), str) and (
            _match_text(entry["match_year_of_transaction_final_Arabic"]) == _match_text(text)
        )

    def check(self, item: dict) -> ValidationResult:
        if ARABIC_FIELD not in item:
            return ValidationResult("no_year", (), "missing_arabic_field", "The Arabic-year field is absent.")
        arabic = item[ARABIC_FIELD]
        if arabic is None or (isinstance(arabic, str) and arabic.strip().casefold() == "null"):
            return ValidationResult("null", (), "null_arabic_field", "The Arabic-year field is JSON null or the literal null string.")
        if type(arabic) is int:
            text = str(arabic)
        elif isinstance(arabic, str):
            text = arabic
        else:
            return ValidationResult("no_year", (), "invalid_arabic_field_type", "The Arabic-year field is neither text nor an integer.")
        if not text.strip():
            return ValidationResult("no_year", (), "empty_arabic_field", "The Arabic-year field is empty.")

        item_id = item.get(ID_FIELD)
        reference = self.references.get(item_id) if isinstance(item_id, str) else None
        marker = self.non_year_markers.get(item_id) if isinstance(item_id, str) else None
        if self._matches(reference, text):
            years = tuple(sorted({_single_integer(value)[0] for value in reference["accepted_hijri_years"]}))
            reason = reference.get("rule", "approved_exception")
            details = reference.get("reason", "An approved item-specific reference supplies the Hijri year.")
        elif self._matches(marker, text):
            return ValidationResult("no_year", (), "confirmed_editorial_marker", marker.get("reason", "This number is an editorial reference, not a year."))
        else:
            years, reason = _ordinary_candidates(text)
            details = "Candidate Hijri years were derived from the Arabic field without consulting the stored digit value."
        if not years:
            return ValidationResult(
                "no_year", (), reason,
                "No supported absolute Hijri year could be extracted. Check the reason and source wording; the stored digit value has not been changed.",
            )

        if DIGITS_FIELD not in item:
            return ValidationResult("False", years, "missing_digit_field", "A Hijri year was found, but the digit field is absent.")
        value, problem = _single_integer(item[DIGITS_FIELD])
        if problem:
            return ValidationResult("False", years, problem, "The digit field must contain one nonzero ASCII integer string or JSON integer; dates before the Hijra use a minus sign.")
        if value in years:
            return ValidationResult("True", years, reason, details)
        relaxed = _relaxed_match(value, years)
        if relaxed is not None:
            acceptance_reason, acceptance_details = relaxed
            return ValidationResult(
                "True", years, acceptance_reason,
                acceptance_details + " Candidate extraction/reference reason: " + reason + ". " + details,
            )
        return ValidationResult("False", years, "year_mismatch: " + reason, details)



# ==========================================================================
# STREAMING CORPUS INPUT AND OUTPUT
# ==========================================================================

# Streaming corpus JSON I/O and safe creation of new output files.
#
# Only one top-level value is decoded at a time. A single unusually large MIU
# still has to fit in memory, but the complete corpus does not. Object insertion
# order and original field values are retained when records are written back.
#
# The input must be a JSON object or array. UTF-8 BOMs are accepted. Duplicate
# object keys, non-standard NaN/Infinity constants, trailing commas, and trailing
# data are rejected instead of silently discarded. Fully consume the iterator
# to validate the complete input.


import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, TextIO, Tuple, Union


PathLike = Union[str, os.PathLike]
DEFAULT_CHUNK_SIZE = 1024 * 1024
ARABIC_FIELD = "year_of_transaction_final_Arabic"
DIGITS_FIELD = "year_of_transaction_final_in_digits"
ITEM_ID_FIELD = "monetary_item_id"
_JSON_WHITESPACE = " \t\r\n"


class JSONStreamError(ValueError):
    """The input is not a complete, unambiguous JSON object or array."""


class CorpusStructureError(ValueError):
    """An explicitly present monetary_info container has an invalid shape."""


def json_pointer_token(value: Any) -> str:
    """Escape one RFC 6901 JSON Pointer component."""
    return str(value).replace("~", "~0").replace("/", "~1")


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JSONStreamError("Duplicate JSON object key: {!r}".format(key[:160]))
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise JSONStreamError("Non-standard JSON numeric constant: " + value)


class _TopLevelJSONReader:
    def __init__(self, path: PathLike, chunk_size: int) -> None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.path = Path(path)
        self.chunk_size = chunk_size
        self.is_object = False
        self._stream: Optional[TextIO] = None
        self._buffer = ""
        self._position = 0
        self._base_offset = 0
        self._eof = False
        self._iteration_started = False
        self._decoder = json.JSONDecoder(
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )

    def __enter__(self) -> "_TopLevelJSONReader":
        if self._stream is not None:
            raise RuntimeError("This JSON reader is already open")
        self._stream = self.path.open("r", encoding="utf-8-sig", newline="")
        try:
            self._skip_whitespace()
            opening = self._peek()
            if opening not in ("{", "["):
                self._error("Expected a top-level JSON object or array")
            self.is_object = opening == "{"
            self._position += 1
            return self
        except BaseException:
            self._stream.close()
            self._stream = None
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        return False

    def _error(self, message: str, position: Optional[int] = None) -> None:
        offset = self._base_offset + (self._position if position is None else position)
        raise JSONStreamError("{}: {} (character {})".format(self.path, message, offset))

    def _read_more(self) -> bool:
        if self._eof:
            return False
        if self._stream is None:
            raise RuntimeError("Use open_top_level_json() inside a with statement")
        # Compact only when another chunk is needed, not after every record.
        # The undecoded current value remains in the buffer across chunk reads.
        if self._position:
            self._base_offset += self._position
            self._buffer = self._buffer[self._position:]
            self._position = 0
        chunk = self._stream.read(self.chunk_size)
        if not chunk:
            self._eof = True
            return False
        self._buffer += chunk
        return True

    def _peek(self) -> Optional[str]:
        while self._position >= len(self._buffer):
            if not self._read_more():
                return None
        return self._buffer[self._position]

    def _skip_whitespace(self) -> None:
        while True:
            char = self._peek()
            if char is None or char not in _JSON_WHITESPACE:
                return
            self._position += 1

    def _expect(self, expected: str) -> None:
        self._skip_whitespace()
        if self._peek() != expected:
            self._error("Expected {!r}".format(expected))
        self._position += 1

    def _read_value(self) -> Any:
        self._skip_whitespace()
        if self._peek() is None:
            self._error("Unexpected end of input while reading a value")
        while True:
            try:
                value, end = self._decoder.raw_decode(self._buffer, self._position)
            except json.JSONDecodeError as error:
                if self._eof:
                    self._error(error.msg, error.pos)
                self._read_more()
                continue
            except JSONStreamError as error:
                self._error(str(error))

            # A number/string/literal ending precisely at a chunk boundary may
            # continue in the next chunk. Obtain a delimiter before accepting it.
            if end == len(self._buffer) and not self._eof:
                self._read_more()
                continue

            # raw_decode('1e') returns 1, although the final token may be 1e3.
            # Do not turn a split exponent or fractional part into two values.
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and end < len(self._buffer)
                and self._buffer[end] in ".eE"
                and not self._eof
            ):
                self._read_more()
                continue
            self._position = end
            return value

    def _finish(self) -> None:
        self._skip_whitespace()
        if self._peek() is not None:
            self._error("Unexpected data after the top-level JSON value")

    def __iter__(self) -> Iterator[Tuple[Union[str, int], Any]]:
        if self._stream is None:
            raise RuntimeError("Use open_top_level_json() inside a with statement")
        if self._iteration_started:
            raise RuntimeError("The JSON stream can only be iterated once")
        self._iteration_started = True
        closing = "}" if self.is_object else "]"
        self._skip_whitespace()
        if self._peek() == closing:
            self._position += 1
            self._finish()
            return
        seen_keys = set()
        index = 0
        while True:
            if self.is_object:
                self._skip_whitespace()
                if self._peek() != '"':
                    self._error("Expected a quoted object key")
                key = self._read_value()
                if key in seen_keys:
                    self._error("Duplicate top-level JSON object key: {!r}".format(key[:160]))
                seen_keys.add(key)
                self._expect(":")
            else:
                key = index
            value = self._read_value()
            yield key, value
            index += 1
            self._skip_whitespace()
            separator = self._peek()
            if separator == closing:
                self._position += 1
                self._finish()
                return
            if separator != ",":
                self._error("Expected ',' or {!r} after an entry".format(closing))
            self._position += 1
            self._skip_whitespace()
            if self._peek() == closing:
                self._error("Trailing commas are not valid JSON")
            if self._peek() is None:
                self._error("Unexpected end of input after a comma")


def open_top_level_json(
    path: PathLike, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> _TopLevelJSONReader:
    """Return a context manager exposing ``is_object`` and ``(key, value)`` rows.

    For arrays the key is the zero-based integer index. The context closes the
    input on normal completion and on errors. Exhaust the iterator to check
    closing delimiters and trailing data.
    """
    return _TopLevelJSONReader(path, chunk_size)


def walk_monetary_items(record: Any) -> Iterator[Tuple[Dict[str, Any], str]]:
    """Yield ``(item_dict, relative_json_pointer)`` from one top-level entry.

    Full MIUs use ``/ann/monetary_info/<index>``. Flat extracted rows use ``""``
    and are recognized by both year fields, or by an ID plus either year field.
    Items inside an actual monetary_info list are yielded even when both year
    fields are absent. Missing/non-monetary records are retained by the caller
    but yield no items. Explicitly malformed monetary containers raise an error.
    """
    if not isinstance(record, dict):
        return
    ann = record.get("ann")
    if ann is not None and not isinstance(ann, dict):
        raise CorpusStructureError("/ann must be an object or null")
    if isinstance(ann, dict) and "monetary_info" in ann:
        items = ann["monetary_info"]
        if not isinstance(items, list):
            raise CorpusStructureError("/ann/monetary_info must be a JSON array")
        for index, item in enumerate(items):
            pointer = "/ann/monetary_info/{}".format(index)
            if not isinstance(item, dict):
                raise CorpusStructureError(pointer + " must be a JSON object")
            yield item, pointer
        return
    has_arabic = ARABIC_FIELD in record
    has_digits = DIGITS_FIELD in record
    if (has_arabic and has_digits) or (ITEM_ID_FIELD in record and (has_arabic or has_digits)):
        yield record, ""


def _publish_new_file(temporary: Path, destination: Path) -> None:
    """Publish a finished file without replacing an existing destination."""
    try:
        os.link(str(temporary), str(destination))
        return
    except FileExistsError:
        raise FileExistsError("Output already exists; choose a new path: " + str(destination))
    except OSError as error:
        unsupported = {
            errno.EPERM, errno.EACCES, errno.EXDEV, errno.ENOSYS,
            getattr(errno, "ENOTSUP", errno.EPERM),
            getattr(errno, "EOPNOTSUPP", errno.EPERM),
        }
        if error.errno not in unsupported:
            raise
    # Some network/FAT filesystems do not support hard links. Exclusive create
    # retains the no-overwrite guarantee there; remove our partial file if the
    # copy fails. The normal hard-link path publishes the complete file at once.
    descriptor = os.open(str(destination), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    created_stat = os.fstat(descriptor)
    try:
        with os.fdopen(descriptor, "wb") as output, temporary.open("rb") as source:
            shutil.copyfileobj(source, output, length=DEFAULT_CHUNK_SIZE)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        try:
            current = destination.stat()
            if (current.st_dev, current.st_ino) == (created_stat.st_dev, created_stat.st_ino):
                destination.unlink()
        except FileNotFoundError:
            pass
        raise


class AtomicTextWriter:
    """Write a new text file, publishing it only after successful completion.

    Existing files (including dangling symlinks) are never overwritten. Errors
    remove the sibling temporary file. The returned handle works with csv.writer
    and json.dump. A filesystem without hard-link support uses an exclusive-create
    copy fallback, which also cannot overwrite an existing destination.
    """
    def __init__(self, path: PathLike, encoding: str = "utf-8", newline: str = "") -> None:
        self.path = Path(path)
        self.encoding = encoding
        self.newline = newline
        self._stream: Optional[TextIO] = None
        self._temporary: Optional[Path] = None

    def __enter__(self) -> TextIO:
        if self._stream is not None or self._temporary is not None:
            raise RuntimeError("This output writer is already open")
        if os.path.lexists(str(self.path)):
            raise FileExistsError("Output already exists; choose a new path: " + str(self.path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding=self.encoding, newline=self.newline,
            prefix="." + self.path.name + ".", suffix=".tmp",
            dir=str(self.path.parent), delete=False,
        )
        self._stream = handle
        self._temporary = Path(handle.name)
        return handle

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        try:
            if self._stream is not None:
                if exc_type is None:
                    self._stream.flush()
                    os.fsync(self._stream.fileno())
                self._stream.close()
            if exc_type is None and self._temporary is not None:
                _publish_new_file(self._temporary, self.path)
        finally:
            if self._stream is not None and not self._stream.closed:
                self._stream.close()
            self._stream = None
            if self._temporary is not None:
                try:
                    self._temporary.unlink()
                except FileNotFoundError:
                    pass
                self._temporary = None
        return False


class AtomicJSONWriter:
    """Incrementally write a new JSON object or array using AtomicTextWriter."""
    def __init__(
        self, path: PathLike, is_object: bool, indent: Optional[int] = 2
    ) -> None:
        if indent is not None and (not isinstance(indent, int) or indent < 0):
            raise ValueError("indent must be None or a non-negative integer")
        self.path = Path(path)
        self.is_object = bool(is_object)
        self.indent = indent
        self._writer = AtomicTextWriter(self.path)
        self._stream: Optional[TextIO] = None
        self._count = 0
        self._keys = set()
        self._encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=indent)

    def __enter__(self) -> "AtomicJSONWriter":
        self._stream = self._writer.__enter__()
        try:
            self._stream.write("{" if self.is_object else "[")
        except BaseException:
            self._writer.__exit__(*sys.exc_info())
            self._stream = None
            raise
        return self

    def write_entry(self, key_or_index: Union[str, int], value: Any) -> None:
        if self._stream is None:
            raise RuntimeError("Use AtomicJSONWriter inside a with statement")
        if self.is_object:
            if not isinstance(key_or_index, str):
                raise TypeError("A JSON object entry requires a string key")
            if key_or_index in self._keys:
                raise ValueError("Duplicate output object key: {!r}".format(key_or_index))
            self._keys.add(key_or_index)
        elif not isinstance(key_or_index, int) or isinstance(key_or_index, bool) or key_or_index != self._count:
            raise ValueError("JSON array entries must use consecutive zero-based indices")
        prefix = " " * (self.indent if self.indent is not None else 0)
        self._stream.write((",\n" if self._count else "\n") + prefix)
        if self.is_object:
            self._stream.write(json.dumps(key_or_index, ensure_ascii=False) + ": ")
        for fragment in self._encoder.iterencode(value):
            self._stream.write(fragment.replace("\n", "\n" + prefix) if self.indent is not None else fragment)
        self._count += 1

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if exc_type is not None:
            self._stream = None
            return self._writer.__exit__(exc_type, exc, traceback)
        try:
            if self._stream is not None:
                self._stream.write(("\n" if self._count else "") + ("}" if self.is_object else "]") + "\n")
        except BaseException:
            self._stream = None
            self._writer.__exit__(*sys.exc_info())
            raise
        self._stream = None
        return self._writer.__exit__(None, None, None)



# ==========================================================================
# EXACT NUMERIC I/O: preserve unrelated decimal/exponent tokens
# ==========================================================================

# SPDX-License-Identifier: MIT
# Number-preserving wrappers for the corpus streaming JSON implementation.
#
# The ordinary JSON decoder converts fractional/exponent tokens to binary floats.
# These wrappers retain each such token verbatim while leaving integer parsing
# exact. This preserves long decimals, exponent spelling, negative zero, and
# numbers outside binary-float range in unrelated corpus fields.
#
# Use RawFloat only as an I/O representation; its approximate float value must not
# be used to infer or compare monetary years. The year-field type check should
# continue to accept only strings and true integers.


import json
import math
import re
from typing import Any, Iterator, Optional, Set



_JSON_FLOAT_LEXEME = re.compile(
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z"
)


def _valid_float_lexeme(text: Any) -> bool:
    return (
        isinstance(text, str)
        and bool(_JSON_FLOAT_LEXEME.fullmatch(text))
        and any(character in text for character in ".eE")
    )


class RawFloat(float):
    """A float-shaped decoder token carrying the original JSON number text.

    Subclassing float preserves the existing reader's split-exponent detection.
    The float payload can be rounded or infinite; the writer always emits the
    validated original token, never that payload.
    """

    def __new__(cls, raw_json: str) -> "RawFloat":
        if not _valid_float_lexeme(raw_json):
            raise ValueError("Not a valid fractional/exponent JSON number: {!r}".format(raw_json))
        value = float.__new__(cls, raw_json)
        value.raw_json = raw_json
        return value


def open_exact_top_level_json(path: PathLike, chunk_size: int = DEFAULT_CHUNK_SIZE):
    """Return the same streaming-reader API with exact float-token retention.

    Duplicate-key and non-standard-constant rejection use the original reader's
    decoder callbacks. Its root shape, iterator, offsets, and buffer behavior are
    otherwise unchanged.
    """
    source = open_top_level_json(path, chunk_size=chunk_size)
    original_decoder = source._decoder
    source._decoder = json.JSONDecoder(
        object_pairs_hook=original_decoder.object_pairs_hook,
        parse_constant=original_decoder.parse_constant,
        parse_int=original_decoder.parse_int,
        parse_float=RawFloat,
        strict=original_decoder.strict,
    )
    return source


def _iterencode_exact(
    value: Any, level: int, indent: Optional[int], active_containers: Set[int]
) -> Iterator[str]:
    """Encode JSON recursively, without relying on private json internals."""
    if value is None:
        yield "null"
        return
    if value is True:
        yield "true"
        return
    if value is False:
        yield "false"
        return
    if isinstance(value, RawFloat):
        # Recheck the exposed attribute so even an accidentally modified wrapper
        # cannot inject extra JSON syntax into the output.
        if not _valid_float_lexeme(value.raw_json):
            raise ValueError("RawFloat contains an invalid JSON number token")
        yield value.raw_json
        return
    if isinstance(value, int):
        yield str(value)
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite ordinary floats are not valid JSON")
        yield json.dumps(value, allow_nan=False)
        return
    if isinstance(value, str):
        yield json.dumps(value, ensure_ascii=False)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise TypeError("Value is not JSON-serializable: " + type(value).__name__)

    identity = id(value)
    if identity in active_containers:
        raise ValueError("Circular reference in JSON output")
    active_containers.add(identity)
    try:
        if isinstance(value, dict):
            if not value:
                yield "{}"
                return
            yield "{"
            first = True
            for key, member in value.items():
                if not isinstance(key, str):
                    raise TypeError("JSON object keys must be strings")
                if not first:
                    yield ","
                if indent is not None:
                    yield "\n" + " " * (indent * (level + 1))
                yield json.dumps(key, ensure_ascii=False)
                yield ": "
                yield from _iterencode_exact(member, level + 1, indent, active_containers)
                first = False
            if indent is not None:
                yield "\n" + " " * (indent * level)
            yield "}"
        else:
            if not value:
                yield "[]"
                return
            yield "["
            for index, member in enumerate(value):
                if index:
                    yield ","
                if indent is not None:
                    yield "\n" + " " * (indent * (level + 1))
                yield from _iterencode_exact(member, level + 1, indent, active_containers)
            if indent is not None:
                yield "\n" + " " * (indent * level)
            yield "]"
    finally:
        active_containers.remove(identity)


class _ExactValueEncoder:
    def __init__(self, indent: Optional[int]) -> None:
        self.indent = indent

    def iterencode(self, value: Any) -> Iterator[str]:
        return _iterencode_exact(value, 0, self.indent, set())


class ExactJSONWriter(AtomicJSONWriter):
    """The existing safe incremental writer, with an exact value encoder.

    Example:
        with open_exact_top_level_json(input_path) as source:
            with ExactJSONWriter(output_path, source.is_object) as writer:
                for key, record in source:
                    # Apply only the explicitly authorized field assignment.
                    writer.write_entry(key, record)
    """

    def __init__(self, path: PathLike, is_object: bool, indent: Optional[int] = 2) -> None:
        super().__init__(path, is_object=is_object, indent=indent)
        self._encoder = _ExactValueEncoder(indent)


def exact_json_text(value: Any, indent: Optional[int] = None) -> str:
    """Encode a small value exactly; do not use this on the entire corpus."""
    return "".join(_iterencode_exact(value, 0, indent, set()))

# END_RECOGNITION_AND_IO_CODE


# ==========================================================================
# CORPUS VALIDATION AND REPRODUCIBILITY REPORTS
# ==========================================================================

# Stream corpus records, assign statuses, and record reproducibility metadata.

import csv
import hashlib
import platform
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache


REPORT_FIELDS = (
    ID_FIELD, "top_level_record_key", "json_pointer", ARABIC_FIELD,
    DIGITS_FIELD, STATUS_FIELD, "accepted_hijri_years", "reason", "details",
    "reason_code", "validation_basis", "comparison_basis",
)
_BASIS_NAMES = (
    "numeric_rule", "period_convention", "approved_reference",
    "approved_non_year_marker", "not_assessed",
)
_COMPARISON_NAMES = (
    "exact_match", "within_year_tolerance", "omitted_century",
    "omitted_century_and_decade", "not_accepted",
)
_RELAXED_COMPARISON_NAMES = {
    "accepted_within_year_tolerance": "within_year_tolerance",
    "accepted_omitted_century": "omitted_century",
    "accepted_omitted_century_and_decade": "omitted_century_and_decade",
}
_REFERENCE_USAGE_NAMES = (
    "matched_year_references", "matched_non_year_markers",
    "year_reference_phrase_mismatches", "non_year_marker_phrase_mismatches",
)


def csv_value(item, field):
    """Preserve text verbatim and serialize other JSON values without rounding."""
    if field not in item:
        return "[field missing]"
    value = item[field]
    return value if isinstance(value, str) else exact_json_text(value)


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_identity(path):
    info = Path(path).stat()
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _file_snapshot(path):
    """Hash exact bytes and reject a file that changes while being hashed."""
    before = _file_identity(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = _file_identity(path)
    if before != after:
        raise RuntimeError("A source file changed while it was being hashed: " + Path(path).name)
    return {"identity": after, "sha256": digest.hexdigest(), "size_bytes": after[2]}


def _require_unchanged(path, original):
    current = _file_snapshot(path)
    if current != original:
        raise RuntimeError("A source file changed during validation: " + Path(path).name)


@lru_cache(maxsize=20000)
def _ordinary_validation_basis(text):
    # The method attempted is recorded even when it finds no supported year.
    return "period_convention" if extract_period_years(text) is not None else "numeric_rule"


def _validation_basis(validator, item, usage):
    """Mirror check()'s precedence without consulting the stored digit value."""
    if ARABIC_FIELD not in item:
        return "not_assessed"
    arabic = item[ARABIC_FIELD]
    if arabic is None or (isinstance(arabic, str) and arabic.strip().casefold() == "null"):
        return "not_assessed"
    if type(arabic) is int:
        text = str(arabic)
    elif isinstance(arabic, str):
        text = arabic
    else:
        return "not_assessed"
    if not text.strip():
        return "not_assessed"
    item_id = item.get(ID_FIELD)
    reference = validator.references.get(item_id) if isinstance(item_id, str) else None
    marker = validator.non_year_markers.get(item_id) if isinstance(item_id, str) else None
    if validator._matches(reference, text):
        usage["matched_year_references"] += 1
        return "approved_reference"
    if reference is not None:
        usage["year_reference_phrase_mismatches"] += 1
    if validator._matches(marker, text):
        usage["matched_non_year_markers"] += 1
        return "approved_non_year_marker"
    if marker is not None:
        usage["non_year_marker_phrase_mismatches"] += 1
    return _ordinary_validation_basis(text)


def _comparison_basis(item, result):
    """Record how a True result passed, separately from candidate provenance.

    Check actual membership before inspecting reasons: a ledger's free-text
    rule name must not make an exact match look like a tolerance decision.
    """
    if result.status != "True":
        return "not_accepted"
    value, problem = _single_integer(item.get(DIGITS_FIELD))
    if not problem and value in result.accepted_years:
        return "exact_match"
    try:
        return _RELAXED_COMPARISON_NAMES[result.reason]
    except KeyError:
        raise RuntimeError("An accepted result has an unrecognized comparison basis.") from None


def _report_row(item, record_key, relative_pointer, result, basis, comparison):
    pointer = "/" + json_pointer_token(record_key) + relative_pointer
    report_key = record_key
    if relative_pointer == "":
        report_key = item.get("top_level_record_key", record_key)
        pointer = item.get("json_pointer", pointer)
    return {
        ID_FIELD: csv_value(item, ID_FIELD),
        "top_level_record_key": report_key,
        "json_pointer": pointer,
        ARABIC_FIELD: csv_value(item, ARABIC_FIELD),
        DIGITS_FIELD: csv_value(item, DIGITS_FIELD),
        STATUS_FIELD: result.status,
        "accepted_hijri_years": json.dumps(list(result.accepted_years)),
        "reason": result.reason,
        "details": result.details,
        "reason_code": result.reason.split(":", 1)[0].strip(),
        "validation_basis": basis,
        "comparison_basis": comparison,
    }


def _publish_outputs(staged, destinations):
    """Publish in order; roll back only still-identical files this run created."""
    published = []
    try:
        for temporary, destination in zip(staged, destinations):
            _publish_new_file(temporary, destination)
            info = destination.lstat()
            published.append((destination, info.st_dev, info.st_ino))
    except BaseException:
        for destination, device, inode in reversed(published):
            try:
                current = destination.lstat()
                if (current.st_dev, current.st_ino) == (device, inode):
                    destination.unlink()
            except FileNotFoundError:
                pass
            except OSError as error:
                print("Could not remove a completed output after failure: {} ({})".format(
                    destination.name, error), file=sys.stderr)
        raise


def validate_corpus(input_path, output_path, incorrect_path, no_year_path,
                    summary_path, exceptions_path=None, progress_every=5000,
                    *, audit_path=None, chunk_size=1048576):
    """Create a checked copy, two issue reports, a full audit, and a manifest.

    Every output is staged before publication. The summary is published last.
    Files that exist, including dangling symlinks, are never replaced. A failed
    publication rolls back this run's completed outputs using inode guards.
    Optional reference entries use the schema demonstrated in the examples.
    Saved metadata contains filenames and hashes, never absolute local paths.
    """
    if not isinstance(progress_every, int) or isinstance(progress_every, bool) or progress_every < 0:
        raise ValueError("progress_every must be a non-negative integer")
    input_path = Path(input_path).expanduser().resolve()
    reference_path = Path(exceptions_path).expanduser().resolve() if exceptions_path is not None else None
    script_path = Path(__file__).resolve()
    if audit_path is None:
        audit_path = Path(output_path).expanduser().parent / (input_path.stem + "_year_validation_audit.csv")
    requested = [Path(value).expanduser() for value in (
        output_path, incorrect_path, no_year_path, audit_path, summary_path,
    )]
    for path in requested:
        if os.path.lexists(str(path)):
            raise FileExistsError("Output already exists; choose a new path: " + str(path))
    outputs = [path.resolve() for path in requested]
    reserved = {input_path, script_path}
    if reference_path is not None:
        reserved.add(reference_path)
    if len(set(outputs)) != len(outputs) or reserved.intersection(outputs):
        raise ValueError("All output paths must be distinct from each other and the source files.")
    if not input_path.is_file():
        raise FileNotFoundError("Set INPUT_JSON to the corpus file: " + str(input_path))
    if reference_path is not None and not reference_path.is_file():
        raise FileNotFoundError("Approved reference file does not exist: " + str(reference_path))
    if reference_path == input_path:
        raise ValueError("The corpus and approved reference ledger must be different files.")
    started = time.monotonic()
    started_utc = _utc_now()
    input_snapshot = _file_snapshot(input_path)
    reference_snapshot = _file_snapshot(reference_path) if reference_path is not None else None
    code_snapshot = _file_snapshot(script_path)
    validator = YearValidator(reference_path)
    counts = Counter({name: 0 for name in ("True", "False", "null", "no_year")})
    reasons, reason_codes = Counter(), Counter()
    basis_counts = Counter({name: 0 for name in _BASIS_NAMES})
    true_basis_counts = Counter({name: 0 for name in _BASIS_NAMES})
    comparison_counts = Counter({name: 0 for name in _COMPARISON_NAMES})
    true_comparison_counts = Counter({name: 0 for name in _COMPARISON_NAMES[:-1]})
    reference_usage = Counter({name: 0 for name in _REFERENCE_USAGE_NAMES})
    seen_ids = set()
    duplicates = missing_ids = total = records = 0

    with ExitStack() as cleanup:
        staging_roots = {}
        staged = []
        for destination in outputs:
            parent = destination.parent
            parent.mkdir(parents=True, exist_ok=True)
            if parent not in staging_roots:
                staging_roots[parent] = Path(cleanup.enter_context(
                    tempfile.TemporaryDirectory(prefix=".year-validator-", dir=str(parent))))
            staged.append(staging_roots[parent] / destination.name)
        with open_exact_top_level_json(input_path, chunk_size=chunk_size) as source:
            with ExactJSONWriter(staged[0], is_object=source.is_object) as checked, \
                    AtomicTextWriter(staged[1], encoding="utf-8-sig", newline="") as incorrect_handle, \
                    AtomicTextWriter(staged[2], encoding="utf-8-sig", newline="") as no_year_handle, \
                    AtomicTextWriter(staged[3], encoding="utf-8-sig", newline="") as audit_handle:
                writers = [csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
                           for handle in (incorrect_handle, no_year_handle, audit_handle)]
                for writer in writers:
                    writer.writeheader()
                for record_key, record in source:
                    records += 1
                    for item, relative_pointer in walk_monetary_items(record):
                        total += 1
                        item_id = item.get(ID_FIELD)
                        if not isinstance(item_id, str) or not item_id:
                            missing_ids += 1
                        elif item_id in seen_ids:
                            duplicates += 1
                        else:
                            seen_ids.add(item_id)
                        result = validator.check(item)
                        basis = _validation_basis(validator, item, reference_usage)
                        comparison = _comparison_basis(item, result)
                        item[STATUS_FIELD] = result.status
                        counts[result.status] += 1
                        reasons[result.reason] += 1
                        reason_codes[result.reason.split(":", 1)[0].strip()] += 1
                        basis_counts[basis] += 1
                        comparison_counts[comparison] += 1
                        if result.status == "True":
                            true_basis_counts[basis] += 1
                            true_comparison_counts[comparison] += 1
                        row = _report_row(item, record_key, relative_pointer, result, basis, comparison)
                        writers[2].writerow(row)
                        if result.status == "False":
                            writers[0].writerow(row)
                        elif result.status == "no_year":
                            writers[1].writerow(row)
                        if progress_every and total % progress_every == 0:
                            print("Checked {:,} monetary items...".format(total), flush=True)
                    checked.write_entry(record_key, record)
                if total == 0:
                    raise ValueError("No monetary items were found in the supplied JSON object or array.")
        _require_unchanged(input_path, input_snapshot)
        if reference_path is not None:
            _require_unchanged(reference_path, reference_snapshot)
        _require_unchanged(script_path, code_snapshot)
        summary = {
            "schema_version": "2.0", "validator_version": __version__,
            "ruleset_version": RULESET_VERSION,
            "comparison_policy": {
                "version": COMPARISON_RULES_VERSION,
                "comparison_order": list(_COMPARISON_NAMES[:-1]),
                "full_year_difference_exclusive_limit": YEAR_DIFFERENCE_LIMIT,
                "full_year_difference_uses_signed_values": True,
                "same_sign_required_for_full_year_tolerance": False,
                "omitted_century": {
                    "stored_minimum": 100, "stored_sign": "positive",
                    "candidate_minimum": 1, "candidate_maximum": 99,
                    "modulus": 100, "difference_exclusive_limit": YEAR_DIFFERENCE_LIMIT,
                    "wraparound": False,
                },
                "omitted_century_and_decade": {
                    "stored_minimum": 100, "stored_maximum": 9999,
                    "exactly_one_candidate": True,
                    "candidate_minimum": 1, "candidate_maximum": 9,
                    "modulus": 10, "match": "exact",
                },
            },
            "python_version": platform.python_version(),
            "started_utc": started_utc, "completed_utc": _utc_now(),
            "seconds": round(time.monotonic() - started, 3),
            "input_file": input_path.name,
            "input_sha256": input_snapshot["sha256"],
            "input_size_bytes": input_snapshot["size_bytes"],
            "code_file": script_path.name,
            "code_sha256": code_snapshot["sha256"],
            "code_size_bytes": code_snapshot["size_bytes"],
            "approved_exception_file": reference_path.name if reference_path is not None else None,
            "approved_exception_sha256": reference_snapshot["sha256"] if reference_snapshot is not None else None,
            "approved_exception_size_bytes": reference_snapshot["size_bytes"] if reference_snapshot is not None else None,
            "output_file": outputs[0].name,
            "output_files": {
                kind: {"filename": destination.name, "sha256": _file_snapshot(temporary)["sha256"],
                       "size_bytes": temporary.stat().st_size}
                for kind, temporary, destination in zip(
                    ("checked_json", "incorrect_csv", "no_year_csv", "audit_csv"), staged[:4], outputs[:4])
            },
            "top_level_records": records, "items_checked": total,
            "status_counts": dict(counts), "reason_counts": dict(reasons.most_common()),
            "reason_code_counts": dict(reason_codes.most_common()),
            "validation_basis_counts": dict(basis_counts),
            "true_counts_by_basis": dict(true_basis_counts),
            "comparison_basis_counts": dict(comparison_counts),
            "true_counts_by_comparison_basis": dict(true_comparison_counts),
            "reference_usage_counts": dict(reference_usage),
            "duplicate_id_occurrences": duplicates, "items_without_usable_id": missing_ids,
            "notes": [
                "Only the conversion-status field was added or refreshed; year values and other fields were preserved.",
                "The full audit contains one row per monetary item, including True, null, and repeated IDs.",
                "Validation basis identifies the method attempted; it does not assert that a year was found.",
                "True means acceptance by exact equality, full-year difference below 15, or an omitted-century/decade comparison rule; it is not an accuracy estimate.",
                "Comparison basis distinguishes exact matches from tolerance/restoration decisions; accepted_hijri_years remains the extracted or approved candidate set.",
                "Full-year tolerance uses signed integer arithmetic without a same-sign restriction; the suffix rules apply to positive stored years.",
                "no_year covers absent dates, other eras, and unsupported wording; inspect the reason and original text.",
                "Fractional and exponent number tokens are preserved exactly; formatting and string escaping may change, and integer -0 may become 0.",
                "Source hashes were rechecked before publication. The summary is published after all four data/report files.",
            ],
        }
        with AtomicTextWriter(staged[4], encoding="utf-8", newline="\n") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        _publish_outputs(staged, outputs)
    return summary


def main():
    summary = validate_corpus(
        INPUT_JSON, OUTPUT_JSON, INCORRECT_CSV, NO_YEAR_CSV, SUMMARY_JSON,
        APPROVED_EXCEPTIONS_JSON, PROGRESS_EVERY,
        audit_path=AUDIT_CSV, chunk_size=READ_CHUNK_SIZE,
    )
    print("Checked {:,} monetary items.".format(summary["items_checked"]))
    for status, count in summary["status_counts"].items():
        print("  {}: {:,}".format(status, count))
    for label, path in (("Checked JSON", OUTPUT_JSON), ("Incorrect cases", INCORRECT_CSV),
                        ("No-year cases", NO_YEAR_CSV), ("Full audit", AUDIT_CSV),
                        ("Summary", SUMMARY_JSON)):
        print("{}: {}".format(label, Path(path).name))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, RecursionError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        raise SystemExit(2)
