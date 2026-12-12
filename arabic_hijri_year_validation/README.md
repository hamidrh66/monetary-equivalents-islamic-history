# Arabic Hijri Year Validation

**Hamid Reza Hakimi — University of Hamburg**

This directory provides a Python validator for Arabic Hijri year expressions and their stored integer representations in JSON monetary records. It derives candidate years from the Arabic field, applies documented period conventions or optional reviewed references, and compares the stored year with those candidates. The comparison permits exact matches, numerical tolerance, and specified omitted-digit patterns.

A `"True"` status means acceptance under this policy; it does not necessarily mean exact digitization or establish a historical date. The program evaluates the supplied year fields rather than interpreting the complete historical passage or identifying which mentioned event belongs to a transaction. It adds a status to a new JSON copy and preserves both original year fields.

## Requirements and use

Use **Python 3.9 or later**. Runtime and tests require only the standard library. Processing is local, with no network or language-model calls.

In `arabic_hijri_year_validation/validate_years.py`, edit the configuration near the top:

```python
INPUT_JSON = SCRIPT_DIR / "data" / "corpus.json"
OUTPUT_DIR = SCRIPT_DIR / "results"
APPROVED_EXCEPTIONS_JSON = None
```

An absolute input path also works. To use the synthetic example, set `INPUT_JSON` to `SCRIPT_DIR / "examples" / "sample_corpus.json"`. From the `arabic_hijri_year_validation` directory, run:

```bash
python validate_years.py
```

There are no command-line options. Choose a new `OUTPUT_DIR` for another run because existing outputs are not overwritten. `PROGRESS_EVERY` controls progress messages; `0` disables them.

## Input and status fields

The usual structure is:

```json
{
  "record-key": {
    "ann": {
      "monetary_info": [
        {
          "monetary_item_id": "example-001",
          "year_of_transaction_final_Arabic": "ثمان وستين ومائة",
          "year_of_transaction_final_in_digits": "168"
        }
      ]
    }
  }
}
```

A top-level list of records or paired year-field objects is also supported. Each monetary-item occurrence is checked, including repeated identifiers. Processing reads one top-level entry at a time; each entry must fit in memory.

The stored year must be one nonzero JSON integer or an ASCII integer string, optionally negative. Surrounding whitespace and leading zeros are allowed. Booleans, floats, lists, ranges, and non-ASCII target digits are invalid. Arabic-Indic and Persian digits are supported in the Arabic source field.

The output adds or refreshes `year_of_transaction_final_Arabic_conversion_status`. All four values are **strings**:

| Status | Meaning |
| --- | --- |
| `"True"` | The stored integer passes an applicable comparison rule. |
| `"False"` | Candidates exist, but the stored value is missing, invalid, or passes none of the rules. |
| `"null"` | The Arabic field is JSON null or the text `null`, ignoring surrounding whitespace and case. |
| `"no_year"` | No supported absolute Hijri candidate was obtained, including missing/empty fields, unsupported wording, and unresolved calendars. |

## Candidate extraction

Arabic normalization and number vocabulary support spelled numbers and source digits. The word `سنة` is optional. Shared numerical components can be resolved within an expression where supported. Context rules filter recognized days, months, ages, durations, amounts, and editorial references.

The target calendar is Hijri; explicit before-Hijra dates use negative integers. Other calendars are not generally converted into Hijri years. An optional reviewed reference can supply a Hijri equivalent.

Broad periods and approximate expressions use representative integers:

| Arabic expression | Candidate year(s) |
| --- | --- |
| `ثمان وستين ومائة` | 168 |
| `في سنة ١٦٥` | 165 |
| `- الطبقة العشرون 191- 200 ه V04P1025 tab20` | 191, 200 |
| `سنة خمس قبل الهجرة` | −5 |
| `سنة بضع وثمانين` | 80 |
| `سنة نيف وأربعين وثلاثمائة` | 340 |
| `العشرون الأولى من المائة الثالثة` | 220 |
| `القرن السادس` | 600 |
| `منتصف المائة الخامسة من الهجرة` | 450 |
| `أوائل العشر الثالث من القرن التاسع` | 821 |
| `أوائل النصف الثاني من القرن السابع` | 651 |
| `على رأس القرن الحادي عشر` | 1000 |
| `في الفصل الثاني من القرن السادس` | 600 |

`بضع` and `نيف` contribute zero to the determinate base. The specific `الفصل الثاني من القرن السادس` expression maps to 600; other `الفصل` period constructions are unsupported. These mappings are analysis conventions rather than exact event dates. A definite written year can take precedence over an explanatory century.

## Comparison policy

Candidate extraction does not consult the stored value. For a valid stored integer `v` and a nonempty candidate set `C`, the following rules are tested in order. Any one applicable rule is sufficient; the first successful rule determines the comparison outcome.

| Order | `comparison_basis` | Acceptance condition |
| --- | --- | --- |
| 1 | `exact_match` | `v in C`. |
| 2 | `within_year_tolerance` | Some candidate `c` satisfies `abs(v - c) < 15`. |
| 3 | `omitted_century` | `v >= 100`, and some candidate `c` from 1 through 99 satisfies `abs((v % 100) - c) < 15`. |
| 4 | `omitted_century_and_decade` | `100 <= v <= 9999`, there is exactly one candidate `c`, `1 <= c <= 9`, and `v % 10 == c`. |

The full-year rule uses signed arithmetic without a same-sign restriction: stored 7 passes against −7 because the difference is 14; stored 8 fails against −7 because the difference is 15. This is a numerical comparison, not a calendar conversion. A difference of 15 fails its tolerance test, although another rule or candidate may still accept the item.

The omitted-century rule includes one-digit candidates, permits multiple candidates, and has no upper bound on the positive stored year's length. Suffix distance does not wrap across 99 and 00. The final-digit fallback instead requires exactly one candidate and exact digit agreement within its stated target bounds.

| Stored year | Candidate list | Outcome |
| --- | --- | --- |
| 94 | `[4, 90]` | Accepted: full-year difference 4. |
| 756 | `[56]`, `[50]`, `[29, 56]`, or `[29, 50]` | Accepted by the last-two-digit rule. |
| 107 | `[7, 29]` or `[8]` | Accepted by the last-two-digit rule. |
| 367 or 1127 | `[7]` | Accepted by the singleton final-digit rule. |
| 367 | `[8]` or `[7, 8]` | Not accepted. |
| 10067 | `[7]` | Not accepted; the final-digit fallback excludes five-digit targets. |
| 10007 | `[7]` | Accepted by the independent last-two-digit rule. |
| 151 / 150 | `[165]` | 151 passes; 150 fails at difference 15. |
| 700 | `[99]` | Not accepted; there is no circular wrap. |

Ranges produce their written endpoints. Comparison then permits nearby values: stored 205 passes against `[191, 200]`, even though it lies outside the range. Candidate sets are never expanded or replaced. Stored 756 accepted against `[50]` still has candidate list `[50]`, recorded in `accepted_hijri_years`.

## Outputs and audit

For `corpus.json`, the following files are written in `OUTPUT_DIR`:

| File | Contents |
| --- | --- |
| `corpus_years_checked.json` | Records with status strings added or refreshed. |
| `corpus_incorrect_years.csv` | All `"False"` items. |
| `corpus_no_year.csv` | All `"no_year"` items. |
| `corpus_year_validation_audit.csv` | One row for every checked item. |
| `corpus_year_check_summary.json` | Counts, policy settings, runtime metadata, and checksums. |

CSV reports retain both year fields, identifiers, record locations, candidate lists, status, reasons, and details. The audit distinguishes:

- **`validation_basis`**: candidate or decision provenance—`numeric_rule`, `period_convention`, `approved_reference`, `approved_non_year_marker`, or `not_assessed`.
- **`comparison_basis`**: one of the four acceptance outcomes above, or `not_accepted` for `"False"`, `"null"`, and `"no_year"`.

A reference-derived candidate can pass through tolerance; provenance alone does not establish equality. The summary records both kinds of counts, including `comparison_basis_counts` and `true_counts_by_comparison_basis`, and the numerical policy settings.

SHA-256 hashes identify the input, executed script, optional reference ledger, and checked JSON/CSV outputs. Retain the summary with those exact files to identify a computation. The program checks for source changes during processing, stages outputs, and writes the summary last. Original year values remain unchanged; JSON formatting may differ. Decimal and exponent values are preserved without binary-float rounding.

## Optional reviewed references

`APPROVED_EXCEPTIONS_JSON` defaults to `None`. To supply reviewed evidence, set it to a JSON ledger path. The synthetic [sample ledger](examples/sample_approved_exceptions.json) illustrates `item_references` and `confirmed_non_year_markers`.

A reference requires both the item identifier and normalized Arabic wording to match. Year references supply `accepted_hijri_years`; marker references supply a non-year decision. The same comparison policy applies to supplied years. Document the source passage, justification, and reviewer for substantive decisions, and preserve the ledger used in each run.

## Tests and limitations

Run the regression tests from this directory:

```bash
python -m unittest discover -s tests -v
```

The tests exercise Arabic examples, comparison boundaries, reference guards, status strings, audit classification, preservation, and file handling. They do not measure historical accuracy. A suitable independent evaluation should examine accepted and flagged records against their sources, distinguishing candidate provenance from comparison outcome.

### Partial parsing and damaged text

Unknown or corrupted number words can leave a recognized suffix. Two documented cases currently accept partial parses:

| Arabic field | Computed candidate accepted by exact membership |
| --- | --- |
| `سنة اشنين وثلاثين ومائة` | 130 |
| `سنة حمس وتسعين ومائة` | 190 |

The two `expectedFailure` tests in `tests/test_known_limitations.py` record desired nonacceptance of these cases. No corrected reading is asserted. Tolerance can also accept values near an incorrectly parsed candidate. Context filters are heuristic, and unsupported text does not invariably become `"no_year"`. Conversely, `"no_year"` does not prove that the historical source contains no date.

## Acknowledgment, license, and citation

Normalization and number vocabulary incorporate resources from the **EIS1600 Temporal Entity Recogniser**, copyright 2026 EIS1600. Their source attribution is retained in the script. The software is distributed under the [MIT license](LICENSE).

Please cite the main research repository:

Hakimi, Hamid Reza. *Code for: Monetary Equivalents in Premodern Islamic Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic History*. [Repository](https://github.com/hamidrh66/monetary-equivalents-islamic-history). [DOI: 10.5281/zenodo.18874976](https://doi.org/10.5281/zenodo.18874976).

Machine-readable citation information is provided in [CITATION.cff](CITATION.cff).
