# Sample data

[sample_corpus.json](sample_corpus.json) contains **33 synthetic records** covering Arabic numbers, alternatives, period expressions, tolerance boundaries, negative years, nulls, and invalid target types. The optional [sample reference ledger](sample_approved_exceptions.json) demonstrates supplied year references and editorial-marker decisions. See the [project README](../README.md) for field definitions and the complete comparison policy.

## Run the sample

Set these values in `validate_years.py`, above the output-path definitions:

```python
INPUT_JSON = SCRIPT_DIR / "examples" / "sample_corpus.json"
OUTPUT_DIR = SCRIPT_DIR / "results" / "demo_rules"
APPROVED_EXCEPTIONS_JSON = None
```

Run from the project directory:

```text
python validate_years.py
```

The script creates a checked JSON copy, two issue CSVs, a full audit CSV, and a summary JSON. It changes only the conversion-status field. Existing outputs are never overwritten; choose a different output directory for another run.

A `"True"` status means acceptance under the comparison policy. The audit distinguishes exact equality from tolerance and omitted-digit acceptance. Candidate years and stored values remain unchanged.

## Expected counts

| Status | Without ledger | With sample ledger |
| --- | ---: | ---: |
| `"True"` | 21 | 21 |
| `"False"` | 8 | 8 |
| `"null"` | 2 | 2 |
| `"no_year"` | 2 | 2 |
| **Total** | **33** | **33** |

Each run produces 8 incorrect-case rows, 2 no-year rows, and 33 audit rows, excluding CSV headers. Both the string `"null"` and JSON `null` occur in the sample.

The audit's `comparison_basis` counts are:

| Comparison basis | Count |
| --- | ---: |
| `exact_match` | 8 |
| `within_year_tolerance` | 4 |
| `omitted_century` | 7 |
| `omitted_century_and_decade` | 2 |
| `not_accepted` | 12 |

`not_accepted` includes `"False"`, `"null"`, and `"no_year"`. The separate `validation_basis` column identifies the source of the candidates or classification: number recognition, a period convention, or an optional reference.

## Selected cases

| Item | Candidates | Stored year | Result |
| --- | --- | --- | --- |
| `demo.006` | 600 from `في الفصل الثاني من القرن السادس` | `"600"` | Exact match. |
| `demo.013` | 165 | `"179"` | Difference 14 passes. |
| `demo.002` | 165 | `"180"` | Difference 15 fails. |
| `demo.015` | 50 | `"756"` | Suffix 56 differs from 50 by 6. |
| `demo.019` | 7 | `"367"` | The single candidate matches the final digit. |
| `demo.024` | 7 | `"10067"` | The suffix comparison fails; five-digit values cannot use the additional last-digit rule. |
| `demo.029` | −7 | `"7"` | Signed numerical difference 14 passes. |
| `demo.030` | −7 | `"8"` | Signed numerical difference 15 fails. |

The full-year tolerance uses signed integer arithmetic, with no same-sign restriction. The suffix rules apply to positive stored years and positive short candidates. Suffix differences do not wrap between 99 and 0.

## Optional reference ledger

Use a new output directory and set:

```python
OUTPUT_DIR = SCRIPT_DIR / "results" / "demo_with_references"
APPROVED_EXCEPTIONS_JSON = SCRIPT_DIR / "examples" / "sample_approved_exceptions.json"
```

The synthetic ledger changes two items:

| Item | Without ledger | With ledger |
| --- | --- | --- |
| `demo.007` | `"no_year"` for the non-Hijri text `سنة 137 للمسيح` | `"True"` using the supplied candidate −500; provenance `approved_reference`. |
| `demo.011` | `"True"` for the bare number 133 | `"no_year"` using the editorial-marker reference; provenance `approved_non_year_marker`. |

The validator reads the supplied calendar reference; it does not calculate that conversion. References require both the item ID and the normalized Arabic phrase to match. The opposite status changes leave the aggregate counts unchanged. Accepted-result provenance changes from 19 numeric and 2 period cases to 18 numeric, 2 period, and 1 reference case.

## Tests

```text
python -m unittest discover -s tests -v
```

Tests cover comparison boundaries, source preservation, audit classifications, reference guards, and output safety. Two expected failures document current OCR-recognition limitations.
