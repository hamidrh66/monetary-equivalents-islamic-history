# Examples for Transaction Century Revision

The example texts are selected from the research corpus assembled for the dissertation. They demonstrate the input and enriched output of the century-revision procedure used in Section 2.3.3.

## Files

| File | Contents |
| --- | --- |
| `example_input.json` | Selected MIUs with their Arabic passages, headings, monetary records, and assigned transaction years before revision |
| `example_expected_output.json` | The corresponding records after merging, including the five revision fields described in the main README |

Use corresponding top-level MIU keys and preserve monetary-item order within each `ann.monetary_info` list. The workflow matches items by MIU key and list index. Corpus identifiers such as `monetary_item_id` remain part of the records.

## Selection and output conventions

Selection uses `year_of_transaction_final_in_digits`. Eligible values represent years from 1 through 99, including one-digit years. The workflow accepts integers or one- or two-digit strings in ASCII, Arabic-Indic, or Persian digits. Years of 100 or greater, missing values, zero, negatives, decimals, and malformed values are skipped.

The first generated field, `year_of_transaction_less_than_hundred_revised_in_digits`, records one of four outcomes:

- `"correct"`: the supplied year is accepted as an actual year from 1 through 99 AH.
- A numeric string: a restored year of at least 100 that preserves the supplied short year.
- `"null"`: no justified revision is available.
- `"not_sent"`: the input year was ineligible for a model request.

The other four generated fields record evidence type, a verbatim source quotation, model confidence, and a concise English reason. Resolved results use a JSON number from zero to one for confidence. An unresolved result uses the literal string `"null"` in all five fields. For `"not_sent"`, the remaining four fields are also `"null"`.

The original final-year, Arabic-year, and source fields remain in the output with their existing values. A numeric revision is recorded separately; applying it to the final year is a subsequent step. The examples can illustrate the different outcomes where suitable cases exist in the corpus. Audit reports distinguish valid unknowns from technical failures.

## Running the examples

For the notebook, set `USE_SYNTHETIC_EXAMPLE = False`, point `SETTINGS["input_json"]` to the corpus sample, and choose a separate working directory and run identifier. Follow [Running the notebook](../README.md#running-the-notebook).

For the Python program, run these commands from the component folder:

```bash
python -m pip install -e ./code
python -m century_revision --config config/config.examples.json build
python -m century_revision --config config/config.examples.json estimate
```

The supplied example configuration processes the entire sample and writes to `runs/corpus-examples-001`. Paths in this configuration are relative to its own directory. Follow [Running the Python program](../README.md#running-the-python-program) for submission, retrieval, and merging. Live submission requires OpenAI API access and incurs charges.

Model outputs can vary across executions. Treat the expected output as a recorded reference result and compare item correspondence, revision values, evidence, and quotations when examining a new run.
