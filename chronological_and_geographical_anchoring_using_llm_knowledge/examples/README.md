# Examples for Chronological and Geographical Anchoring Using LLM Knowledge

The example texts are selected from the research corpus assembled for the dissertation. These files demonstrate the input and enriched output of the extraction procedure used in Section 2.3.2.

## Files

| File | Contents |
| --- | --- |
| `example_input.json` | Selected MIUs with their passages, headings, monetary records, and approximate year/place fields before the LLM-knowledge pass |
| `example_expected_output.json` | The corresponding records after the pass, including the eleven LLM-knowledge fields described in the main README |

The two files use corresponding top-level MIU keys and the same monetary-item order within each `ann.monetary_info` list. Existing corpus identifiers and contextual information support tracing each assignment to its source passage.

## Selection and output conventions

The notebook requests a year when `year_of_transaction_approximate_Arabic` is missing and a place when `place_of_transaction_approximate_Arabic` is missing. Both checks are independent. An existing approximate value gives the new dimension an evidence type of `not_sent` and null side fields.

The sample output shows the merged corpus structure. Arabic values and quotations are strings. An available confidence value is a JSON number from zero to one. Absent side fields, including confidence and reason, use the literal string `"null"`.

A `none` evidence label can reflect an unknown returned by the model or a monetary record excluded because its transaction phrase is missing or unrecoverable. The audit files distinguish these cases and also identify technically unresolved dimensions. [Output and audit documentation](../README.md#output-data).

## Running the examples

Set `INPUT_JSON` to `example_input.json`, choose a separate `WORK_ROOT` and `RUN_ID`, and follow the notebook instructions. Inspect the request-building reports and cost estimate before submitting requests. Live submission requires OpenAI API access and incurs charges. [Running the notebook](../README.md#running-the-notebook).

Repeated executions may produce different assignments or quotations. Compare the item correspondence, fields, evidence categories, and source quotations when examining a new run against the supplied output.

## Corpus provenance

These examples come from the research corpus used for the dissertation. Their scope is to demonstrate the script's input and output on selected historical and biographical passages.
