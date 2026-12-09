# Chronological and Geographical Anchoring Using LLM Knowledge

## Dissertation context

This software accompanies Section 2.3.2 of the doctoral dissertation by **Hamid Reza Hakimi**, University of Hamburg.

*Monetary Equivalents in Premodern Islamic Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic History*

## Project overview

This component infers chronological and geographical anchors for monetary references in classical Arabic historical and biographical texts. It gives priority to the supplied passage and applicable headings, then permits historical and geographical knowledge held by the model. The intended input is the output of the text-derived anchoring procedure, or a prepared subset with the same structure. [Section 2.3.1 workflow](../text_derived_chronological_and_geographical_anchors/).

Each run uses one configured model through the OpenAI Batch API. The supplied notebook prepares grouped requests, submits batches, downloads responses, validates each dimension, and appends eleven LLM-knowledge fields to the monetary records. Its default model identifier is `gpt-5.6-luna`.

The broader dissertation workflow also uses separate procedures for selecting unresolved dimensions between model passes, consolidating accepted assignments into final fields, and adding neighboring context to eligible chronicle passages. Those procedures prepare or consume this component's data. This notebook processes the `head` and `txt` supplied for one run and writes the LLM-knowledge fields described below.

## Folder structure

```text
chronological_and_geographical_anchoring_using_llm_knowledge/
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── code/
│   ├── monetary_transaction_time_place_LLM_knowledge_openai_batch_github_version.ipynb
│   └── monetary_transaction_time_place_LLM_knowledge_openai_batch_github_version.py
└── examples/
    ├── README.md
    ├── example_input.json
    └── example_expected_output.json
```

Configuration settings, the extraction prompt, and the response schema are embedded in the code. The examples contain selected records from the research corpus assembled for the dissertation. [Examples README](examples/README.md).

## Requirements

- Python 3.10 or later.
- The Python packages `openai`, `tiktoken`, and `pandas`.
- An OpenAI API account with access to the configured model and Batch API. Submitted requests incur API charges.
- Google Colab and Google Drive for the default notebook workflow, or a local Jupyter environment with suitable input and output paths.

Install the runtime dependencies from this folder.

```bash
python -m pip install -r requirements.txt
```

The notebook also installs or updates these packages in its first code cell. Google Colab supplies `google.colab`. A local notebook environment requires its own Jupyter installation.

The requirements file lists the direct dependencies identified in the notebook. The supplied file records package names without exact versions. Record the installed package versions when documenting a new execution environment.

## Input data and selection

Supply a UTF-8 JSON object keyed by MIU identifiers. Each MIU represents a textual unit that can contain several monetary references.

| Field within each MIU | Content |
| --- | --- |
| `txt` | Complete Arabic passage |
| `head` | Hierarchical headings with keys such as `h1`, `h2`, and `h3` |
| `ann.monetary_info` | List of previously extracted monetary records |

The following fields within each monetary record determine selection and identify the transaction.

| Field | Role |
| --- | --- |
| `exact_phrase_in_text_Arabic` | Phrase locating the monetary transaction in `txt` |
| `year_of_transaction_approximate_Arabic` | A missing value requests year inference |
| `place_of_transaction_approximate_Arabic` | A missing value requests place inference |

Year and place are selected independently. A record with both approximate Arabic values present requires no model request. The selection rule uses these two approximate fields exclusively. Earlier explicit values should already have been carried into them by the preceding workflow. The numeric-year field, review flags, final fields, and earlier LLM-knowledge fields do not independently control selection.

An absent field, JSON `null`, an empty string, or a case-insensitive string such as `"null"`, `"none"`, or `"nan"` is treated as missing. Generated absent values use the literal string `"null"`.

Matching uses the top-level MIU identifier and the zero-based index of the monetary item within `ann.monetary_info`. Any `monetary_item_id` is retained as part of the corpus data. Preserve item order when preparing corresponding input and output samples. [Example input](examples/example_input.json).

### Model input and transaction phrases

The model receives the applicable `h1`, `h2`, and subsequent numbered headings, the full `txt`, and a list of items. Each item contains `monetary_index`, `need_year`, `need_place`, and `exact_phrase_in_text_Arabic`. Heading metadata such as `page_tag` and the other corpus annotations stay in the local corpus. The requests use the supplied text and model knowledge without web search or external retrieval.

The transaction phrase must identify a span in the supplied passage. If the stored phrase differs from the passage, the request builder attempts recovery using whitespace normalization, Arabic token matching, monetary expressions, and contextual cues. Successful recovery produces a verbatim span from `txt` and is recorded in `audit/transaction_locator_repairs.csv`. The original phrase annotation is retained in the output corpus.

Missing or unrecoverable phrases are recorded in `audit/build_errors.csv`. Inspect this report alongside the output because these exclusions receive `none` values during merging.

## Evidence hierarchy

For each requested dimension, the prompt uses the following order of preference.

| Evidence type | Chronological assignment | Geographical assignment |
| --- | --- | --- |
| `explicit_text` | A date in the passage connected with the transaction | A place in the passage connected with the transaction |
| `header` | A date in an applicable heading | A place in an applicable heading |
| `event_inference` | The known date of an identifiable event connected with the transaction | The known location of an identifiable event connected with the transaction |
| `reign_inference` | The ruler's last regnal year or death year, where the transaction belongs to that reign | The identifiable court or seat of rule associated with the transaction at the relevant time |
| `biographical_proxy` | A relevant office or activity, with birth or death used as a last resort | A relevant residence, office, or sphere of activity |
| `none` | A missing assignment | A missing assignment |

The prompt requires one Hijri year in one to four ASCII digits and one place per resolved dimension. It prefers the candidate most closely connected to the transaction. For equally applicable dates spanning up to thirty years, it permits the latest plausible year. Wider unresolved ambiguity calls for `none`. The thirty-year rule is a prompt instruction. The numeric validator checks formatting and can reduce a simple numeric range or list to its latest year.

For `explicit_text` and `header`, the Arabic value is copied from the relevant source. For the three inference categories, the model supplies an Arabic year expression or a conventional historical Arabic place name. A geographical proxy requires a connection through residence, office, or activity. A nisba alone is insufficient.

Evidence quotations reproduce a contiguous span from the supplied passage or headings. In a knowledge-based assignment, the quotation identifies the person, event, court, or office that supports the inference. A concise English reason explains the connection to the transaction. Confidence is supplied by the model as a number between zero and one and is recorded for interpretation. Acceptance uses the structural and textual checks below without a separate confidence cutoff.

## Running the notebook

1. Open the notebook in Google Colab and put the input JSON in Google Drive. Start with the small corpus sample when checking setup. [Notebook](code/monetary_transaction_time_place_LLM_knowledge_openai_batch_github_version.ipynb).
2. Add a Colab secret named `OPENAI_API_KEY` and enable notebook access. The environment variable `OPENAI_API_KEY` is also supported.
3. Set `INPUT_JSON`, `WORK_ROOT`, and a descriptive `RUN_ID` in the configuration cell. For local Jupyter, set `USE_GOOGLE_DRIVE = False` and use local paths. With Colab, use `/content/drive` as the dedicated mount location. The mount routine removes a nonempty directory at `GOOGLE_DRIVE_MOUNT` when it is unmounted, so that location must be reserved for mounting Drive.
4. Run the installation, configuration, client initialization, prompt/schema, helper, and request-building cells. Inspect the item counts, transaction-phrase repairs, build errors, oversized items, and token/cost estimate. Verify the configured pricing assumptions and your account's queue limit before submission.
5. Run the submission cell. It saves each successful Batch ID to `manifest.json` and skips files with recorded IDs on subsequent submission passes.
6. Run the refresh/download cell to retrieve the current status of every saved batch and download available response and error files. Rerun this cell as batches progress.
7. Run the merge/validation cell, inspect the output and audit reports, and refresh and merge again when more results become available.

### Resuming and subsequent passes

To resume a run after a disconnect, restore the same input, configuration, `RUN_ID`, and working directory. Reinitialize the notebook's settings, client, prompt, and helpers, then run the request-building cell to check the saved manifest before refreshing and merging. The manifest checks the input, prompt, and schema hashes along with the model, reasoning effort, output limit, request-builder version, grouping/token limits, and pilot limit. Its recorded paths require the working directory to remain available at the same location.

Use a new `RUN_ID` for a new model, input, or request configuration. `MAX_OBJECTS` selects an insertion-order prefix of the input for a pilot. Records outside that prefix remain in the output with their existing contents.

For a later model pass, prepare the remaining dimensions and consolidate accepted results separately, as described in Section 2.3.2. Feeding a previous output directly into a new run reselects dimensions whose approximate Arabic fields are still missing and replaces the eleven LLM-knowledge fields for each processed monetary record. The selection rule above should therefore guide preparation of each subsequent input.

### Default configuration

| Setting | Value in the supplied notebook |
| --- | --- |
| Model (`MODEL`) | `gpt-5.6-luna` |
| Reasoning effort | `medium` |
| Maximum output tokens per request | `12000` |
| Maximum monetary items per request | `5`, split further when required |
| Estimated input-token cap per request | `260000` |
| Maximum requests per batch file | `40000` |
| Maximum batch-file size | `190 * 1024 * 1024` bytes |
| Maximum MIUs (`MAX_OBJECTS`) | `None`, processing the complete input |
| API endpoint | `/v1/responses` through the Batch API |
| Batch completion window | `24h` |
| Request-builder version | `transaction_locator_recovery_v2` |
| Prompt version | `transaction_llm_knowledge_time_place_v1_2026-08-20` |

The configured model name is an alias without a dated snapshot identifier. Record the model and execution environment for each run. Pricing variables and the assumed output-token count are editable cost-estimation inputs. Model responses may vary across executions.

## Output data

The merge retains the original corpus structure and appends the following fields to each processed monetary object. Existing copies of these eleven fields are replaced by the current run's values.

| Field | Content |
| --- | --- |
| `year_of_transaction_approximate_LLM_knowledge_Arabic` | Arabic year expression, or `"null"` |
| `year_of_transaction_approximate_LLM_knowledge_in_digits` | One Hijri year as a string of ASCII digits, or `"null"` |
| `year_LLM_knowledge_evidence_type` | Evidence category, `none`, or `not_sent` |
| `year_LLM_knowledge_evidence_quote` | Supporting quotation from the passage or headings, or `"null"` |
| `year_LLM_knowledge_confidence` | Model-reported number between zero and one, or the string `"null"` |
| `year_LLM_knowledge_reason` | Concise English explanation, or `"null"` |
| `place_of_transaction_approximate_LLM_knowledge_Arabic` | Arabic place name, or `"null"` |
| `place_LLM_knowledge_evidence_type` | Evidence category, `none`, or `not_sent` |
| `place_LLM_knowledge_evidence_quote` | Supporting quotation from the passage or headings, or `"null"` |
| `place_LLM_knowledge_confidence` | Model-reported number between zero and one, or the string `"null"` |
| `place_LLM_knowledge_reason` | Concise English explanation, or `"null"` |

A dimension with an existing approximate Arabic value receives `not_sent` in its new evidence field and `"null"` in its other new fields. Its earlier value remains in the original approximate field. The `monetary_index` returned by the model is used for matching.

### Missing assignments and completion

Interpret absent values using the audit reports together with the generated fields.

| Situation | Merged result and report |
| --- | --- |
| Approximate Arabic value already present | New evidence type `not_sent`, with null side fields |
| Model returns a validated unknown | Evidence type `none`, with null side fields |
| Monetary record excluded because its transaction phrase is missing or unrecoverable | Evidence type `none`, with `build_error` and its reason in the audit |
| Missing response, API failure, or failed dimension validation | Null/`none` fallback in the partial output, with an entry in `unresolved_dimensions.csv` |
| Single item exceeds the token cap | Recorded in `oversized_items.json` and remains technically unresolved |

The merge always writes `updated_dataset_partial.json`. It writes `updated_dataset.json` when the technical unresolved list is empty. A complete output can contain valid unknowns and monetary records excluded because their transaction phrases could not be used. Review `build_errors.csv` and the `build_error` columns in `merge_audit.csv` when interpreting `none` outcomes. Malformed entries that are not JSON objects remain in the corpus and are skipped during merging.

### Run files

All generated files belong to `WORK_ROOT / RUN_ID`.

| File or directory | Purpose |
| --- | --- |
| `manifest.json` | Run identity, hashes, batch IDs, statuses, and paths |
| `request_map.json` | Mapping of grouped requests to MIUs and monetary-item indices |
| `requests/` | JSONL Batch request files |
| `outputs/` | Downloaded Batch response files |
| `batch_error_files/` | Downloaded Batch error files |
| `updated_dataset_partial.json` | Latest merged corpus, including unresolved dimensions |
| `updated_dataset.json` | Merged corpus produced when the technical unresolved list is empty |
| `audit/merge_audit.csv` | Item-level fields, repairs, build exclusions, and unresolved status |
| `audit/build_errors.csv` | Malformed monetary items and transaction-phrase exclusions |
| `audit/transaction_locator_repairs.csv` | Recovered phrases used in model requests |
| `audit/oversized_items.json` | Items exceeding the configured token cap |
| `audit/merge_errors.csv` | Response, API, and validation errors |
| `audit/unresolved_dimensions.csv` | Dimensions awaiting a validated result |
| `audit/retry_requests.jsonl` | Original grouped requests associated with unresolved dimensions |

CSV reports are created when they have rows. The retry file exports original groups for separate handling, so a group can include both resolved and unresolved dimensions. Submission and registration of those retry results require a separate step. Oversized items have no original submitted request and require input preparation or a suitable configuration before they can be retried.

## Validation and audit

Year and place are checked independently. The validators check response completeness, item indices, required field types, evidence categories, confidence range, numeric-year format, and the occurrence of quotations in the permitted source. For `explicit_text` and `header`, the selected Arabic value must also occur in that source. Limited repairs normalize numeric formatting, reduce simple year ranges/lists, recover quotations, and canonicalize `none` outputs. The audit records the repairs.

These are structural and textual checks. Historical accuracy, the applicability of a recalled fact to a transaction, and Arabic-year/numeric-year equivalence require substantive verification. The recorded confidence expresses the model's assessment. The notebook establishes no empirical calibration for that score.

Only output and error files listed in the run's manifest are merged, and the input file hash is checked before merging. This ties each output to its recorded input and request configuration.

## Citation

When referring to this workflow, cite the dissertation code repository and identify the folder and section.

> Hakimi, Hamid Reza. *Code for: Monetary Equivalents in Premodern Islamic Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic History*. Folder `chronological_and_geographical_anchoring_using_llm_knowledge` (Section 2.3.2). [Source repository](https://github.com/hamidrh66/monetary-equivalents-islamic-history).

The repository concept DOI identifies its archive series. [Repository archive series](https://doi.org/10.5281/zenodo.18874976).

For a citation to an archived implementation, specify the release and version DOI of an archive containing this folder. Machine-readable component metadata and the preferred repository citation are provided in [CITATION.cff](CITATION.cff).

## License

The software is distributed under the MIT License. See the [root LICENSE](../LICENSE) for its terms.

The example texts are selected from the research corpus assembled for the dissertation. The examples README describes their contents and use. [Examples README](examples/README.md).
