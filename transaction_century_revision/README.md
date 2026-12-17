# Transaction Century Revision

## Dissertation context

This software accompanies Section 2.3.3 of the doctoral dissertation by **Hamid Reza Hakimi**, University of Hamburg.

*Monetary Equivalents in Premodern Islamic Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic History*

## Project overview

This component reviews monetary transactions assigned a short Hijri year from **1 through 99**. It checks whether the assigned year belongs to the first century AH or whether an omitted century can be restored using the Arabic passage, its applicable headings, and historical knowledge held by the model.

The software uses the OpenAI Batch API with one configured model per run. It prepares grouped requests, records their submission and processing state, validates the responses, and appends five revision fields to the original monetary records. The supplied default model identifier is `gpt-5.6-luna`.

The existing final year, Arabic year expression, and source fields remain in the output. Proposed revisions are recorded separately. Applying accepted revisions to the final chronology is a subsequent consolidation step.

The package provides a standalone Colab/Jupyter notebook and a modular Python program using the same implementation. The [preceding anchoring component](../chronological_and_geographical_anchoring_using_llm_knowledge/) supplies chronological and geographical assignments; this component reviews eligible short values after the workflow has populated `year_of_transaction_final_in_digits`.

## Folder structure

| Path | Purpose |
| --- | --- |
| `README.md` | Technical documentation for this component |
| `CITATION.cff` | Component metadata and preferred citation to the dissertation repository |
| `requirements.txt` | Runtime dependency ranges |
| `.gitignore`, `.gitattributes` | Local-file exclusions and text-file conventions |
| `code/transaction_century_revision_colab.ipynb` | Standalone notebook containing the shared Python implementation |
| `code/revise_years.py` | Command-line launcher for the installed Python package |
| `code/src/century_revision/` | Configuration, prompts, helpers, workflow, and command-line implementation |
| `code/pyproject.toml`, `code/MANIFEST.in` | Python installation and source-distribution metadata |
| `code/README.md`, `code/LICENSE` | Python-package instructions and a copy of the repository's MIT License |
| `code/requirements-tested.txt` | Dependency snapshot supplied with the original implementation |
| `code/scripts/build_notebook.py` | Generates the notebook from the shared Python source and documentation |
| `code/tests/` | Existing automated tests and their synthetic fixture |
| `config/config.example.json` | Editable configuration template for a corpus pilot |
| `config/config.examples.json` | Configuration for the selected corpus examples |
| `examples/README.md` | Explanation of the corpus input and reference output |
| `examples/example_input.json` | Selected records from the dissertation research corpus |
| `examples/example_expected_output.json` | Corresponding recorded output |

The two corpus JSON files are supplied by the researcher. The synthetic fixture under `code/tests/fixtures/` supports the notebook's built-in demonstration and software checks. It is separate from the historical examples in `examples/`.

The Python program reads an external JSON configuration, so `config/` is part of this package. The notebook keeps its editable settings in a cell. The prompt and response schema are defined in [prompts.py](code/src/century_revision/prompts.py) and embedded in the notebook.

## Requirements

- Python 3.10 or later.
- `openai>=2.0,<3` and `tiktoken>=0.8,<1`.
- Google Colab or a local Jupyter environment for the notebook.
- An OpenAI API account with access to the configured model and Batch API for live submission.

Install the runtime dependencies from this component's directory:

```bash
python -m pip install -r requirements.txt
```

Installing the Python package as described below also installs these dependencies. The notebook has its own dependency-installation cell. Google Colab provides `google.colab`; local Jupyter must be installed separately.

The requirements use the dependency ranges of the supplied implementation. The optional snapshot in `code/requirements-tested.txt` records the environment of an earlier local check and is retained for reference. Record the actual installed versions with each research run.

## Input data and selection

Supply a UTF-8 JSON object keyed by MIU identifiers. Each MIU represents a textual unit containing one or more monetary references.

| Field | Role |
| --- | --- |
| `txt` | Complete Arabic passage used as context |
| `head` | Optional numbered headings such as `h1`, `h2`, and `h3` |
| `ann.monetary_info` | List of monetary records |
| `exact_phrase_in_text_Arabic` within an item | Phrase locating the monetary transaction in the passage |
| `year_of_transaction_final_in_digits` within an item | Existing final Hijri year and the sole year-selection field |
| `monetary_item_id` within an item | Optional identifier retained in the corpus and audit records |

A top-level `monetary_info` list within an MIU is also supported when the nested list is absent. If both lists are present, `ann.monetary_info` takes precedence.

Selection includes integers from 1 to 99 and trimmed strings containing one or two digits in that range. ASCII, Arabic-Indic, and Persian digits are accepted. For example, `7`, `"07"`, `"21"`, `"٢١"`, and `"۲۱"` qualify. This includes one-digit years. AH 100 falls outside the numerical selection rule.

Missing values, JSON `null`, the string `"null"`, blanks, zero, negative years, booleans, decimal numbers, ranges, and values of 100 or more are skipped. A three-character numeric string such as `"021"` is also skipped. The Arabic year-expression field and any earlier revision fields do not independently control selection.

Matching uses the top-level MIU identifier and the zero-based position of the item in its monetary list. Preserve item order and keep the input file unchanged throughout a run. Existing `monetary_item_id` values are preserved as additional provenance.

### Context sent to the model

Each request contains the full `txt`, nonempty numbered headings in numerical order, and selected items with three fields: `monetary_index`, the normalized `year_of_transaction_final_in_digits`, and `exact_phrase_in_text_Arabic`. Heading metadata such as `page_tag` and the other corpus annotations remain in the local dataset. No web-search or external-retrieval tools are enabled.

Up to five monetary items from a passage share a request by default. Groups are split further when their estimated token count exceeds the configured cap. An individually oversized item is recorded for review.

If the transaction phrase is not a literal substring of the passage, the request builder attempts recovery using whitespace normalization, Arabic token matching, and monetary-context cues. A recovered locator is a span of the original passage and is recorded in `audit/transaction_locator_repairs.csv`; the original phrase annotation is preserved. Missing or unrecoverable locators are technical exclusions that must be resolved before a complete output can be produced.

## Century restoration and evidence

The prompt prioritizes a full date connected with the transaction in the passage, then an applicable heading. Where these do not establish the century, it permits historical inference from a connected event, reign, person, or office. A nearby date or person must have a defensible connection to the particular transaction.

| Evidence type | Interpretation |
| --- | --- |
| `explicit_text` | A connected date in the passage establishes the century |
| `header` | An applicable heading establishes the century, subject to more specific passage evidence |
| `event_inference` | An identifiable event connected with the transaction supplies the century |
| `reign_inference` | A relevant ruler's reign supplies the century |
| `biographical_proxy` | Relevant office or activity supplies the century, with birth/death context used as a last resort |
| `other` | Another connected and defensible form of evidence |

The proposed restored year must preserve the supplied short year: for example, 23 can become 123, 223, or 323, and 7 can become 107 or 607. The validator enforces this relationship using the last two digits. This procedure restores an omitted century; changing the underlying short-year value requires a separate correction.

For a resolved item, the model supplies an evidence category, a verbatim quotation from the passage or headings, a numerical confidence from zero to one, and a concise English explanation. Inference quotations identify the person, event, or other contextual evidence used in the reasoning. They do not provide an external bibliographical source for the inferred chronology. Unresolved conflicting evidence calls for an all-`"null"` result.

## Running the notebook

1. Open [transaction_century_revision_colab.ipynb](code/transaction_century_revision_colab.ipynb) in Colab or Jupyter. Its implementation cells contain the full Python package, so no separate source installation is required.
2. In the settings cell, set `USE_SYNTHETIC_EXAMPLE = False` to use the corpus examples or your corpus. Set `SETTINGS["input_json"]` and `SETTINGS["work_root"]` to the corresponding paths, and choose a descriptive `run_id`.
3. If using Google Drive in Colab, set `MOUNT_GOOGLE_DRIVE = True` and put both the input and run directory on Drive. For local Jupyter, keep Drive mounting disabled and use local paths.
4. Review `max_objects`. The notebook defaults to a pilot of 100 top-level MIUs. Set it to `None` for all input records, using a new run ID for a changed configuration.
5. Run the dependency, settings, shared-implementation, initialization, build, and estimate cells in order. Inspect the selected-item counts, requests, locator repairs, and build exclusions.
6. To submit, set `SUBMIT_NOW = True`, run that cell, and enter `SUBMIT` when prompted. Live submission transfers the selected passages and headings to OpenAI and incurs API charges. The client reads `OPENAI_API_KEY` from the environment, a Colab secret, or a hidden prompt.
7. Set `REFRESH_NOW = True` and run the refresh cell to retrieve the current Batch states and download available responses. Repeat as jobs progress.
8. Run the merge and audit cells. Use the completion flag and audit reports to distinguish a complete run from a partial output.

The original notebook defaults to an embedded synthetic demonstration with remote actions disabled. That mode is useful for checking the interface. With `USE_SYNTHETIC_EXAMPLE = False`, the configured corpus input is used instead. The examples in the component's `examples/` directory are selected from the research corpus assembled for the dissertation.

The first tokenizer use can download public encoding data. The build, estimate, and merge stages do not submit model requests. Supply optional price assumptions before building if a monetary estimate is required; the default prices are unset.

## Running the Python program

The Python edition is a package: keep `code/src/century_revision/` alongside its installation metadata. From this component's directory, install it with:

```bash
python -m pip install -e ./code
```

The commands below work in Git Bash on Windows as well as a Unix-style shell. If using a virtual environment on Windows with Git Bash, create and activate it before installation with `python -m venv .venv` and `source .venv/Scripts/activate`.

### Configure and build

Copy the corpus template and edit its paths and settings:

```bash
cp config/config.example.json config/config.json
python -m century_revision --config config/config.json build
python -m century_revision --config config/config.json estimate
```

Paths in a configuration file are relative to that file's directory. The supplied corpus template therefore uses `../data/input.json` and `../runs`. On Windows, forward slashes also make JSON paths easy to read, for example `C:/Users/YourName/project/input.json`.

For the researcher-supplied sample, use `config/config.examples.json`. It reads `examples/example_input.json` and processes all sample MIUs. [Example instructions](examples/README.md).

The corpus template starts with `max_objects: 100`. Set this to JSON `null` and use a new `run_id` for a full run. The limit counts MIUs in input order, including MIUs without eligible items. Records outside the selected prefix remain unchanged in the output.

### Submit, refresh, and merge

Make `OPENAI_API_KEY` available in your environment. The command-line program does not load a `.env` file automatically.

After reviewing the requests and estimate:

```bash
python -m century_revision --config config/config.json submit --yes
```

Retrieve available results and merge them:

```bash
python -m century_revision --config config/config.json refresh
python -m century_revision --config config/config.json merge
```

Rerun `refresh` and `merge` as required. An incomplete merge returns exit code `2`; a complete merge returns `0`. The installed `century-revision` command and `python code/revise_years.py` provide the same interface. Place `--config` before the stage name.

### Resuming and interrupted submissions

Resume with the same input, code, configuration, run ID, and paths. The manifest checks source and input hashes, configuration, prompt/schema, and immutable request artifacts. Changing the model, pilot limit, pricing assumptions, or other configuration requires a new run ID. Keep the active run at its original path and use one process or notebook against it at a time.

Submission records uploaded file IDs and Batch IDs and skips already registered jobs. An ambiguous timeout can leave a job running remotely; the saved state blocks an automatic duplicate submission. After identifying the matching existing job in the account, use `attach-batch` with its verified Batch ID and zero-based manifest batch index. Run `python -m century_revision attach-batch --help` for the arguments. The notebook provides a corresponding recovery cell.

The local run lock is released after normal operations. If a process crashes and leaves a lock, inspect its recorded host/PID and the manifest before removing it. Direct use of the `Workflow` class requires the caller to serialize operations.

### Default configuration

| Setting | Supplied value |
| --- | --- |
| Model | `gpt-5.6-luna` |
| Reasoning effort | `medium` |
| Maximum output tokens per request | `12000` |
| Maximum monetary items per request | `5`, split further when necessary |
| Estimated input-token cap per request | `260000` |
| Maximum requests per Batch file | `40000` |
| Maximum Batch-file size | `199229440` bytes, or `190 * 1024 * 1024` |
| Pilot limit in notebook and corpus template | `100` top-level MIUs |
| Pilot limit in corpus-example configuration | JSON `null`, processing all sample MIUs |
| Estimated output tokens per selected item | `250` |
| Input/output price assumptions | Unset (`null` in JSON; `None` in Python) |
| Queue-limit estimate setting | Unset |
| Endpoint | `/v1/responses` through the Batch API |
| Completion window | `24h` |

The model identifier is an alias without a dated snapshot. Preserve the recorded model and execution environment with each run. Token and price calculations are estimates; the optional queue setting produces a warning in the estimate and does not enforce a submission limit.

## Output data

Within the selected processing scope, the merge preserves the corpus structure and appends these five fields to monetary objects. Earlier copies of the same five fields are replaced.

| Field | Content |
| --- | --- |
| `year_of_transaction_less_than_hundred_revised_in_digits` | `"correct"`, a proposed restored year as a numeric string, `"null"`, or `"not_sent"` |
| `year_of_transaction_less_than_hundred_revised_evidence_type` | One of the resolved evidence categories, or `"null"` |
| `year_of_transaction_less_than_hundred_revised_evidence_quote` | Supporting source quotation, or `"null"` |
| `year_of_transaction_less_than_hundred_revised_confidence` | Model-reported JSON number between zero and one, or the string `"null"` |
| `year_of_transaction_less_than_hundred_revised_reason` | Concise English explanation, or `"null"` |

All missing generated values use the **literal string `"null"`**. For a resolved result, the evidence category, quotation, numerical confidence, and reason accompany the revision value.

| Situation | Revision-value field | Other four fields |
| --- | --- | --- |
| Model accepts the supplied short year as a first-century date | `"correct"` | Evidence supporting acceptance |
| Model restores an omitted century | Full numeric year string | Evidence supporting the proposal |
| Model cannot determine the century | `"null"` | All `"null"` |
| Input year is outside the selection rule | `"not_sent"` | All `"null"` |
| Eligible item lacks a technically accepted result | `"null"` in the partial output | All `"null"`; the technical audit identifies the problem |

`"correct"` leaves the existing short year in place. A numeric revision remains a separate proposal; it does not overwrite `year_of_transaction_final_in_digits`. A subsequent run still selects records according to that original final-year field, so earlier revision fields do not automatically exclude an item from another pass.

Malformed monetary entries that are not JSON objects remain unchanged, are reported as technically unresolved, and receive no new fields.

### Completion and run files

A successful merge writes `updated_dataset_partial.json`. It writes `updated_dataset.json` only when there are no technically unresolved items, no merge-error rows, and all registered batches have terminal statuses. A valid all-`"null"` model answer represents historical uncertainty and can occur in a complete output. A completed pilot covers only its configured prefix of the corpus.

Missing locators, oversized items, absent responses, API errors, and validation failures remain technical problems. Consult the reports before interpreting null results. If a later merge becomes incomplete, an earlier complete output is renamed to `updated_dataset_previous_<timestamp>.json`.

All run artifacts belong to `work_root / run_id`.

| Path | Purpose |
| --- | --- |
| `manifest.json` | Run identity, hashes, environment, counts, Batch IDs and statuses |
| `request_map.json` | Request-to-MIU and item-index mapping |
| `config.snapshot.json` | Resolved run settings |
| `system_prompt.snapshot.txt`, `response_format.snapshot.json` | Prompt and response schema |
| `requests/`, `outputs/`, `batch_error_files/` | Batch requests and downloaded response/error files |
| `updated_dataset_partial.json`, `updated_dataset.json` | Partial and complete merged outputs |
| `merge_summary.json` | Completion state and outcome counts |
| `audit/build_errors.json`, `audit/build_errors.csv` | Malformed items and transaction-locator failures |
| `audit/oversized_items.json` | Individual items exceeding the token cap |
| `audit/transaction_locator_repairs.csv` | Recovered transaction phrases |
| `audit/merge_audit.csv` | Item-level eligibility, outcomes, identifiers, fields, and repairs |
| `audit/merge_errors.csv` | Response, API, matching, and validation errors |
| `audit/technical_unresolved_items.csv` | Items awaiting technically accepted results |
| `audit/retry_requests.jsonl` | Original requests containing technically unresolved items |

CSV reports are present when they have rows. The retry file is an export for inspection and separate recovery; the workflow does not automatically submit or register it. It can contain whole groups, including previously resolved siblings. Missing-locator and individually oversized cases have no submitted request and require preparation before retrying.

## Validation and audit

The validator checks required fields and types, permitted evidence categories, confidence range, and quotation occurrence. It accepts a restored numeric year only when it has at most four ASCII digits, is at least 100, and preserves the original short year modulo 100. It applies no separate upper bound of AH 1000.

`explicit_text` quotations must occur in the passage; `header` quotations must occur in a numbered heading. Other resolved categories can cite either source. Limited repairs normalize Arabic/Persian digits and simple year wrappers, recover near-verbatim quotations where possible, and canonicalize unresolved outputs. The audit records those repairs.

Grouped responses are accepted as a unit. Missing, duplicate, extra, or invalid item indices, or an invalid member result, prevent acceptance of that group. The saved request mapping and input hashes tie accepted results to the original MIUs and item positions.

These checks establish structural validity, the numerical suffix relationship, and source-quotation occurrence. Historical accuracy and the connection between evidence and the particular transaction require substantive review. Confidence records the model's assessment without a separate acceptance cutoff or empirical calibration.

Implementation details are available in [helpers.py](code/src/century_revision/helpers.py) and [workflow.py](code/src/century_revision/workflow.py).

## Software checks and notebook maintenance

After installing the Python package, run the supplied test suite and the notebook synchronization check from this component's directory:

```bash
python -m unittest discover -s code/tests -v
python code/scripts/build_notebook.py --check
```

The tests use synthetic records and mocked API responses. They check software behavior without paid requests and do not assess the historical accuracy of live model outputs. The notebook generator compares its embedded modules with `code/src/century_revision/`.

After an intentional source change, regenerate the notebook with `python code/scripts/build_notebook.py`. The Python package's internal version marker is separate from the dissertation repository's release/version DOI.

## Citation

When referring to this workflow, cite the dissertation code repository and identify the folder and section.

> Hakimi, Hamid Reza. *Code for: Monetary Equivalents in Premodern Islamic Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic History*. Folder `transaction_century_revision` (Section 2.3.3). [Source repository](https://github.com/hamidrh66/monetary-equivalents-islamic-history).

The repository concept DOI identifies its archive series. [Repository archive series](https://doi.org/10.5281/zenodo.18874976).

For a citation to an archived implementation, specify the release and version DOI of an archive containing this folder. Machine-readable component metadata and the preferred repository citation are provided in [CITATION.cff](CITATION.cff).

## License

The software is distributed under the MIT License. See the [root LICENSE](../LICENSE); a copy is included in [code/LICENSE](code/LICENSE) for the installable Python package.

The example texts are selected from the research corpus assembled for the dissertation. Their contents and use are described in the [examples README](examples/README.md).
