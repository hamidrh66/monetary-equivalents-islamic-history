#!/usr/bin/env python3
"""Generate a standalone notebook from the exact repository Python sources.

Run from any directory. --check verifies synchronization without writing files.
No API calls, dependencies, or credentials are required for generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "transaction_century_revision_colab.ipynb"
MODULES = (
    "__init__.py", "config.py", "prompts.py", "helpers.py", "locking.py",
    "workflow.py", "cli.py", "__main__.py",
)


def render_notebook() -> str:
    cells = []

    def cell(kind: str, ident: str, source: str) -> None:
        item = {
            "cell_type": kind, "id": ident, "metadata": {},
            "source": dedent(source).strip("\n").splitlines(keepends=True),
        }
        if item["source"] and not item["source"][-1].endswith("\n"):
            item["source"][-1] += "\n"
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", "introduction", """
    # Transaction Century Revision — Google Colab / Jupyter

    This notebook accompanies **Section 2.3.3** of Hamid Reza Hakimi's doctoral
    dissertation, *Monetary Equivalents in Premodern Islamic Historical and
    Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic Analysis into Economic
    History*, University of Hamburg.

    It uses the same source code, prompt, output schema, validation, and run
    safeguards as the Python package in this folder. The implementation cells
    contain the complete package sources and create a temporary local package.
    See the [component README](../README.md) for the input/output specification,
    evidence hierarchy, configuration, and audit files.

    Only `year_of_transaction_final_in_digits` values from **1 through 99** qualify,
    including valid numeric strings. Missing/invalid values and years above 99
    are not sent. `monetary_item_id` and other original fields are preserved.
    Original years are not overwritten: five separate revision fields are appended.

    **Safe defaults:** this notebook uses synthetic data, does not mount Drive,
    and skips every remote operation. Run the cells in order. A default run builds
    requests and writes a **partial** output because no model result has been
    requested. It makes no paid API calls. Installation and the first tokenizer
    use may download software/tokenizer files.

    For your corpus, change Settings, optionally mount Drive, then build and
    inspect requests before enabling Submit. API submission sends passages and
    headers to OpenAI and may incur charges; it also requires a typed confirmation.
    Do not run this notebook and another process against the same run directory.
    """)
    cell("markdown", "install-notes", """
    ## 1. Install dependencies

    Python 3.10+ is required. These are the same dependency ranges as the Python
    package. Preserve the installed versions with your research run. If a package
    upgrade requires a kernel restart, restart before proceeding.
    """)
    cell("code", "install", '%pip -q install "openai>=2.0,<3" "tiktoken>=0.8,<1"\n')
    cell("markdown", "settings-notes", """
    ## 2. Settings — edit this cell

    Start with the synthetic example. For real data:

    1. Set `USE_SYNTHETIC_EXAMPLE = False`.
    2. Set `MOUNT_GOOGLE_DRIVE = True` if using Drive in Colab.
    3. Set `SETTINGS["input_json"]` and `SETTINGS["work_root"]` to your own paths,
       for example `/content/drive/MyDrive/your_folder/input.json` and
       `/content/drive/MyDrive/transaction_century_revision_runs`.
    4. Use a new `run_id` for a different dataset/configuration. `max_objects=100`
       is a pilot; set it to `None` for all top-level records and use a new ID.

    Keep input and run directories unchanged during a run. For Colab runs that
    must survive a runtime reset, use Drive (or another durable mounted location)
    for **both** input and work root. Local `/content` files are temporary.
    After editing settings, rerun initialization before continuing.
    """)
    cell("code", "settings", """
    from pathlib import Path

    USE_SYNTHETIC_EXAMPLE = True
    MOUNT_GOOGLE_DRIVE = False
    GOOGLE_DRIVE_MOUNT = "/content/drive"
    COLAB_SECRET_NAME = "OPENAI_API_KEY"  # Secret name, never the key itself.

    SETTINGS = {
        "input_json": Path("data/input.json"),  # Ignored for the synthetic example.
        "work_root": Path("runs"),
        "run_id": "colab-demo-001",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "medium",
        "max_output_tokens": 12000,
        "max_items_per_request": 5,
        "max_estimated_input_tokens_per_request": 260000,
        "max_requests_per_batch_file": 40000,
        "max_batch_file_bytes": 199229440,
        "max_objects": 100,
        "batch_input_price_per_million": None,
        "batch_output_price_per_million": None,
        "estimated_output_tokens_per_item": 250,
        "your_batch_queue_limit_tokens": None,
        "write_indented_json": True,
    }
    """)
    cell("code", "drive", """
    if MOUNT_GOOGLE_DRIVE:
        import os
        from google.colab import drive

        if not os.path.ismount(GOOGLE_DRIVE_MOUNT):
            drive.mount(GOOGLE_DRIVE_MOUNT, force_remount=False)
        print("Drive is mounted.")
    else:
        print("Drive mounting skipped; using local/configured paths.")
    """)
    cell("markdown", "implementation-notes", """
    ## 3. Load the shared implementation

    Run the next cells unchanged. `%%writefile` writes each module to a fresh
    temporary package directory, so this notebook works on its own in Colab.
    Each source body is byte-for-byte identical to its `.py` counterpart in
    `src/century_revision/`.

    Maintainers: edit `src/century_revision/` and regenerate with
    `python scripts/build_notebook.py`; use `--check` to detect source drift.
    Restart the kernel after changing implementation cells to avoid stale imports.
    """)
    cell("code", "bootstrap", """
    import tempfile
    from pathlib import Path

    if "NOTEBOOK_RUNTIME_ROOT" not in globals() or not Path(NOTEBOOK_RUNTIME_ROOT).is_dir():
        NOTEBOOK_RUNTIME_ROOT = Path(tempfile.mkdtemp(prefix="century_revision_notebook_"))
    NOTEBOOK_PACKAGE_DIR = NOTEBOOK_RUNTIME_ROOT / "century_revision"
    NOTEBOOK_PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    """)
    for module in MODULES:
        source = (ROOT / "src" / "century_revision" / module).read_text(encoding="utf-8")
        # Do not dedent or normalize module bodies: preserve exact source bytes.
        cells.append({
            "cell_type": "code", "id": "source-" + module.replace("_", "-").replace(".", "-"),
            "metadata": {}, "execution_count": None, "outputs": [],
            "source": (f"%%writefile {{NOTEBOOK_PACKAGE_DIR}}/{module}\n" + source).splitlines(keepends=True),
        })
    cell("markdown", "initialize-notes", """
    ## 4. Initialize this run

    The embedded artificial example is a small software demonstration. The
    corpus examples for Section 2.3.3 belong in the component's `examples/` folder.
    To use `example_input.json` or another corpus file, set
    `USE_SYNTHETIC_EXAMPLE = False` and configure its path in Settings. The
    initialization checks that path without modifying the input file.

    An API client is created **only** when you enable a remote action. It uses
    `OPENAI_API_KEY` from the environment, or the named Colab secret, or a hidden
    prompt. Never paste a key into a code cell. A `.env` file is not loaded.
    """)
    example = (ROOT / "tests" / "fixtures" / "synthetic_input.json").read_text(encoding="utf-8")
    cell("code", "example-data", "import json\n\nSYNTHETIC_EXAMPLE = json.loads(" + repr(example) + ")\n")
    cell("code", "initialize", """
    import getpass
    import hashlib
    import importlib
    import os
    import sys

    engine_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(NOTEBOOK_PACKAGE_DIR.glob("*.py"))
    }
    loaded_package = sys.modules.get("century_revision")
    if loaded_package is not None:
        loaded_dir = Path(loaded_package.__file__).resolve().parent
        if loaded_dir != NOTEBOOK_PACKAGE_DIR.resolve() or globals().get("LOADED_ENGINE_HASHES") != engine_hashes:
            raise RuntimeError("Another or modified implementation is already loaded. Restart the runtime and run from the top.")
    if str(NOTEBOOK_RUNTIME_ROOT) not in sys.path:
        sys.path.insert(0, str(NOTEBOOK_RUNTIME_ROOT))
    importlib.invalidate_caches()

    from century_revision import __version__
    from century_revision.config import Config
    from century_revision.locking import run_lock
    from century_revision.workflow import Workflow

    LOADED_ENGINE_HASHES = engine_hashes
    effective_settings = dict(SETTINGS)
    if USE_SYNTHETIC_EXAMPLE:
        example_path = (Path.cwd() / "examples" / "synthetic_input.json").resolve()
        if example_path.exists():
            if json.loads(example_path.read_text(encoding="utf-8")) != SYNTHETIC_EXAMPLE:
                raise FileExistsError("Existing example file differs; it will not be overwritten. Choose a clean working directory.")
        else:
            example_path.parent.mkdir(parents=True, exist_ok=True)
            example_path.write_text(json.dumps(SYNTHETIC_EXAMPLE, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
        effective_settings["input_json"] = example_path
    config = Config(**effective_settings)
    if not config.input_json.is_file():
        raise FileNotFoundError(f"Input not found: {config.input_json}. Edit Settings and rerun initialization.")
    workflow = Workflow(config)
    initialized_settings = dict(SETTINGS)
    initialized_demo_mode = USE_SYNTHETIC_EXAMPLE
    api_client = None

    def check_settings():
        if SETTINGS != initialized_settings or USE_SYNTHETIC_EXAMPLE != initialized_demo_mode:
            raise RuntimeError("Settings changed. Rerun initialization before continuing; use a new run_id for a changed experiment.")

    def get_api_client():
        global api_client
        if api_client is None:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key and "google.colab" in sys.modules:
                from google.colab import userdata
                try:
                    api_key = userdata.get(COLAB_SECRET_NAME).strip()
                except Exception:
                    print("Colab secret unavailable. Use the hidden prompt or configure notebook access to the secret.")
            if not api_key:
                api_key = getpass.getpass("OpenAI API key (hidden; never saved): ").strip()
            if not api_key:
                raise ValueError("No API key supplied; remote operation cancelled.")
            from openai import OpenAI
            api_client = OpenAI(api_key=api_key, max_retries=0, timeout=120.0)
        return api_client

    print("Software version:", __version__)
    print("Input:", config.input_json)
    print("Run directory:", workflow.run_dir)
    print("Synthetic example:", USE_SYNTHETIC_EXAMPLE)
    print("Initialization complete. No API client has been created.")
    """)
    cell("markdown", "build-notes", """
    ## 5. Build requests — no model call

    Review the counts and files under `requests/` and `audit/`. The synthetic
    example has three items: one eligible short year and two `not_sent` items.
    Rebuilding with the same unchanged configuration resumes the saved run.
    """)
    cell("code", "build", """
    check_settings()
    with run_lock(config):
        manifest = workflow.build()
    print(json.dumps(manifest["totals"], ensure_ascii=False, indent=2))
    print("Manifest:", workflow.manifest_file)
    """)
    cell("markdown", "estimate-notes", """
    ## 6. Inspect the estimate

    Prices default to `None`, so no dollar estimate is reported until you set
    current prices **before building the run**. Token counts and optional costs
    are estimates, not spending limits; reasoning output and service conditions
    can affect actual charges.
    """)
    cell("code", "estimate", """
    check_settings()
    with run_lock(config):
        estimate = workflow.estimate()
    print(json.dumps(estimate, ensure_ascii=False, indent=2))
    """)
    cell("markdown", "submit-notes", """
    ## 7. Submit — optional, sends text and may incur API charges

    Run only after reviewing your pilot, request contents, and estimate. Set
    `SUBMIT_NOW = True`, run the cell, and type `SUBMIT` when prompted. This is the
    only action that creates model jobs. A key is requested only if needed.

    On a timeout, a job may already exist: do not bypass the saved submission
    state or create a new run to resubmit blindly. Use the recovery section.
    """)
    cell("code", "submit", """
    SUBMIT_NOW = False  # Change to True only when you intend to submit.

    if not SUBMIT_NOW:
        print("Submission skipped. No API client created and no requests sent.")
    else:
        try:
            check_settings()
            with run_lock(config):
                manifest = workflow.build()  # Validates immutable run identity.
                pending = [row for row in manifest["batches"] if not row.get("batch_id")]
                if not pending:
                    print("No unsubmitted Batch files.")
                elif input("Type SUBMIT to send the selected text and create billable Batch jobs: ").strip() != "SUBMIT":
                    print("Submission cancelled.")
                else:
                    manifest = workflow.submit(get_api_client())
                    print([(row.get("batch_id"), row.get("status")) for row in manifest["batches"]])
        finally:
            SUBMIT_NOW = False
    """)
    cell("markdown", "refresh-notes", """
    ## 8. Refresh existing jobs and download results

    Set `REFRESH_NOW = True` and rerun this cell later, until submitted jobs are
    terminal. This retrieves existing jobs; it does not create another Batch.
    """)
    cell("code", "refresh", """
    REFRESH_NOW = False

    if not REFRESH_NOW:
        print("Refresh skipped.")
    else:
        try:
            check_settings()
            with run_lock(config):
                manifest = workflow.build()
                if not any(row.get("batch_id") for row in manifest["batches"]):
                    print("No submitted batches to refresh.")
                else:
                    manifest = workflow.refresh(get_api_client())
                    print([(row.get("batch_id"), row.get("status")) for row in manifest["batches"]])
        finally:
            REFRESH_NOW = False
    """)
    cell("markdown", "merge-notes", """
    ## 9. Merge, validate, and audit — no model call

    This writes a new dataset, never the input. `updated_dataset_partial.json`
    may contain technical gaps. `updated_dataset.json` is written only when the
    configured processing scope is technically complete. A completed pilot is
    still only a pilot: records beyond `max_objects` remain unprocessed.

    `correct` means a proposed genuine first-century date; a numeric string is
    a proposed restored year; five literal `"null"` values represent unresolved
    output; noneligible years receive `"not_sent"` plus four `"null"` values.
    The audit distinguishes historical uncertainty from technical failure.
    """)
    cell("code", "merge", """
    check_settings()
    with run_lock(config):
        merge_summary = workflow.merge()
    print(json.dumps(merge_summary, ensure_ascii=False, indent=2))
    if not merge_summary["complete"]:
        print("PARTIAL ONLY: inspect technical_unresolved_items.csv and merge_errors.csv.")
    """)
    cell("code", "audit", """
    import csv
    from itertools import islice

    audit_path = workflow.audit_dir / "merge_audit.csv"
    if audit_path.exists():
        with audit_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in islice(csv.DictReader(handle), 5):
                print(json.dumps(row, ensure_ascii=False))
    else:
        print("No item audit rows available yet.")
    """)
    cell("markdown", "recover-notes", """
    ## 10. Optional recovery after an interrupted submission

    Only use this when you have verified an existing Batch ID in your account.
    The code verifies that its uploaded input file and endpoint match this run.
    It never creates a new Batch. Then use Refresh and Merge as usual.

    If no matching remote job exists, stop and investigate before altering the
    manifest. `audit/retry_requests.jsonl` is diagnostic, not an automatic retry
    queue. Do not edit or delete run state to bypass an ambiguous submission.
    A stale local lock after a crash must be inspected before removing it; use
    only one runtime per run, particularly on a mounted/synchronized Drive folder.
    """)
    cell("code", "recover", """
    RECOVER_NOW = False
    RECOVERY_BATCH_INDEX = 0  # Zero-based index in manifest["batches"].
    RECOVERY_BATCH_ID = ""   # Your actual existing Batch ID; never an invented ID.

    if not RECOVER_NOW:
        print("Recovery skipped.")
    else:
        try:
            check_settings()
            if not RECOVERY_BATCH_ID.strip():
                raise ValueError("Enter a verified existing Batch ID first.")
            with run_lock(config):
                manifest = workflow.attach_batch(get_api_client(), RECOVERY_BATCH_INDEX, RECOVERY_BATCH_ID.strip())
            print("Batch attached. Refresh and merge next.")
        finally:
            RECOVER_NOW = False
    """)
    cell("markdown", "publication", """
    ## Validation, run records, and citation

    Source-quotation checks establish that a span occurs in the supplied text
    or headings. Assessing its chronological relevance requires historical
    interpretation. Confidence records the model's own assessment and has no
    empirical calibration in this component.

    Retain the notebook/code version, input checksum, configuration,
    prompt/schema snapshots, raw responses, and audits with the run. A hosted
    model alias can produce different outputs across executions. This workflow
    supplies the passage and headings without web-search or retrieval tools.

    Cite the dissertation code repository and identify the
    `transaction_century_revision` folder (Section 2.3.3):

    > Hakimi, Hamid Reza. *Code for: Monetary Equivalents in Premodern Islamic
    > Historical and Biographical Texts (1–1000 AH / 600–1600 CE): Algorithmic
    > Analysis into Economic History*.
    > [Source repository](https://github.com/hamidrh66/monetary-equivalents-islamic-history).

    The preferred repository citation and component metadata are supplied in
    [CITATION.cff](../CITATION.cff). For an archived implementation, specify the
    release and version DOI of an archive containing this folder. The internal
    software version printed by the notebook identifies the Python implementation.
    Repository release metadata is recorded separately.
    """)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "colab": {"name": TARGET.name, "provenance": []},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the notebook needs regeneration")
    args = parser.parse_args()
    generated = render_notebook()
    if args.check:
        if not TARGET.is_file() or TARGET.read_text(encoding="utf-8") != generated:
            print("Notebook is missing or out of sync. Run python scripts/build_notebook.py")
            return 1
        print("Notebook is synchronized with the Python source.")
    else:
        TARGET.write_text(generated, encoding="utf-8")
        print(TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
