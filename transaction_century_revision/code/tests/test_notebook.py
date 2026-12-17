"""Offline checks for the standalone Colab notebook.

No Colab session, API key, IPython installation, or network access is required.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from century_revision.config import Config
from century_revision.locking import run_lock
from century_revision.workflow import Workflow

from test_workflow import fake_client, fixture


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "transaction_century_revision_colab.ipynb"


def read_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell_source(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def source_by_id(identifier):
    return next(cell_source(cell) for cell in read_notebook()["cells"] if cell["id"] == identifier)


def execute_cell(identifier, namespace, *, enable=None):
    source = source_by_id(identifier)
    if enable is not None:
        before = f"{enable} = False"
        if before not in source:
            raise AssertionError(f"Expected explicit default gate {before}")
        source = source.replace(before, f"{enable} = True", 1)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, f"<notebook:{identifier}>", "exec"), namespace)


class NotebookStructureTests(unittest.TestCase):
    def test_valid_notebook_has_unique_cells_and_no_saved_outputs(self):
        notebook = read_notebook()
        self.assertEqual(notebook["nbformat"], 4)
        identifiers = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertTrue(identifiers)
        for cell in notebook["cells"]:
            with self.subTest(cell=cell["id"]):
                self.assertIn(cell["cell_type"], {"code", "markdown"})
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])

    def test_embedded_modules_exactly_match_python_sources(self):
        embedded = {}
        for cell in read_notebook()["cells"]:
            source = cell_source(cell)
            if cell["cell_type"] != "code" or not source.startswith("%%writefile "):
                continue
            first, body = source.split("\n", 1)
            name = first.rsplit("/", 1)[-1]
            self.assertNotIn(name, embedded)
            embedded[name] = body
        files = {path.name: path for path in (ROOT / "src" / "century_revision").glob("*.py")}
        self.assertEqual(set(embedded), set(files))
        for name, path in files.items():
            with self.subTest(module=name):
                self.assertEqual(embedded[name], path.read_text(encoding="utf-8"))

    def test_python_code_cells_and_embedded_modules_compile(self):
        for cell in read_notebook()["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = cell_source(cell)
            if source.startswith("%%writefile "):
                source = source.split("\n", 1)[1]
            elif source.lstrip().startswith(("%", "!")):
                continue
            with self.subTest(cell=cell["id"]):
                ast.parse(source)

    def test_notebook_generator_reports_no_source_drift(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_notebook.py"), "--check"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class NotebookSafetyTests(unittest.TestCase):
    def test_defaults_use_synthetic_data_without_drive_mount(self):
        namespace = {}
        execute_cell("settings", namespace)
        self.assertTrue(namespace["USE_SYNTHETIC_EXAMPLE"])
        self.assertFalse(namespace["MOUNT_GOOGLE_DRIVE"])
        self.assertEqual(namespace["SETTINGS"]["model"], "gpt-5.6-luna")
        self.assertEqual(namespace["SETTINGS"]["max_objects"], 100)
        self.assertNotIn("api_key", namespace["SETTINGS"])
        self.assertIsNone(namespace["SETTINGS"]["batch_input_price_per_million"])

    def test_remote_cells_default_to_no_api_client_and_no_prompts(self):
        for identifier in ["submit", "refresh", "recover"]:
            with self.subTest(cell=identifier):
                get_client = Mock(side_effect=AssertionError("API client must not be created"))
                namespace = {"get_api_client": get_client}
                with patch("builtins.input", side_effect=AssertionError("No default prompt")):
                    execute_cell(identifier, namespace)
                get_client.assert_not_called()


class NotebookWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = fixture(("21", "349", "null"))
        path = root / "input.json"
        path.write_text(json.dumps(self.source, ensure_ascii=False), encoding="utf-8")
        self.config = Config(path, root / "runs", "notebook-test")
        self.workflow = Workflow(self.config)
        self.client = fake_client()
        self.get_client = Mock(return_value=self.client)
        self.namespace = {
            "config": self.config, "workflow": self.workflow, "json": json,
            "run_lock": run_lock, "check_settings": lambda: None,
            "get_api_client": self.get_client,
        }
        estimator = patch.object(Workflow, "estimate_request_tokens", return_value=100)
        estimator.start()
        self.addCleanup(estimator.stop)

    def test_submission_requires_typed_confirmation_even_when_enabled(self):
        execute_cell("build", self.namespace)
        with patch("builtins.input", return_value="cancel"):
            execute_cell("submit", self.namespace, enable="SUBMIT_NOW")
        self.get_client.assert_not_called()
        self.assertEqual(self.client.batches.create_count, 0)
        self.assertFalse(self.namespace["SUBMIT_NOW"])

    def test_notebook_stages_complete_fake_batch_lifecycle(self):
        before = self.config.input_json.read_bytes()
        execute_cell("build", self.namespace)
        self.assertEqual(self.namespace["manifest"]["totals"]["eligible_short_year_items"], 1)
        execute_cell("estimate", self.namespace)
        self.assertEqual(self.namespace["estimate"]["estimated_input_tokens"], 100)
        execute_cell("merge", self.namespace)
        self.assertFalse(self.namespace["merge_summary"]["complete"])
        with patch("builtins.input", return_value="SUBMIT"):
            execute_cell("submit", self.namespace, enable="SUBMIT_NOW")
        self.assertFalse(self.namespace["SUBMIT_NOW"])
        self.assertEqual(self.client.batches.create_count, 1)
        execute_cell("refresh", self.namespace, enable="REFRESH_NOW")
        self.assertFalse(self.namespace["REFRESH_NOW"])
        execute_cell("merge", self.namespace)
        self.assertTrue(self.namespace["merge_summary"]["complete"])
        self.assertEqual(self.config.input_json.read_bytes(), before)
        result = json.loads(self.workflow.final_output_json.read_text(encoding="utf-8"))
        items = result["synthetic-record"]["ann"]["monetary_info"]
        self.assertEqual([item["monetary_item_id"] for item in items],
                         ["synthetic-item-0", "synthetic-item-1", "synthetic-item-2"])
        field = "year_of_transaction_less_than_hundred_revised_in_digits"
        self.assertEqual([item[field] for item in items], ["121", "not_sent", "not_sent"])

    def test_repeated_submission_does_not_prompt_or_create_another_batch(self):
        execute_cell("build", self.namespace)
        with patch("builtins.input", return_value="SUBMIT"):
            execute_cell("submit", self.namespace, enable="SUBMIT_NOW")
        self.get_client.reset_mock()
        with patch("builtins.input", side_effect=AssertionError("No new job to confirm")):
            execute_cell("submit", self.namespace, enable="SUBMIT_NOW")
        self.get_client.assert_not_called()
        self.assertEqual(self.client.batches.create_count, 1)

    def test_refresh_without_submission_does_not_request_a_key(self):
        execute_cell("build", self.namespace)
        execute_cell("refresh", self.namespace, enable="REFRESH_NOW")
        self.get_client.assert_not_called()
        self.assertFalse(self.namespace["REFRESH_NOW"])


if __name__ == "__main__":
    unittest.main()
