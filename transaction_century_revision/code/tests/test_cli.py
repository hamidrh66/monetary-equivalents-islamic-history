"""Command-line safety tests: never call a live API."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from century_revision import cli
from century_revision.config import Config
from century_revision.locking import run_lock


class CliTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(cli, "run_lock", side_effect=lambda _: contextlib.nullcontext())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_help_does_not_load_config_or_client(self):
        with patch.object(cli.Config, "from_file") as config, patch.object(cli, "make_client") as client:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as result:
                cli.main(["--help"])
            self.assertEqual(result.exception.code, 0)
            config.assert_not_called()
            client.assert_not_called()

    def test_submit_requires_explicit_confirmation(self):
        with patch.object(cli.Config, "from_file") as config, patch.object(cli, "make_client") as client:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                cli.main(["submit"])
            self.assertEqual(result.exception.code, 2)
            config.assert_not_called()
            client.assert_not_called()

    def test_local_stages_never_construct_api_client(self):
        for stage in ["build", "estimate", "merge"]:
            with self.subTest(stage=stage):
                workflow = MagicMock()
                getattr(workflow, stage).return_value = {"complete": True}
                with patch.object(cli.Config, "from_file"), patch.object(cli, "Workflow", return_value=workflow):
                    with patch.object(cli, "make_client") as client, contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(cli.main([stage]), 0)
                        getattr(workflow, stage).assert_called_once_with()
                        client.assert_not_called()

    def test_incomplete_merge_exit_code(self):
        workflow = MagicMock()
        workflow.merge.return_value = {"complete": False, "technical_unresolved_items": 1}
        with patch.object(cli.Config, "from_file"), patch.object(cli, "Workflow", return_value=workflow):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["merge"]), 2)

    def test_submit_passes_confirmed_client(self):
        workflow = MagicMock()
        workflow.submit.return_value = {}
        fake_client = object()
        with patch.object(cli.Config, "from_file"), patch.object(cli, "Workflow", return_value=workflow):
            with patch.object(cli, "make_client", return_value=fake_client), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["submit", "--yes"]), 0)
                workflow.submit.assert_called_once_with(fake_client)

    def test_recovery_requires_nonnegative_index(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            cli.main(["attach-batch", "--batch-index", "-1", "--batch-id", "batch_fake"])
        self.assertEqual(result.exception.code, 2)

    def test_missing_key_fails_without_importing_sdk(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                cli.make_client()

    def test_local_errors_have_failure_exit_code(self):
        with patch.object(cli.Config, "from_file", side_effect=ValueError("bad configuration")):
            with contextlib.redirect_stderr(io.StringIO()) as stream:
                self.assertEqual(cli.main(["build"]), 1)
            self.assertIn("bad configuration", stream.getvalue())


class LockTests(unittest.TestCase):
    def test_same_run_cannot_be_locked_twice_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(root / "input.json", root / "runs", "test")
            with self.assertRaisesRegex(ValueError, "simulated"):
                with run_lock(config):
                    with self.assertRaisesRegex(RuntimeError, "locked"):
                        with run_lock(config):
                            self.fail("Second lock was acquired")
                    raise ValueError("simulated")
            with run_lock(config):
                self.assertTrue((config.work_root / ".test.lock").is_file())
            self.assertFalse((config.work_root / ".test.lock").exists())


if __name__ == "__main__":
    unittest.main()
