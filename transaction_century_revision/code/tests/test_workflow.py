"""End-to-end regression tests using only synthetic JSON and a fake API.

The fake token estimator and fake client do not contact OpenAI or download a
tokenizer. These tests verify software behavior, not historical model accuracy.
"""
import copy
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from century_revision.config import Config
from century_revision.helpers import load_json
from century_revision.prompts import OUTPUT_FIELDS
from century_revision.workflow import Workflow


YEAR, EVIDENCE, QUOTE, CONFIDENCE, REASON = OUTPUT_FIELDS
TEXT = "دفع الرجل عشرة دراهم في سنة إحدى وعشرين ومائة."


def fixture(years=("21", "23", "349", "null", "invalid")):
    """Small artificial corpus; IDs and unrelated annotations must survive."""
    return {"synthetic-record": {
        "txt": TEXT,
        "head": {"h1": "مثال اختباري", "h2": "null", "page_tag": "PRIVATE_PAGE"},
        "private_annotation": "DO_NOT_SEND",
        "ann": {"monetary_info": [
            {"monetary_item_id": f"synthetic-item-{index}",
             "exact_phrase_in_text_Arabic": "دفع الرجل عشرة دراهم",
             "year_of_transaction_final_Arabic": "لفظ عربي وليس أرقاما",
             "year_of_transaction_final_in_digits": year,
             "unrelated": {"keep": ["UNCHANGED", index]}}
            for index, year in enumerate(years)
        ]},
    }}


def result_item(index, short_year):
    return {
        "monetary_index": index,
        YEAR: str(100 + int(short_year)),
        EVIDENCE: "explicit_text",
        QUOTE: TEXT,
        CONFIDENCE: 0.9,
        REASON: "Synthetic test response; no historical assertion is intended.",
    }


def response_line(request):
    payload = json.loads(request["body"]["input"])
    results = [result_item(item["monetary_index"], item["year_of_transaction_final_in_digits"])
               for item in payload["items"]]
    return {
        "custom_id": request["custom_id"],
        "response": {"status_code": 200, "body": {
            "id": "synthetic-response", "status": "completed",
            "model": "gpt-5.6-luna", "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps({"results": results}, ensure_ascii=False)}
                ]}
            ],
        }},
        "error": None,
    }


class FakeFiles:
    def __init__(self):
        self.contents = {}
        self.create_count = 0

    def create(self, *, file, purpose):
        if purpose != "batch":
            raise AssertionError("Only batch uploads are expected")
        self.create_count += 1
        file_id = f"file-input-{self.create_count}"
        self.contents[file_id] = file.read().decode("utf-8")
        return SimpleNamespace(id=file_id)

    def content(self, file_id):
        payload = self.contents[file_id].encode("utf-8")
        return SimpleNamespace(write_to_file=lambda path: Path(path).write_bytes(payload),
                               read=lambda: payload)


class FakeBatches:
    def __init__(self, files, *, transform=None, ambiguous_create=False):
        self.files = files
        self.transform = transform or (lambda rows: rows)
        self.ambiguous_create = ambiguous_create
        self.create_count = 0
        self.records = {}

    def create(self, *, input_file_id, endpoint, completion_window, metadata):
        self.create_count += 1
        assert endpoint == "/v1/responses"
        assert completion_window == "24h"
        batch_id = f"batch-synthetic-{self.create_count}"
        output_id = f"file-output-{self.create_count}"
        requests = [json.loads(line) for line in self.files.contents[input_file_id].splitlines() if line]
        rows = self.transform([response_line(request) for request in requests])
        self.files.contents[output_id] = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        record = SimpleNamespace(
            id=batch_id, input_file_id=input_file_id, endpoint=endpoint,
            status="completed", output_file_id=output_id, error_file_id=None,
            metadata=metadata, request_counts={"total": len(requests), "completed": len(requests), "failed": 0},
            usage=None,
        )
        self.records[batch_id] = record
        if self.ambiguous_create:
            raise TimeoutError("Synthetic timeout after remote acceptance")
        return record

    def retrieve(self, batch_id):
        return self.records[batch_id]


def fake_client(**kwargs):
    files = FakeFiles()
    return SimpleNamespace(files=files, batches=FakeBatches(files, **kwargs))


class ConfigTests(unittest.TestCase):
    def test_relative_paths_resolve_from_configuration_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.json"
            path.write_text(json.dumps({"input_json": "input.json", "work_root": "runs", "run_id": "test"}))
            config = Config.from_file(path)
            self.assertEqual(config.input_json, root / "input.json")
            self.assertEqual(config.work_root, root / "runs")
            self.assertEqual(config.model, "gpt-5.6-luna")

    def test_invalid_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {"input_json": root / "input.json", "work_root": root / "runs", "run_id": "test"}
            for changes in [
                {"run_id": "../escape"}, {"max_objects": 0}, {"max_objects": True},
                {"max_items_per_request": 0}, {"max_requests_per_batch_file": 50_001},
                {"max_batch_file_bytes": 200_000_001}, {"batch_input_price_per_million": -1},
                {"write_indented_json": "true"}, {"input_json": root / "runs" / "test" / "input.json"},
            ]:
                with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                    Config(**{**base, **changes})

    def test_unknown_config_key_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"input_json": "input.json", "work_root": "runs", "run_id": "test",
                                        "misspelled_setting": True}))
            with self.assertRaises(ValueError):
                Config.from_file(path)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = fixture()
        self.input_path = self.root / "input.json"
        self.write_input(self.source)
        self.config = Config(input_json=self.input_path, work_root=self.root / "runs", run_id="test")
        self.workflow = Workflow(self.config)
        # A constant isolates orchestration from tiktoken availability and network.
        estimator = patch.object(Workflow, "estimate_request_tokens", return_value=100)
        estimator.start()
        self.addCleanup(estimator.stop)

    def write_input(self, value):
        self.input_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def requests(self, manifest):
        return [json.loads(line) for batch in manifest["batches"]
                for line in Path(batch["request_file"]).read_text(encoding="utf-8").splitlines() if line]

    def execute(self, client=None):
        client = client or fake_client()
        self.workflow.build()
        self.workflow.submit(client)
        self.workflow.refresh(client)
        return self.workflow.merge(), client

    def test_build_filters_numeric_strings_and_sends_only_minimal_payload(self):
        manifest = self.workflow.build()
        self.assertEqual(manifest["totals"]["monetary_items"], 5)
        self.assertEqual(manifest["totals"]["eligible_short_year_items"], 2)
        self.assertEqual(manifest["totals"]["deterministic_not_sent_items"], 3)
        requests = self.requests(manifest)
        self.assertEqual(len(requests), 1)
        body = requests[0]["body"]
        self.assertNotIn("tools", body)
        self.assertFalse(body["store"])
        payload = json.loads(body["input"])
        self.assertEqual(set(payload), {"txt", "head", "items"})
        self.assertEqual(payload["head"], {"h1": "مثال اختباري"})
        for item in payload["items"]:
            self.assertEqual(set(item), {"monetary_index", "year_of_transaction_final_in_digits",
                                         "exact_phrase_in_text_Arabic"})
        self.assertEqual([item["year_of_transaction_final_in_digits"] for item in payload["items"]], ["21", "23"])
        self.assertNotIn("DO_NOT_SEND", body["input"])
        request_map = load_json(self.workflow.request_map_file)
        mapped = next(iter(request_map.values()))["items"]
        self.assertEqual([item["monetary_item_id"] for item in mapped], ["synthetic-item-0", "synthetic-item-1"])

    def test_end_to_end_preserves_source_ids_order_and_unrelated_values(self):
        before_bytes = self.input_path.read_bytes()
        summary, client = self.execute()
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 0)
        self.assertEqual(self.input_path.read_bytes(), before_bytes)
        output = load_json(self.workflow.final_output_json)
        original_items = self.source["synthetic-record"]["ann"]["monetary_info"]
        output_items = output["synthetic-record"]["ann"]["monetary_info"]
        for original, updated in zip(original_items, output_items):
            self.assertEqual({key: value for key, value in updated.items() if key not in OUTPUT_FIELDS}, original)
            self.assertEqual(list(updated)[-5:], OUTPUT_FIELDS)
        self.assertEqual([item[YEAR] for item in output_items], ["121", "123", "not_sent", "not_sent", "not_sent"])
        self.assertEqual(client.batches.create_count, 1)
        with (self.workflow.audit_dir / "merge_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
            audit = list(csv.DictReader(handle))
        self.assertEqual([row["monetary_item_id"] for row in audit],
                         [f"synthetic-item-{index}" for index in range(5)])

    def test_result_item_order_does_not_control_mapping(self):
        def transform(rows):
            part = rows[0]["response"]["body"]["output"][0]["content"][0]
            parsed = json.loads(part["text"])
            parsed["results"].reverse()
            part["text"] = json.dumps(parsed)
            return rows
        summary, _ = self.execute(fake_client(transform=transform))
        self.assertTrue(summary["complete"])
        items = load_json(self.workflow.final_output_json)["synthetic-record"]["ann"]["monetary_info"]
        self.assertEqual([item[YEAR] for item in items[:2]], ["121", "123"])

    def test_explicit_scholarly_null_is_complete_not_a_technical_failure(self):
        def transform(rows):
            part = rows[0]["response"]["body"]["output"][0]["content"][0]
            parsed = json.loads(part["text"])
            for item in parsed["results"]:
                item.update({field: "null" for field in OUTPUT_FIELDS})
            part["text"] = json.dumps(parsed)
            return rows
        summary, _ = self.execute(fake_client(transform=transform))
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 0)
        self.assertEqual(summary["scholarly_null_items"], 2)

    def test_pilot_preserves_unprocessed_objects(self):
        untouched = copy.deepcopy(self.source["synthetic-record"])
        self.source["outside-pilot"] = untouched
        self.write_input(self.source)
        self.workflow = Workflow(replace(self.config, max_objects=1))
        summary, _ = self.execute()
        self.assertTrue(summary["complete"])
        output = load_json(self.workflow.final_output_json)
        self.assertEqual(output["outside-pilot"], untouched)

    def test_grouping_and_batch_file_limits(self):
        self.workflow = Workflow(replace(self.config, max_items_per_request=1, max_requests_per_batch_file=1))
        manifest = self.workflow.build()
        self.assertEqual(len(manifest["batches"]), 2)
        self.assertEqual([record["request_count"] for record in manifest["batches"]], [1, 1])
        summary, client = self.execute()
        self.assertTrue(summary["complete"])
        self.assertEqual(client.batches.create_count, 2)

    def test_oversized_items_are_not_submitted_or_marked_scholarly_null(self):
        self.workflow = Workflow(replace(self.config, max_estimated_input_tokens_per_request=50))
        manifest = self.workflow.build()
        self.assertEqual(manifest["totals"]["oversized_items"], 2)
        self.assertEqual(manifest["batches"], [])
        summary = self.workflow.merge()
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 2)

    def test_duplicate_input_json_keys_are_rejected(self):
        self.input_path.write_text('{"duplicate": {}, "duplicate": {}}')
        with self.assertRaises(ValueError):
            self.workflow.build()

    def test_malformed_source_containers_fail_before_run_artifacts(self):
        malformed_values = [
            [], {"record": "not an object"}, {"record": None},
            {"record": {"ann": []}}, {"record": {"ann": None}},
            {"record": {"monetary_info": {}}},
            {"record": {"ann": {"monetary_info": "not a list"}}},
        ]
        for value in malformed_values:
            with self.subTest(value=value):
                self.write_input(value)
                with self.assertRaises(TypeError):
                    self.workflow.build()
                self.assertFalse(self.workflow.run_dir.exists())

    def test_absent_annotation_containers_are_allowed(self):
        data = {"empty": {}, "no-money": {"ann": {}}, "empty-money": {"monetary_info": []}}
        self.write_input(data)
        manifest = self.workflow.build()
        self.assertEqual(manifest["totals"]["monetary_items"], 0)
        self.assertEqual(manifest["batches"], [])
        self.assertTrue(self.workflow.merge()["complete"])
        self.assertEqual(load_json(self.workflow.final_output_json), data)

    def test_pilot_does_not_validate_or_modify_out_of_scope_malformed_record(self):
        self.source["outside-pilot"] = "malformed but outside selected pilot"
        self.write_input(self.source)
        self.workflow = Workflow(replace(self.config, max_objects=1))
        summary, _ = self.execute()
        self.assertTrue(summary["complete"])
        output = load_json(self.workflow.final_output_json)
        self.assertEqual(output["outside-pilot"], self.source["outside-pilot"])

    def test_compatible_build_and_submit_resume_without_duplicate_remote_calls(self):
        first = self.workflow.build()
        again = self.workflow.build()
        self.assertEqual(first["input_sha256"], again["input_sha256"])
        client = fake_client()
        self.workflow.submit(client)
        self.workflow.submit(client)
        self.assertEqual(client.files.create_count, 1)
        self.assertEqual(client.batches.create_count, 1)

    def test_missing_results_produce_partial_output_not_final(self):
        self.workflow.build()
        summary = self.workflow.merge()
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 2)
        self.assertTrue(self.workflow.partial_output_json.exists())
        self.assertFalse(self.workflow.final_output_json.exists())

    def test_zero_eligible_items_complete_without_submission(self):
        self.write_input(fixture(("349", "null", None, "")))
        manifest = self.workflow.build()
        self.assertEqual(manifest["batches"], [])
        summary = self.workflow.merge()
        self.assertTrue(summary["complete"])
        items = load_json(self.workflow.final_output_json)["synthetic-record"]["ann"]["monetary_info"]
        self.assertTrue(all(item[YEAR] == "not_sent" for item in items))

    def test_missing_locator_is_technical_not_scholarly_null(self):
        self.source["synthetic-record"]["ann"]["monetary_info"][0].pop("exact_phrase_in_text_Arabic")
        self.write_input(self.source)
        summary, _ = self.execute()
        self.assertFalse(summary["complete"])
        self.assertGreaterEqual(summary["technical_unresolved_items"], 1)
        self.assertFalse(self.workflow.final_output_json.exists())

    def test_input_change_blocks_resume_and_merge(self):
        self.workflow.build()
        self.source["synthetic-record"]["ann"]["monetary_info"][0]["monetary_item_id"] = "changed-id"
        self.write_input(self.source)
        with self.assertRaises(RuntimeError):
            self.workflow.build()
        with self.assertRaises(RuntimeError):
            self.workflow.merge()

    def test_config_change_requires_new_run(self):
        self.workflow.build()
        changed = Workflow(replace(self.config, max_items_per_request=1))
        with self.assertRaises(RuntimeError):
            changed.build()

    def test_prompt_change_requires_new_run(self):
        self.workflow.build()
        with patch("century_revision.workflow.SYSTEM_PROMPT", "Changed prompt"):
            with self.assertRaises(RuntimeError):
                self.workflow.build()

    def test_request_map_edit_blocks_merge(self):
        self.workflow.build()
        request_map = load_json(self.workflow.request_map_file)
        next(iter(request_map.values()))["items"][0]["short_year"] = 99
        self.workflow.request_map_file.write_text(json.dumps(request_map))
        with self.assertRaises(RuntimeError):
            self.workflow.merge()

    def test_request_file_edit_blocks_submission(self):
        manifest = self.workflow.build()
        path = Path(manifest["batches"][0]["request_file"])
        path.write_bytes(path.read_bytes() + b"\n")
        client = fake_client()
        with self.assertRaises(RuntimeError):
            self.workflow.submit(client)
        self.assertEqual(client.files.create_count, 0)
        self.assertEqual(client.batches.create_count, 0)

    def test_duplicate_custom_id_fails_closed(self):
        client = fake_client(transform=lambda rows: rows + copy.deepcopy(rows))
        summary, _ = self.execute(client)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 2)
        self.assertFalse(self.workflow.final_output_json.exists())

    def test_duplicate_item_index_fails_closed(self):
        def transform(rows):
            text = rows[0]["response"]["body"]["output"][0]["content"][0]
            parsed = json.loads(text["text"])
            parsed["results"].append(copy.deepcopy(parsed["results"][0]))
            text["text"] = json.dumps(parsed)
            return rows
        summary, _ = self.execute(fake_client(transform=transform))
        self.assertFalse(summary["complete"])
        self.assertGreater(summary["technical_unresolved_items"], 0)

    def test_unknown_custom_id_prevents_complete_output(self):
        def transform(rows):
            extra = copy.deepcopy(rows[0])
            extra["custom_id"] = "not-from-this-run"
            return rows + [extra]
        summary, _ = self.execute(fake_client(transform=transform))
        self.assertFalse(summary["complete"])
        self.assertFalse(self.workflow.final_output_json.exists())

    def test_malformed_top_level_result_fails_without_crashing(self):
        def transform(rows):
            rows[0]["response"]["body"]["output"][0]["content"][0]["text"] = "[]"
            return rows
        summary, _ = self.execute(fake_client(transform=transform))
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["technical_unresolved_items"], 2)

    def test_extra_fields_boolean_indices_and_missing_items_fail_closed(self):
        for case in ("extra_field", "boolean_index", "missing_item"):
            with self.subTest(case=case):
                self.workflow = Workflow(replace(self.config, run_id=case))
                def transform(rows):
                    part = rows[0]["response"]["body"]["output"][0]["content"][0]
                    parsed = json.loads(part["text"])
                    if case == "extra_field":
                        parsed["results"][0]["unrequested"] = "value"
                    elif case == "boolean_index":
                        parsed["results"][0]["monetary_index"] = False
                    else:
                        parsed["results"].pop()
                    part["text"] = json.dumps(parsed)
                    return rows
                summary, _ = self.execute(fake_client(transform=transform))
                self.assertFalse(summary["complete"])
                self.assertGreater(summary["technical_unresolved_items"], 0)

    def test_ambiguous_submission_cannot_be_automatically_repeated(self):
        self.workflow.build()
        client = fake_client(ambiguous_create=True)
        with self.assertRaises((TimeoutError, RuntimeError)):
            self.workflow.submit(client)
        manifest = load_json(self.workflow.manifest_file)
        self.assertEqual(manifest["batches"][0]["submission_state"], "creating")
        with self.assertRaises(RuntimeError):
            self.workflow.submit(client)
        self.assertEqual(client.batches.create_count, 1)
        self.workflow.attach_batch(client, 0, "batch-synthetic-1")
        self.workflow.submit(client)
        self.assertEqual(client.batches.create_count, 1)
        self.workflow.refresh(client)
        self.assertTrue(self.workflow.merge()["complete"])

    def test_attachment_rejects_a_different_input_file(self):
        self.workflow.build()
        client = fake_client(ambiguous_create=True)
        with self.assertRaises((TimeoutError, RuntimeError)):
            self.workflow.submit(client)
        client.batches.records["batch-synthetic-1"].input_file_id = "wrong-input"
        with self.assertRaises((ValueError, RuntimeError)):
            self.workflow.attach_batch(client, 0, "batch-synthetic-1")


if __name__ == "__main__":
    unittest.main()
