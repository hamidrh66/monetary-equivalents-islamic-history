"""Explicit build → submit → refresh → merge stages for century revision.

The research prompt and matching/validation helpers are inherited from the
working Colab notebook. This publication port adds explicit configuration,
immutable-input checks, run provenance, and fail-closed result reconciliation.
No stage submits paid work except an explicit call to ``submit``.
"""
from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator

from .config import Config
from .helpers import (
    NULL_STRING, append_generated_fields, atomic_write_json,
    clean_head_for_llm, extract_response_output_text, get_monetary_list,
    not_sent_reason, not_sent_revision_result, parse_short_final_year,
    record_key, recover_transaction_locator, scalar_to_string_or_null,
    sdk_to_plain, sha256_file, sha256_text, unresolved_revision_result,
    utc_now_iso, validate_revision_result, write_csv_rows,
)
from .prompts import OUTPUT_FIELDS, PROMPT_VERSION, RESPONSE_FORMAT, SYSTEM_PROMPT

PACKAGE_VERSION = "1.0.0"
REQUEST_BUILDER_VERSION = "century_revision_github_v1"
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Nonstandard JSON number: {value}")


def strict_json_loads(value: str) -> Any:
    return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def _read_json(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _canonical_hash(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


class Workflow:
    """One run with fixed configuration; use one process per run at a time."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.run_dir = config.work_root / config.run_id
        self.requests_dir = self.run_dir / "requests"
        self.outputs_dir = self.run_dir / "outputs"
        self.error_files_dir = self.run_dir / "batch_error_files"
        self.audit_dir = self.run_dir / "audit"
        self.manifest_file = self.run_dir / "manifest.json"
        self.request_map_file = self.run_dir / "request_map.json"
        self.build_errors_file = self.audit_dir / "build_errors.json"
        self.oversized_file = self.audit_dir / "oversized_items.json"
        self.locator_repairs_file = self.audit_dir / "transaction_locator_repairs.csv"
        self.partial_output_json = self.run_dir / "updated_dataset_partial.json"
        self.final_output_json = self.run_dir / "updated_dataset.json"
        self._encoding: Any = None

    def _directories(self) -> None:
        for path in (self.run_dir, self.requests_dir, self.outputs_dir, self.error_files_dir, self.audit_dir):
            path.mkdir(parents=True, exist_ok=True)

    def iter_objects(self, data: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        for position, (object_id, obj) in enumerate(data.items()):
            if self.config.max_objects is not None and position >= self.config.max_objects:
                break
            if isinstance(obj, dict):
                yield object_id, obj

    @staticmethod
    def _source_hashes() -> dict[str, str]:
        root = Path(__file__).parent
        return {name: sha256_file(root / name) for name in (
            "__init__.py", "cli.py", "locking.py", "config.py", "workflow.py",
            "helpers.py", "prompts.py",
        )}

    def _identity(self) -> dict[str, Any]:
        if not self.config.input_json.is_file():
            raise FileNotFoundError(f"Input JSON not found: {self.config.input_json}")
        return {
            "run_id": self.config.run_id,
            "input_sha256": sha256_file(self.config.input_json),
            "prompt_sha256": sha256_text(SYSTEM_PROMPT),
            "response_format_sha256": _canonical_hash(RESPONSE_FORMAT),
            "prompt_version": PROMPT_VERSION,
            "request_builder_version": REQUEST_BUILDER_VERSION,
            "package_version": PACKAGE_VERSION,
            "source_sha256": self._source_hashes(),
            "config": self.config.to_dict(),
            "model": self.config.model,
            "reasoning_effort": self.config.reasoning_effort,
        }

    @staticmethod
    def _environment() -> dict[str, Any]:
        versions = {}
        for package in ("openai", "tiktoken"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not_installed"
        return {"python": sys.version, "platform": platform.platform(), "packages": versions}

    def _load_run(self) -> dict[str, Any]:
        if not self.manifest_file.is_file():
            raise FileNotFoundError("No run manifest. Run the build command first.")
        manifest = _read_json(self.manifest_file)
        mismatches = [key for key, expected in self._identity().items() if manifest.get(key) != expected]
        if mismatches:
            raise RuntimeError("Run input, source or configuration changed: " + ", ".join(mismatches) + ". Restore the original values or use a new run_id.")
        for stored_path, expected_hash in manifest.get("artifact_sha256", {}).items():
            path = Path(stored_path)
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise RuntimeError(f"Run artifact missing or changed: {path}")
        for record in manifest["batches"]:
            path = Path(record["request_file"])
            if not path.is_file() or sha256_file(path) != record["request_file_sha256"]:
                raise RuntimeError(f"Request file missing or changed: {path}")
        return manifest

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at"] = utc_now_iso()
        atomic_write_json(self.manifest_file, manifest)

    def estimate_request_tokens(self, request: dict[str, Any]) -> int:
        """Approximate serialized request tokens; first use may fetch tokenizer data.

        Token estimates are not billing totals or exact server-side token counts.
        Tests may replace this method with an offline deterministic estimator.
        """
        if self._encoding is None:
            import tiktoken
            try:
                self._encoding = tiktoken.encoding_for_model(self.config.model)
            except KeyError:
                self._encoding = tiktoken.get_encoding("o200k_base")
        serialized = json.dumps(request["body"], ensure_ascii=False, separators=(",", ":"))
        return len(self._encoding.encode(serialized, disallowed_special=()))

    def make_response_request(self, custom_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "custom_id": custom_id, "method": "POST", "url": "/v1/responses",
            "body": {
                "model": self.config.model, "instructions": SYSTEM_PROMPT,
                "input": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                "reasoning": {"effort": self.config.reasoning_effort},
                "text": {"format": RESPONSE_FORMAT},
                "max_output_tokens": self.config.max_output_tokens, "store": False,
            },
        }

    def _validate_source_structure(self, source: Any) -> None:
        """Reject malformed containers rather than silently declaring zero work."""
        if not isinstance(source, dict):
            raise TypeError("The top-level dataset must be a JSON object")
        for position, (object_id, obj) in enumerate(source.items()):
            if self.config.max_objects is not None and position >= self.config.max_objects:
                break
            if not isinstance(obj, dict):
                raise TypeError(f"Record {object_id!r} must be a JSON object")
            if "ann" in obj and not isinstance(obj["ann"], dict):
                raise TypeError(f"Record {object_id!r}: ann must be a JSON object when present")
            for container in (obj, obj.get("ann", {})):
                if "monetary_info" in container and not isinstance(container["monetary_info"], list):
                    raise TypeError(f"Record {object_id!r}: monetary_info must be a list when present")

    def build(self) -> dict[str, Any]:
        """Build local request files only; do not create an API client or batch."""
        if self.manifest_file.exists():
            return self._load_run()
        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise RuntimeError("Run directory is nonempty but has no manifest. Inspect it and choose a new run_id; files will not be overwritten.")
        identity = self._identity()
        source = _read_json(self.config.input_json)
        self._validate_source_structure(source)
        self._directories()
        errors: list[dict[str, Any]] = []
        repairs: list[dict[str, Any]] = []
        oversized: list[dict[str, Any]] = []
        request_map: dict[str, Any] = {}
        requests = []
        totals = {
            "source_objects": 0, "monetary_items": 0,
            "eligible_short_year_items": 0, "deterministic_not_sent_items": 0,
        }
        for object_id, obj in self.iter_objects(source):
            totals["source_objects"] += 1
            txt = obj.get("txt", "")
            if not isinstance(txt, str):
                txt = scalar_to_string_or_null(txt)
            if txt == NULL_STRING:
                txt = ""
            head = clean_head_for_llm(obj)
            pending = []
            items = get_monetary_list(obj)
            for index, mi in enumerate(items):
                totals["monetary_items"] += 1
                local = {"object_id": object_id, "monetary_index": index}
                if not isinstance(mi, dict):
                    errors.append({**local, "error": "monetary_info item is not an object"})
                    continue
                if "monetary_item_id" in mi:
                    local["monetary_item_id"] = mi["monetary_item_id"]
                short_year = parse_short_final_year(mi.get("year_of_transaction_final_in_digits"))
                if short_year is None:
                    totals["deterministic_not_sent_items"] += 1
                    continue
                totals["eligible_short_year_items"] += 1
                local["short_year"] = short_year
                phrase = scalar_to_string_or_null(mi.get("exact_phrase_in_text_Arabic"))
                if phrase == NULL_STRING:
                    errors.append({**local, "error": "missing exact_phrase_in_text_Arabic; eligible item not submitted"})
                    continue
                if phrase not in txt:
                    recovered, method = recover_transaction_locator(phrase, txt)
                    if recovered is None:
                        errors.append({**local, "error": "transaction phrase is not verbatim and could not be uniquely recovered"})
                        continue
                    repairs.append({**local, "repair_method": method, "original_exact_phrase_in_text_Arabic": phrase, "recovered_exact_phrase_in_text_Arabic": recovered})
                    phrase = recovered
                pending.append({"monetary_index": index, "year_of_transaction_final_in_digits": str(short_year), "exact_phrase_in_text_Arabic": phrase})

            size = self.config.max_items_per_request
            queue = [pending[i:i + size] for i in range(0, len(pending), size)]
            while queue:
                group = queue.pop(0)
                custom_id = f"req_{len(requests):08d}_{sha256_text(object_id)[:10]}"
                request = self.make_response_request(custom_id, {"head": head, "txt": txt, "items": group})
                token_count = self.estimate_request_tokens(request)
                if token_count > self.config.max_estimated_input_tokens_per_request:
                    if len(group) > 1:
                        split = len(group) // 2
                        queue[0:0] = [group[:split], group[split:]]
                        continue
                    item = group[0]
                    oversized.append({"object_id": object_id, "monetary_index": item["monetary_index"], "monetary_item_id": items[item["monetary_index"]].get("monetary_item_id"), "short_year": int(item["year_of_transaction_final_in_digits"]), "estimated_input_tokens": token_count, "limit": self.config.max_estimated_input_tokens_per_request})
                    continue
                requests.append(request)
                mapped_items = []
                for item in group:
                    mapped = {"monetary_index": item["monetary_index"], "short_year": int(item["year_of_transaction_final_in_digits"])}
                    original = items[item["monetary_index"]]
                    if "monetary_item_id" in original:
                        mapped["monetary_item_id"] = original["monetary_item_id"]
                    mapped_items.append(mapped)
                request_map[custom_id] = {"object_id": object_id, "items": mapped_items, "estimated_input_tokens": token_count, "text_sha256": sha256_text(txt), "head_sha256": _canonical_hash(head)}

        batches = []
        lines: list[bytes] = []
        custom_ids: list[str] = []
        byte_count = 0

        def flush() -> None:
            nonlocal lines, custom_ids, byte_count
            if not lines:
                return
            path = self.requests_dir / f"batch_requests_{len(batches):04d}.jsonl"
            path.write_bytes(b"".join(lines))
            batches.append({"request_file": str(path), "request_file_sha256": sha256_file(path), "request_count": len(lines), "request_bytes": byte_count, "custom_ids": custom_ids, "input_file_id": None, "batch_id": None, "status": "not_submitted", "submission_state": "not_submitted", "output_file_id": None, "error_file_id": None, "output_path": None, "error_path": None, "request_counts": None, "usage": None, "submitted_at": None, "last_checked_at": None})
            lines, custom_ids, byte_count = [], [], 0

        for request in requests:
            encoded = (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            if len(encoded) > self.config.max_batch_file_bytes:
                raise RuntimeError("A single request exceeds max_batch_file_bytes; choose a new run_id with suitable limits")
            if lines and (len(lines) >= self.config.max_requests_per_batch_file or byte_count + len(encoded) > self.config.max_batch_file_bytes):
                flush()
            lines.append(encoded)
            custom_ids.append(request["custom_id"])
            byte_count += len(encoded)
        flush()

        totals.update({"llm_requests": len(requests), "llm_items": sum(len(meta["items"]) for meta in request_map.values()), "oversized_items": len(oversized), "build_errors": len(errors), "transaction_locator_repairs": len(repairs), "estimated_input_tokens": sum(meta["estimated_input_tokens"] for meta in request_map.values())})
        atomic_write_json(self.request_map_file, request_map)
        atomic_write_json(self.build_errors_file, errors)
        atomic_write_json(self.oversized_file, oversized)
        write_csv_rows(self.audit_dir / "build_errors.csv", errors)
        write_csv_rows(self.locator_repairs_file, repairs)
        atomic_write_json(self.run_dir / "config.snapshot.json", self.config.to_dict())
        atomic_write_json(self.run_dir / "response_format.snapshot.json", RESPONSE_FORMAT)
        (self.run_dir / "system_prompt.snapshot.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
        tracked = [self.request_map_file, self.build_errors_file, self.oversized_file, self.run_dir / "config.snapshot.json", self.run_dir / "response_format.snapshot.json", self.run_dir / "system_prompt.snapshot.txt"]
        manifest = {**identity, "created_at": utc_now_iso(), "environment": self._environment(), "input_json": str(self.config.input_json), "request_map_file": str(self.request_map_file), "artifact_sha256": {str(path): sha256_file(path) for path in tracked}, "batches": batches, "totals": totals}
        self._save_manifest(manifest)
        return manifest

    def estimate(self) -> dict[str, Any]:
        manifest = self._load_run()
        input_tokens = manifest["totals"]["estimated_input_tokens"]
        output_tokens = manifest["totals"]["llm_items"] * self.config.estimated_output_tokens_per_item
        input_price = self.config.batch_input_price_per_million
        output_price = self.config.batch_output_price_per_million
        cost = None if input_price is None or output_price is None else (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        return {"estimated_input_tokens": input_tokens, "assumed_output_tokens": output_tokens, "estimated_cost_usd": cost, "batch_files": len(manifest["batches"]), "queue_limit_exceeded": self.config.your_batch_queue_limit_tokens is not None and input_tokens > self.config.your_batch_queue_limit_tokens, "warning": "Approximate only; output assumptions include no guaranteed reasoning-token allowance. Verify current prices, context tiers, and account limits before submission."}

    def submit(self, client: Any) -> dict[str, Any]:
        """Explicitly upload/submit batches; ambiguous creation is never retried.

        Construct the SDK client with max_retries=0. Only single-process access
        to a run is supported; use the CLI's run lock for concurrent protection.
        """
        manifest = self._load_run()
        for record in manifest["batches"]:
            if record.get("batch_id"):
                continue
            if record.get("submission_state") == "creating":
                raise RuntimeError("A previous batch creation may have succeeded remotely. Inspect the dashboard and use attach-batch; automatic resubmission is blocked.")
            if not record.get("input_file_id"):
                with Path(record["request_file"]).open("rb") as handle:
                    uploaded = client.files.create(file=handle, purpose="batch")
                record["input_file_id"] = uploaded.id
                record["submission_state"] = "uploaded"
                self._save_manifest(manifest)
            record["submission_state"] = "creating"
            record["submission_started_at"] = utc_now_iso()
            self._save_manifest(manifest)
            batch = client.batches.create(input_file_id=record["input_file_id"], endpoint="/v1/responses", completion_window="24h", metadata={"run_id": self.config.run_id[:64], "request_file": Path(record["request_file"]).name[:64], "prompt_version": PROMPT_VERSION[:64]})
            record.update({"batch_id": batch.id, "status": batch.status, "submission_state": "submitted", "submitted_at": utc_now_iso(), "last_checked_at": utc_now_iso()})
            self._save_manifest(manifest)
        return manifest

    def attach_batch(self, client: Any, batch_index: int, batch_id: str) -> dict[str, Any]:
        """Recover a batch ID after an interrupted creation without new paid work."""
        manifest = self._load_run()
        if type(batch_index) is not int or not 0 <= batch_index < len(manifest["batches"]):
            raise ValueError("batch_index is outside the manifest batch list")
        record = manifest["batches"][batch_index]
        if record.get("batch_id") and record["batch_id"] != batch_id:
            raise RuntimeError("This request file already has a different batch ID")
        if not record.get("input_file_id"):
            raise RuntimeError("No uploaded input file recorded; cannot verify attachment")
        batch = client.batches.retrieve(batch_id)
        if getattr(batch, "input_file_id", None) != record["input_file_id"] or getattr(batch, "endpoint", None) != "/v1/responses":
            raise RuntimeError("Remote batch input file or endpoint does not match this run")
        record.update({"batch_id": batch.id, "status": batch.status, "submission_state": "submitted", "attached_at": utc_now_iso()})
        self._save_manifest(manifest)
        return manifest

    @staticmethod
    def _download(client: Any, file_id: str, destination: Path) -> None:
        content = client.files.content(file_id)
        temp = destination.with_suffix(destination.suffix + ".tmp")
        if hasattr(content, "write_to_file"):
            content.write_to_file(temp)
        else:
            temp.write_bytes(content.read())
        temp.replace(destination)

    def refresh(self, client: Any) -> dict[str, Any]:
        manifest = self._load_run()
        for index, record in enumerate(manifest["batches"]):
            if not record.get("batch_id"):
                continue
            batch = client.batches.retrieve(record["batch_id"])
            record.update({"status": batch.status, "last_checked_at": utc_now_iso(), "request_counts": sdk_to_plain(getattr(batch, "request_counts", None)), "usage": sdk_to_plain(getattr(batch, "usage", None))})
            for kind, directory in (("output", self.outputs_dir), ("error", self.error_files_dir)):
                file_id = getattr(batch, f"{kind}_file_id", None)
                if not file_id:
                    continue
                path = directory / f"batch_{kind}_{index:04d}_{batch.id}.jsonl"
                if record.get(f"{kind}_file_id") == file_id and path.exists():
                    expected = record.get(f"{kind}_sha256")
                    if expected and sha256_file(path) != expected:
                        raise RuntimeError(f"Downloaded {kind} file changed: {path}")
                else:
                    self._download(client, file_id, path)
                record.update({f"{kind}_file_id": file_id, f"{kind}_path": str(path), f"{kind}_sha256": sha256_file(path)})
            self._save_manifest(manifest)
        return manifest

    def merge(self) -> dict[str, Any]:
        """Validate all returned IDs/fields and preserve every original input field.

        The partial file always reflects current validation. A complete file is
        produced only when every processed item is accounted for, every batch is
        terminal, and no technical/structural failure remains. A model's explicit
        all-null answer is a scholarly unresolved result, not a technical error.
        """
        manifest = self._load_run()
        request_map = _read_json(self.request_map_file)
        source = _read_json(self.config.input_json)
        working = deepcopy(source)
        errors: list[dict[str, Any]] = []
        responses: dict[str, list[tuple[dict[str, Any], str]]] = {}
        bad_requests: set[str] = set()

        def error(category: str, detail: Any, custom_id: str | None = None, **extra: Any) -> None:
            errors.append({"category": category, "custom_id": custom_id, "detail": str(detail), **extra})
            if custom_id in request_map:
                bad_requests.add(custom_id)

        for batch_record in manifest["batches"]:
            expected_ids = set(batch_record["custom_ids"])
            for kind in ("output", "error"):
                value = batch_record.get(f"{kind}_path")
                if not value:
                    continue
                path = Path(value)
                if not path.is_file():
                    error("missing_result_file", str(path))
                    bad_requests.update(expected_ids)
                    continue
                expected_hash = batch_record.get(f"{kind}_sha256")
                if expected_hash and sha256_file(path) != expected_hash:
                    error("result_file_hash_mismatch", str(path))
                    bad_requests.update(expected_ids)
                    continue
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if not line.strip():
                        continue
                    location = f"{path}:{number}"
                    try:
                        row = strict_json_loads(line)
                    except (ValueError, TypeError) as exc:
                        error("invalid_result_jsonl", exc, source_file=location)
                        bad_requests.update(expected_ids)
                        continue
                    if not isinstance(row, dict) or not isinstance(row.get("custom_id"), str):
                        error("missing_custom_id", row, source_file=location)
                        bad_requests.update(expected_ids)
                        continue
                    custom_id = row["custom_id"]
                    if custom_id not in expected_ids or custom_id not in request_map:
                        error("unknown_custom_id", custom_id, source_file=location)
                        bad_requests.update(expected_ids)
                        continue
                    if kind == "error":
                        error("batch_request_error", row, custom_id, source_file=location)
                    else:
                        responses.setdefault(custom_id, []).append((row, location))

        validated: dict[str, dict[str, Any]] = {}
        repair_map: dict[str, list[str]] = {}
        valid_requests: set[str] = set()
        item_to_request: dict[str, str] = {}
        for custom_id, meta in request_map.items():
            for expected in meta["items"]:
                item_to_request[record_key(meta["object_id"], expected["monetary_index"])] = custom_id
            matches = responses.get(custom_id, [])
            if len(matches) > 1:
                error("duplicate_custom_id", "Multiple output lines; none accepted", custom_id)
            if custom_id in bad_requests or len(matches) != 1:
                continue
            row, location = matches[0]
            obj = source[meta["object_id"]]
            txt = obj.get("txt", "")
            if not isinstance(txt, str):
                txt = scalar_to_string_or_null(txt)
            if txt == NULL_STRING:
                txt = ""
            head = clean_head_for_llm(obj)
            if sha256_text(txt) != meta["text_sha256"] or _canonical_hash(head) != meta["head_sha256"]:
                error("source_hash_mismatch", "Text or headers changed", custom_id)
                continue
            try:
                parsed = strict_json_loads(extract_response_output_text(row))
            except (ValueError, TypeError, RuntimeError, AttributeError) as exc:
                error("response_extraction_or_json_error", exc, custom_id, source_file=location)
                continue
            if not isinstance(parsed, dict) or set(parsed) != {"results"} or not isinstance(parsed["results"], list):
                error("invalid_top_level_schema", parsed, custom_id)
                continue
            returned: dict[int, dict[str, Any]] = {}
            for item in parsed["results"]:
                if not isinstance(item, dict) or set(item) != {"monetary_index", *OUTPUT_FIELDS}:
                    error("invalid_result_item_schema", item, custom_id)
                    continue
                index = item["monetary_index"]
                if type(index) is not int or index < 0:
                    error("invalid_monetary_index", index, custom_id)
                    continue
                if index in returned:
                    error("duplicate_monetary_index_in_response", index, custom_id)
                returned[index] = item
            expected_items = {item["monetary_index"]: item for item in meta["items"]}
            if set(returned) != set(expected_items):
                error("missing_or_unexpected_result_item", {"expected": sorted(expected_items), "returned": sorted(returned)}, custom_id)
            candidates: dict[str, dict[str, Any]] = {}
            candidate_repairs: dict[str, list[str]] = {}
            for index, expected in expected_items.items():
                if index not in returned:
                    continue
                result, problems, repairs = validate_revision_result(returned[index], short_year=expected["short_year"], txt=txt, head=head)
                if problems or result is None:
                    error("revision_validation_error", problems, custom_id, monetary_index=index)
                    continue
                key = record_key(meta["object_id"], index)
                candidates[key] = result
                candidate_repairs[key] = repairs
            if custom_id not in bad_requests:
                validated.update(candidates)
                repair_map.update(candidate_repairs)
                valid_requests.add(custom_id)

        build_errors = _read_json(self.build_errors_file)
        build_by_key = {record_key(row["object_id"], row["monetary_index"]): row["error"] for row in build_errors}
        oversized = _read_json(self.oversized_file)
        oversized_by_key = {record_key(row["object_id"], row["monetary_index"]): row for row in oversized}
        audit = []
        unresolved = []
        counts = {"not_sent_items": 0, "correct_items": 0, "revised_items": 0, "scholarly_null_items": 0}
        for object_id, obj in self.iter_objects(source):
            original_items = get_monetary_list(obj)
            working_items = get_monetary_list(working[object_id])
            for index, mi in enumerate(original_items):
                key = record_key(object_id, index)
                provenance = {"object_id": object_id, "monetary_index": index, "custom_id": item_to_request.get(key)}
                if not isinstance(mi, dict):
                    unresolved.append({**provenance, "reason": "monetary_info item is not an object"})
                    continue
                if "monetary_item_id" in mi:
                    provenance["monetary_item_id"] = mi["monetary_item_id"]
                raw_year = mi.get("year_of_transaction_final_in_digits")
                short_year = parse_short_final_year(raw_year)
                technical = False
                if short_year is None:
                    generated = not_sent_revision_result()
                    outcome = "not_sent"
                    counts["not_sent_items"] += 1
                elif key in validated:
                    generated = validated[key]
                    value = generated[OUTPUT_FIELDS[0]]
                    outcome = "correct" if value == "correct" else "null" if value == "null" else "revised"
                    counts[{"correct": "correct_items", "null": "scholarly_null_items", "revised": "revised_items"}[outcome]] += 1
                else:
                    generated = unresolved_revision_result()
                    outcome = "technical_unresolved"
                    technical = True
                    reason = build_by_key.get(key) or ("Request exceeded configured token limit" if key in oversized_by_key else "No validated model result")
                    unresolved.append({**provenance, "short_year": short_year, "reason": reason})
                working_items[index] = append_generated_fields(mi, generated)
                audit.append({**provenance, "original_year_of_transaction_final_in_digits": scalar_to_string_or_null(raw_year), "parsed_short_year": short_year, "eligibility": "eligible" if short_year is not None else not_sent_reason(raw_year), "outcome": outcome, "build_error_reason": build_by_key.get(key, ""), "oversized": key in oversized_by_key, "validator_repairs": " | ".join(repair_map.get(key, [])), "technical_unresolved": technical, **generated})

        indent = 2 if self.config.write_indented_json else None
        atomic_write_json(self.partial_output_json, working, indent=indent)
        write_csv_rows(self.audit_dir / "merge_audit.csv", audit)
        write_csv_rows(self.audit_dir / "merge_errors.csv", errors)
        write_csv_rows(self.audit_dir / "technical_unresolved_items.csv", unresolved)
        unresolved_ids = {row["custom_id"] for row in unresolved if row.get("custom_id")}
        retry_lines = []
        for record in manifest["batches"]:
            for line in Path(record["request_file"]).read_text(encoding="utf-8").splitlines():
                request = strict_json_loads(line)
                if request["custom_id"] in unresolved_ids:
                    retry_lines.append(line)
        (self.audit_dir / "retry_requests.jsonl").write_text("".join(line + "\n" for line in retry_lines), encoding="utf-8")
        all_terminal = all(record.get("status") in TERMINAL_BATCH_STATUSES for record in manifest["batches"])
        complete = not unresolved and not errors and all_terminal
        if complete:
            atomic_write_json(self.final_output_json, working, indent=indent)
        elif self.final_output_json.exists():
            stale = self.run_dir / ("updated_dataset_previous_" + utc_now_iso().replace(":", "-") + ".json")
            self.final_output_json.replace(stale)
        summary = {"complete": complete, **counts, "technical_unresolved_items": len(unresolved), "merge_error_rows": len(errors), "validated_complete_requests": len(valid_requests), "total_requests": len(request_map), "all_batches_terminal": all_terminal, "partial_output": str(self.partial_output_json), "final_output": str(self.final_output_json) if complete else None, "merged_at": utc_now_iso()}
        atomic_write_json(self.run_dir / "merge_summary.json", summary)
        return summary
