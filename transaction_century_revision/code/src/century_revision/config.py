"""Validated configuration with paths relative to the configuration file."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    input_json: Path
    work_root: Path
    run_id: str
    model: str = "gpt-5.6-luna"
    reasoning_effort: str = "medium"
    max_output_tokens: int = 12_000
    max_items_per_request: int = 5
    max_estimated_input_tokens_per_request: int = 260_000
    max_requests_per_batch_file: int = 40_000
    max_batch_file_bytes: int = 190 * 1024 * 1024
    max_objects: int | None = None
    batch_input_price_per_million: float | None = None
    batch_output_price_per_million: float | None = None
    estimated_output_tokens_per_item: int = 250
    your_batch_queue_limit_tokens: int | None = None
    write_indented_json: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_json", Path(self.input_json).expanduser().resolve())
        object.__setattr__(self, "work_root", Path(self.work_root).expanduser().resolve())
        if not isinstance(self.run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.run_id):
            raise ValueError("run_id must be 1–80 letters, digits, dots, underscores or hyphens, starting with a letter/digit")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty string")
        if self.reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning_effort")
        for name in (
            "max_output_tokens", "max_items_per_request",
            "max_estimated_input_tokens_per_request", "max_requests_per_batch_file",
            "max_batch_file_bytes", "estimated_output_tokens_per_item",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_objects", "your_batch_queue_limit_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be null or a positive integer")
        for name in ("batch_input_price_per_million", "batch_output_price_per_million"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be null or a finite nonnegative number")
        if type(self.write_indented_json) is not bool:
            raise ValueError("write_indented_json must be true or false")
        if self.max_requests_per_batch_file > 50_000:
            raise ValueError("max_requests_per_batch_file must not exceed 50,000")
        if self.max_batch_file_bytes > 200_000_000:
            raise ValueError("max_batch_file_bytes must not exceed 200,000,000")
        run_dir = self.work_root / self.run_id
        if self.input_json.is_relative_to(run_dir):
            raise ValueError("Keep input_json outside this run directory to protect source data")

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        path = Path(path).expanduser().resolve()
        with path.open(encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise TypeError("Configuration must be a JSON object")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        for name in ("input_json", "work_root"):
            value = values.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty path string")
            candidate = Path(value).expanduser()
            values[name] = candidate if candidate.is_absolute() else path.parent / candidate
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["input_json"] = str(self.input_json)
        result["work_root"] = str(self.work_root)
        return result
