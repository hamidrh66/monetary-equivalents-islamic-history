# OpenAI Batch extraction of time and place from classical Arabic monetary data
#
# Standalone Python / GitHub release. This script processes a fresh JSON corpus
# from the beginning. The extraction prompt, schema, batching logic, validation
# rules, repair logic, and output behavior are unchanged from the working
# research version.
#
# It does not send `topo`, `other_years_Arabic`, or `other_years_in_digits` to
# the model. Existing main year/place values are copied locally, and all
# monetary_info items and unrelated fields are preserved.
#
# Install dependencies:
#   python -m pip install -U openai tiktoken pandas
#
# Set the API key in the environment before running:
#   macOS/Linux:      export OPENAI_API_KEY="your_api_key_here"
#   Windows PowerShell: $env:OPENAI_API_KEY="your_api_key_here"
#
# Do not hard-code or commit an API key to GitHub.


from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
import tiktoken
from openai import OpenAI

# =============================================================================
# CONFIGURATION: EDIT THESE VALUES
# =============================================================================

# Standalone/GitHub defaults. Edit these paths for your corpus.
# Relative paths are resolved from the directory in which you run the script.
INPUT_JSON = Path("data/input_corpus.json")
WORK_ROOT = Path("runs")

# Use a new, descriptive ID for every genuinely new run. Reuse the same ID only
# to resume the same run after a disconnect.
RUN_ID = "time_place_run_001"

# A pinned snapshot makes dissertation results reproducible.
MODEL = "gpt-5-mini-2025-08-07"
REASONING_EFFORT = "medium"

# Increased after the previous corpus showed some grouped responses ending with
# incomplete_details.reason == "max_output_tokens".
MAX_OUTPUT_TOKENS = 12_000

# Group several monetary records from the same text in one request. Five items
# per request reduces output truncation and isolates validation failures while still
# avoiding repeated transmission of the full text for every monetary_info item.
MAX_ITEMS_PER_REQUEST = 5

# Safety margin below the model's documented context limit.
MAX_ESTIMATED_INPUT_TOKENS_PER_REQUEST = 300_000

# OpenAI Batch files currently allow up to 50,000 requests and 200 MB. These
# lower values leave a safety margin.
MAX_REQUESTS_PER_BATCH_FILE = 40_000
MAX_BATCH_FILE_BYTES = 190 * 1024 * 1024

# Optional pilot mode. Use a different RUN_ID when changing this value.
MAX_OBJECTS = None  # e.g. 100 for a pilot; None processes the complete input

# Cost-estimation settings. Verify current prices before a large submission.
STANDARD_INPUT_PRICE_PER_MILLION = 0.25
STANDARD_OUTPUT_PRICE_PER_MILLION = 2.00
BATCH_DISCOUNT_FACTOR = 0.50
ESTIMATED_OUTPUT_TOKENS_PER_ITEM = 300

# Optional: enter the batch queue token limit for your API usage tier to receive
# a warning before submission. Leave None if unknown.
YOUR_BATCH_QUEUE_LIMIT_TOKENS = None

# Output behavior
WRITE_INDENTED_JSON = True

# =============================================================================
# DERIVED PATHS — normally do not edit
# =============================================================================

RUN_DIR = WORK_ROOT / RUN_ID
REQUESTS_DIR = RUN_DIR / "requests"
OUTPUTS_DIR = RUN_DIR / "outputs"
ERROR_FILES_DIR = RUN_DIR / "batch_error_files"
AUDIT_DIR = RUN_DIR / "audit"

MANIFEST_FILE = RUN_DIR / "manifest.json"
REQUEST_MAP_FILE = RUN_DIR / "request_map.json"
LOCAL_RESULTS_FILE = RUN_DIR / "local_results.json"
OVERSIZED_FILE = AUDIT_DIR / "oversized_items.json"
BUILD_ERRORS_FILE = AUDIT_DIR / "build_errors.csv"

PARTIAL_OUTPUT_JSON = RUN_DIR / "updated_dataset_partial.json"
FINAL_OUTPUT_JSON = RUN_DIR / "updated_dataset.json"
AUDIT_CSV = AUDIT_DIR / "merge_audit.csv"
MERGE_ERRORS_CSV = AUDIT_DIR / "merge_errors.csv"
UNRESOLVED_CSV = AUDIT_DIR / "unresolved_dimensions.csv"
MANUAL_REVIEW_CSV = AUDIT_DIR / "manual_review.csv"
RETRY_REQUESTS_JSONL = AUDIT_DIR / "retry_requests.jsonl"


# Create run folders.
for directory in [
    RUN_DIR,
    REQUESTS_DIR,
    OUTPUTS_DIR,
    ERROR_FILES_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

print("Run directory:", RUN_DIR)

# Initialize the OpenAI client from the environment.
# Never hard-code an API key in a public repository.
api_key = os.environ.get("OPENAI_API_KEY")

if not api_key:
    raise RuntimeError(
        "No API key found. Set the OPENAI_API_KEY environment variable before running this script."
    )

client = OpenAI(api_key=api_key)
print("OpenAI client initialized.")


# =============================================================================
# PROMPT AND STRICT OUTPUT SCHEMA
# =============================================================================

PROMPT_VERSION = "time_place_grouped_headers_new_corpus_improved_v1_2026-08-07"

SYSTEM_PROMPT = r"""
You are a highly precise classical Arabic text-analysis system.

You receive one JSON object containing:
- "head": the hierarchy of textual section headers that governs txt. It contains
  only keys such as h1, h2, h3, and so on; page_tag and other metadata are not
  included;
- "txt": the complete Arabic text;
- "items": monetary references from that same text.

Each item contains:
- "monetary_index": its index in the source monetary_info list;
- "need_year": whether an approximate year must be extracted;
- "need_place": whether an approximate place must be extracted;
- "monetary_info": contextual information for locating the relevant monetary event.

Important input restrictions:
- No topo/gazetteer list is provided. Determine place only from head and txt.
- The fields other_years_Arabic and other_years_in_digits are not provided.
  Determine dates only from head and txt.
- Existing exact main year/place fields are handled by the calling program and
  are not provided to you for extraction.
- Use monetary_info only to identify and understand the relevant monetary event.
- Use no external historical or geographical knowledge. Never guess.

Header interpretation:
- h1 is the broadest section header. h2 is nested under h1, h3 under h2, and so
  on. A higher-numbered applicable header is normally more specific.
- A header may provide the date or place governing the monetary event even when
  txt does not repeat that information.
- Use a header only when it genuinely applies to the passage and monetary event.
  A letter heading, person name, chapter label, or other unrelated heading is
  not date/place evidence merely because it contains a name or place-like word.
- Explicit transaction evidence in txt takes priority over a broad or general
  header. A specific applicable header takes priority over indirect life-period
  or lifetime-proxy evidence in txt.
- Compatible information is not a conflict: for example, a precise date in txt
  may refine a broader period in a header.

Conflict and manual-review rule, applied independently to year and place:
- If head and txt clearly provide incompatible candidates, both candidates could
  plausibly govern the monetary event, and neither source can confidently be
  connected more strongly to that event, do not choose between them.
- In that case return the literal string "null" for the affected value(s) and
  evidence quotation, set the affected evidence type to "conflict_review", set
  the affected review_required field to true, and give a concise review_reason
  describing the conflicting header and text evidence.
- Do not flag a conflict when one candidate is clearly attached to another event,
  person, or narrative period, or when one candidate is clearly more specific
  and applicable to the transaction.

Return exactly one result for every input item, preserving monetary_index.

Your tasks are:

======================================================================
A. DETERMINE THE APPROXIMATE YEAR OF TRANSACTION
======================================================================

When need_year is true, use this priority:

1. direct_event
   Txt explicitly links the monetary event to a dated event, dated context, or
   dated narrative moment. Examples include:
       – the monetary event is described immediately before or after
         a dated event;
       – the text clearly states or implies that the monetary event
         occurred in the same period as a dated action or situation.

2. header
   No clearer direct-event year in txt exists, but an applicable header supplies
   the date governing the passage and monetary event.

3. life_period
   No direct-event or applicable-header date exists, but txt explicitly places
   the monetary event in a dated period of an involved person's life or activity,
   such as a dated appointment, dismissal, journey, residence, office,
   achievement, or other activity clearly connected to the event.

4. lifetime_proxy
   As a last resort only, txt gives a year proving that an involved person was
   alive, such as a birth year, death year, or other dated life event. Use this
   only when no better evidence exists.

5. none
   No justified year can be extracted and there is no unresolved conflict.

Rules:
- Never choose a year merely because it occurs in head or txt.
- Within the same evidence class, prefer the date most specifically connected
  to the monetary event. If a date range or several dates are mentioned and
  none is more directly connected to the event, use the last (latest) date.
- If a year is given without its century (e.g., 92 instead of 592), restore the
  omitted century when it can be determined confidently from the text or header.
- Copy year_of_transaction_approximate_Arabic verbatim from the source in which
  it occurs: the applicable header when evidence type is header, otherwise txt.
- Return the corresponding Hijri year as ASCII digits in
  year_of_transaction_approximate_in_digits.
- In the digit field, return only the final selected Hijri year as 1-4 ASCII
  digits, with no words, labels, suffixes, ranges, slashes, or Arabic-Indic
  digits.
- year_evidence_quote must be an exact, contiguous quotation from the applicable
  header when evidence type is header, otherwise from txt.
- For a normal extracted value, set year_review_required to false and
  year_review_reason to "null".
- If evidence type is none, both year values and the quotation must be "null",
  year_review_required must be false, and year_review_reason must be "null".
- If evidence type is conflict_review, both year values and the quotation must be
  "null", year_review_required must be true, and year_review_reason must explain
  the conflict.

When need_year is false:
- set both year values, year_evidence_quote, and year_review_reason to "null";
- set year_evidence_type to "not_requested";
- set year_review_required to false.

======================================================================
B. DETERMINE THE APPROXIMATE LOCATION OF TRANSACTION
======================================================================

When need_place is true, use this priority:

1. direct_event
   Txt explicitly states or strongly establishes that the monetary event took
   place in that city, region, or country. Examples:
       – the monetary act is narrated while the payer or payee is
         performing actions in a specific city;
       – the monetary event follows or precedes another action clearly
         located in that place.

2. header
   No clearer direct-event place in txt exists, but an applicable header supplies
   the place governing the passage and monetary event.

3. life_period
   No direct-event or applicable-header place exists, but txt explicitly places
   an involved person in that location during the period or activity to which the
   monetary event belongs, such as residence, travel, office, authority, or work.

4. lifetime_proxy
   As a last resort only, txt explicitly ties an involved person to a primary
   residence or major sphere of activity in that place even though the event is
   not directly located there. A geographical nisba by itself is not enough.

5. none
   No justified place can be extracted and there is no unresolved conflict.

Rules:
- Use only locations stated in head or txt; do not normalize or modernize names.
- Copy place_of_transaction_approximate_Arabic verbatim from the source in which
  it occurs: the applicable header when evidence type is header, otherwise txt.
- place_evidence_quote must be an exact, contiguous quotation from the applicable
  header when evidence type is header, otherwise from txt.
- Copy text-derived place values and quotations character-for-character from txt;
  if an exact contiguous substring cannot be returned, use none rather than
  paraphrasing or normalizing the wording.
- For a normal extracted value, set place_review_required to false and
  place_review_reason to "null".
- If evidence type is none, the place and quotation must be "null",
  place_review_required must be false, and place_review_reason must be "null".
- If evidence type is conflict_review, the place and quotation must be "null",
  place_review_required must be true, and place_review_reason must explain the
  conflict.

When need_place is false:
- set the place, place_evidence_quote, and place_review_reason to "null";
- set place_evidence_type to "not_requested";
- set place_review_required to false.

======================================================================
C. OUTPUT DISCIPLINE
======================================================================

- Follow the supplied JSON schema exactly.
- Produce one result per item and no additional results.
- Do not omit, duplicate, or change monetary_index.
- Use JSON booleans true/false only for review_required fields.
- All other output values are strings.
- Use the literal string "null", not a JSON null value, for missing strings.
""".strip()

RESULT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "monetary_index": {"type": "integer"},
        "year_of_transaction_approximate_Arabic": {"type": "string"},
        "year_of_transaction_approximate_in_digits": {"type": "string"},
        "year_evidence_type": {
            "type": "string",
            "enum": [
                "direct_event",
                "header",
                "life_period",
                "lifetime_proxy",
                "none",
                "conflict_review",
                "not_requested",
            ],
        },
        "year_evidence_quote": {"type": "string"},
        "year_review_required": {"type": "boolean"},
        "year_review_reason": {"type": "string"},
        "place_of_transaction_approximate_Arabic": {"type": "string"},
        "place_evidence_type": {
            "type": "string",
            "enum": [
                "direct_event",
                "header",
                "life_period",
                "lifetime_proxy",
                "none",
                "conflict_review",
                "not_requested",
            ],
        },
        "place_evidence_quote": {"type": "string"},
        "place_review_required": {"type": "boolean"},
        "place_review_reason": {"type": "string"},
    },
    "required": [
        "monetary_index",
        "year_of_transaction_approximate_Arabic",
        "year_of_transaction_approximate_in_digits",
        "year_evidence_type",
        "year_evidence_quote",
        "year_review_required",
        "year_review_reason",
        "place_of_transaction_approximate_Arabic",
        "place_evidence_type",
        "place_evidence_quote",
        "place_review_required",
        "place_review_reason",
    ],
    "additionalProperties": False,
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "name": "transaction_time_place_results",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": RESULT_ITEM_SCHEMA,
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    },
}

FIELDS_EXCLUDED_FROM_LLM = {
    # Explicitly excluded by methodological decision
    "topo",
    "other_years_Arabic",
    "other_years_in_digits",

    # Exact main fields are handled locally
    "year_of_transaction_Arabic",
    "year_of_transaction_in_digits",
    "location_of_transaction_Arabic",

    # Remove old/generated fields so that they cannot bias a rerun
    "year_of_transaction_approximate_Arabic",
    "year_of_transaction_approximate_in_digits",
    "year_evidence_type",
    "year_evidence_quote",
    "year_review_required",
    "year_review_reason",
    "place_of_transaction_approximate_Arabic",
    "place_evidence_type",
    "place_evidence_quote",
    "place_review_required",
    "place_review_reason",
}

FINAL_GENERATED_FIELDS = {
    "year_of_transaction_approximate_Arabic",
    "year_of_transaction_approximate_in_digits",
    "year_evidence_type",
    "year_evidence_quote",
    "year_review_required",
    "year_review_reason",
    "place_of_transaction_approximate_Arabic",
    "place_evidence_type",
    "place_evidence_quote",
    "place_review_required",
    "place_review_reason",
}

print("Prompt version:", PROMPT_VERSION)
print("Prompt SHA-256:", hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest())


# =============================================================================
# GENERAL HELPERS
# =============================================================================

NULL_STRING = "null"
DIGIT_YEAR_RE = re.compile(r"^[0-9]{1,4}$")
HEADER_KEY_RE = re.compile(r"^h([1-9][0-9]*)$")
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}

ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def append_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    # Always clear a stale report when a later rerun has no rows.
    if not rows:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() in {"null", "none", "nan"}
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def scalar_to_string_or_null(value: Any) -> str:
    if is_missing(value):
        return NULL_STRING
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str):
        return value.strip()
    # Unexpected compound values are preserved visibly rather than discarded.
    return json.dumps(value, ensure_ascii=False)


def normalize_model_string(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"Expected a string, received {type(value).__name__}")
    stripped = value.strip()
    if stripped.lower() in {"null", "none", "nan", ""}:
        return NULL_STRING
    return stripped


def normalize_enum_string(value: Any) -> str:
    """Normalize schema enum values without treating the valid label 'none' as null."""
    if not isinstance(value, str):
        raise TypeError(f"Expected a string, received {type(value).__name__}")
    stripped = value.strip()
    return stripped if stripped else NULL_STRING


def normalize_model_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"Expected a boolean, received {type(value).__name__}")
    return value

def normalize_numeric_year(value: Any) -> tuple[str, list[str]]:
    """
    Apply only safe formatting repairs:
    - Arabic/Persian digits -> ASCII digits
    - remove a simple سنة/عام/AH/هـ wrapper
    - for a simple numeric range/list, keep the latest numeric year
    """
    raw = normalize_model_string(value)
    if raw == NULL_STRING:
        return NULL_STRING, []

    repairs: list[str] = []
    translated = raw.translate(ARABIC_DIGIT_TRANSLATION).strip()
    if translated != raw:
        repairs.append("converted Arabic/Persian digits to ASCII")

    # Strip only simple wrappers; do not extract a year from arbitrary prose.
    cleaned = translated.strip(' "\'')
    cleaned = re.sub(r"^\s*(?:سنة|عام)\s+", "", cleaned)
    cleaned = re.sub(r"\s*(?:هـ|ه|AH|A\.H\.)\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()

    if DIGIT_YEAR_RE.fullmatch(cleaned):
        if cleaned != raw:
            repairs.append("removed a simple year label or suffix")
        return cleaned, repairs

    # Accept only a string made entirely of 1-4 digit years and simple separators.
    simple_multi = re.fullmatch(
        r"[0-9]{1,4}(?:\s*(?:[-–—/;,،]|\b(?:إلى|الى|و)\b)\s*[0-9]{1,4})+",
        cleaned,
    )
    if simple_multi:
        numbers = [int(part) for part in re.findall(r"[0-9]{1,4}", cleaned)]
        selected = str(max(numbers))
        repairs.append("selected the latest year from a simple numeric range/list")
        return selected, repairs

    return translated, repairs




def clean_head_for_llm(obj: dict[str, Any]) -> dict[str, str]:
    """Return only meaningful hierarchical h1/h2/... headings, in level order."""
    raw_head = obj.get("head")
    if not isinstance(raw_head, dict):
        return {}

    numbered: list[tuple[int, str, str]] = []
    for key, value in raw_head.items():
        match = HEADER_KEY_RE.fullmatch(str(key))
        if not match or is_missing(value):
            continue
        text = scalar_to_string_or_null(value)
        if text == NULL_STRING:
            continue
        numbered.append((int(match.group(1)), str(key), text))

    numbered.sort(key=lambda row: row[0])
    return {key: text for _, key, text in numbered}


def header_text_values(head: dict[str, str]) -> list[str]:
    return [value for value in head.values() if isinstance(value, str) and value.strip()]


def clean_monetary_info_for_llm(mi: dict[str, Any]) -> dict[str, Any]:
    """Return a non-mutating copy without forbidden or previously generated fields."""
    return {
        key: deepcopy(value)
        for key, value in mi.items()
        if key not in FIELDS_EXCLUDED_FROM_LLM
    }


def iter_objects(data: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for position, (object_id, obj) in enumerate(data.items()):
        if MAX_OBJECTS is not None and position >= MAX_OBJECTS:
            break
        if not isinstance(obj, dict):
            continue
        yield object_id, obj


def get_monetary_list(obj: dict[str, Any]) -> list[dict[str, Any]]:
    ann = obj.get("ann")
    if not isinstance(ann, dict):
        return []
    mon_list = ann.get("monetary_info")
    return mon_list if isinstance(mon_list, list) else []


def flatten_strings(value: Any) -> list[str]:
    """Flatten strings for audit-only comparisons; never used to alter extraction."""
    found: list[str] = []
    if isinstance(value, str):
        if value.strip():
            found.append(value.strip())
    elif isinstance(value, dict):
        for child in value.values():
            found.extend(flatten_strings(child))
    elif isinstance(value, (list, tuple, set)):
        for child in value:
            found.extend(flatten_strings(child))
    elif value is not None:
        found.append(str(value))
    return found


def sdk_to_plain(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return value
    return str(value)


def get_tokenizer(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


ENCODING = get_tokenizer(MODEL)


def estimate_request_tokens(request: dict[str, Any]) -> int:
    # Encoding the complete request body is conservative and includes the prompt,
    # user payload, response schema, and parameter names.
    serialized = json.dumps(request["body"], ensure_ascii=False, separators=(",", ":"))
    return len(ENCODING.encode(serialized))


def make_response_request(custom_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": MODEL,
            "instructions": SYSTEM_PROMPT,
            "input": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            "reasoning": {"effort": REASONING_EFFORT},
            "text": {"format": RESPONSE_FORMAT},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False,
        },
    }


def make_local_dimension_result(
    *, value_arabic: Any, value_digits: Any | None = None, dimension: str
) -> dict[str, Any]:
    if dimension == "year":
        copied_arabic = scalar_to_string_or_null(value_arabic)
        copied_digits = scalar_to_string_or_null(value_digits)
        return {
            "year_of_transaction_approximate_Arabic": copied_arabic,
            "year_of_transaction_approximate_in_digits": copied_digits,
            "year_evidence_type": "copied_from_main",
            "year_evidence_quote": copied_arabic,
            "year_review_required": False,
            "year_review_reason": NULL_STRING,
        }
    if dimension == "place":
        copied_place = scalar_to_string_or_null(value_arabic)
        return {
            "place_of_transaction_approximate_Arabic": copied_place,
            "place_evidence_type": "copied_from_main",
            "place_evidence_quote": copied_place,
            "place_review_required": False,
            "place_review_reason": NULL_STRING,
        }
    raise ValueError(f"Unsupported dimension: {dimension}")


def empty_dimension_result(dimension: str) -> dict[str, Any]:
    if dimension == "year":
        return {
            "year_of_transaction_approximate_Arabic": NULL_STRING,
            "year_of_transaction_approximate_in_digits": NULL_STRING,
            "year_evidence_type": "none",
            "year_evidence_quote": NULL_STRING,
            "year_review_required": False,
            "year_review_reason": NULL_STRING,
        }
    if dimension == "place":
        return {
            "place_of_transaction_approximate_Arabic": NULL_STRING,
            "place_evidence_type": "none",
            "place_evidence_quote": NULL_STRING,
            "place_review_required": False,
            "place_review_reason": NULL_STRING,
        }
    raise ValueError(f"Unsupported dimension: {dimension}")


def record_key(object_id: str, monetary_index: int) -> str:
    return json.dumps([object_id, monetary_index], ensure_ascii=False, separators=(",", ":"))


# =============================================================================
# BUILD REQUESTS, LOCAL COPIES, REQUEST MAP, AND MANIFEST
# =============================================================================

if not INPUT_JSON.exists():
    raise FileNotFoundError(
        f"Input JSON not found: {INPUT_JSON}\n"
        "Edit INPUT_JSON in the configuration cell."
    )

input_hash = sha256_file(INPUT_JSON)
prompt_hash = sha256_text(SYSTEM_PROMPT)
format_hash = sha256_text(json.dumps(RESPONSE_FORMAT, sort_keys=True, ensure_ascii=False))

with INPUT_JSON.open("r", encoding="utf-8") as f:
    source_data = json.load(f)

if not isinstance(source_data, dict):
    raise TypeError("The top level of INPUT_JSON must be a JSON object/dictionary.")

identity = {
    "run_id": RUN_ID,
    "input_sha256": input_hash,
    "prompt_sha256": prompt_hash,
    "response_format_sha256": format_hash,
    "prompt_version": PROMPT_VERSION,
    "model": MODEL,
    "reasoning_effort": REASONING_EFFORT,
    "max_items_per_request": MAX_ITEMS_PER_REQUEST,
    "max_estimated_input_tokens_per_request": MAX_ESTIMATED_INPUT_TOKENS_PER_REQUEST,
    "max_objects": MAX_OBJECTS,
}

if MANIFEST_FILE.exists():
    manifest = load_json(MANIFEST_FILE)
    mismatches = {
        key: (manifest.get(key), expected)
        for key, expected in identity.items()
        if manifest.get(key) != expected
    }
    if mismatches:
        details = "\n".join(
            f"- {key}: manifest={old!r}, current={new!r}"
            for key, (old, new) in mismatches.items()
        )
        raise RuntimeError(
            "The existing RUN_ID belongs to a different input/prompt/configuration.\n"
            "Choose a new RUN_ID or restore the original settings.\n" + details
        )

    request_map = load_json(REQUEST_MAP_FILE)
    local_results_list = load_json(LOCAL_RESULTS_FILE)
    local_results = {
        record_key(row["object_id"], row["monetary_index"]): row
        for row in local_results_list
    }
    print("Existing compatible run loaded; request files were not rebuilt.")
    print("Requests:", manifest["totals"]["llm_requests"])
    print("Pending monetary items:", manifest["totals"]["llm_items"])
else:
    build_errors: list[dict[str, Any]] = []
    oversized_items: list[dict[str, Any]] = []
    local_results_list: list[dict[str, Any]] = []
    local_results: dict[str, dict[str, Any]] = {}
    request_map: dict[str, dict[str, Any]] = {}
    requests: list[dict[str, Any]] = []

    total_monetary_items = 0
    copied_years = 0
    copied_places = 0
    no_text_items = 0
    request_sequence = 0

    for object_id, obj in iter_objects(source_data):
        txt_raw = obj.get("txt", "")
        txt = txt_raw if isinstance(txt_raw, str) else scalar_to_string_or_null(txt_raw)
        if txt == NULL_STRING:
            txt = ""
        head = clean_head_for_llm(obj)

        mon_list = get_monetary_list(obj)
        pending_items: list[dict[str, Any]] = []

        for idx, mi in enumerate(mon_list):
            total_monetary_items += 1
            if not isinstance(mi, dict):
                build_errors.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "error": "monetary_info item is not an object",
                    "value_type": type(mi).__name__,
                })
                continue

            exact_year_ar = mi.get("year_of_transaction_Arabic")
            exact_year_digits = mi.get("year_of_transaction_in_digits")
            exact_place = mi.get("location_of_transaction_Arabic")

            need_year = is_missing(exact_year_ar)
            need_place = is_missing(exact_place)

            local_row: dict[str, Any] = {
                "object_id": object_id,
                "monetary_index": idx,
                "year": None,
                "place": None,
            }

            if not need_year:
                local_row["year"] = make_local_dimension_result(
                    value_arabic=exact_year_ar,
                    value_digits=exact_year_digits,
                    dimension="year",
                )
                copied_years += 1

            if not need_place:
                local_row["place"] = make_local_dimension_result(
                    value_arabic=exact_place,
                    dimension="place",
                )
                copied_places += 1

            # With neither text nor textual headers, missing dimensions cannot be
            # inferred. Resolve them locally as null/none.
            if not txt and not head:
                if need_year:
                    local_row["year"] = empty_dimension_result("year")
                if need_place:
                    local_row["place"] = empty_dimension_result("place")
                no_text_items += 1
                local_results_list.append(local_row)
                local_results[record_key(object_id, idx)] = local_row
                continue

            local_results_list.append(local_row)
            local_results[record_key(object_id, idx)] = local_row

            if need_year or need_place:
                pending_items.append({
                    "monetary_index": idx,
                    "need_year": need_year,
                    "need_place": need_place,
                    "monetary_info": clean_monetary_info_for_llm(mi),
                })

        # Greedy grouping with token-aware splitting. The full txt appears once
        # per group, not once per monetary item.
        queue: list[list[dict[str, Any]]] = [
            pending_items[i:i + MAX_ITEMS_PER_REQUEST]
            for i in range(0, len(pending_items), MAX_ITEMS_PER_REQUEST)
        ]

        while queue:
            group = queue.pop(0)
            if not group:
                continue

            digest = hashlib.sha256(object_id.encode("utf-8")).hexdigest()[:10]
            custom_id = f"req_{request_sequence:08d}_{digest}"
            payload = {"head": head, "txt": txt, "items": group}
            request = make_response_request(custom_id, payload)
            estimated_tokens = estimate_request_tokens(request)

            if estimated_tokens > MAX_ESTIMATED_INPUT_TOKENS_PER_REQUEST:
                if len(group) > 1:
                    midpoint = len(group) // 2
                    queue.insert(0, group[midpoint:])
                    queue.insert(0, group[:midpoint])
                    continue

                item = group[0]
                oversized_items.append({
                    "object_id": object_id,
                    "monetary_index": item["monetary_index"],
                    "estimated_input_tokens": estimated_tokens,
                    "limit": MAX_ESTIMATED_INPUT_TOKENS_PER_REQUEST,
                    "need_year": item["need_year"],
                    "need_place": item["need_place"],
                })
                continue

            request_sequence += 1
            requests.append(request)
            request_map[custom_id] = {
                "object_id": object_id,
                "monetary_indices": [item["monetary_index"] for item in group],
                "items": [
                    {
                        "monetary_index": item["monetary_index"],
                        "need_year": item["need_year"],
                        "need_place": item["need_place"],
                    }
                    for item in group
                ],
                "estimated_input_tokens": estimated_tokens,
                "text_sha256": sha256_text(txt),
                "head_sha256": sha256_text(
                    json.dumps(head, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                ),
            }

    # Write batch input files, respecting both request-count and byte limits.
    batch_records: list[dict[str, Any]] = []
    current_lines: list[bytes] = []
    current_request_ids: list[str] = []
    current_bytes = 0

    def flush_request_file(
        lines_to_write: list[bytes], request_ids_to_write: list[str]
    ) -> tuple[list[bytes], list[str], int]:
        if not lines_to_write:
            return [], [], 0
        file_index = len(batch_records)
        path = REQUESTS_DIR / f"batch_requests_{file_index:04d}.jsonl"
        with path.open("wb") as f:
            for encoded_line in lines_to_write:
                f.write(encoded_line)
        batch_records.append({
            "request_file": str(path),
            "request_file_sha256": sha256_file(path),
            "request_count": len(lines_to_write),
            "request_bytes": path.stat().st_size,
            "custom_ids": list(request_ids_to_write),
            "input_file_id": None,
            "batch_id": None,
            "status": "not_submitted",
            "output_file_id": None,
            "error_file_id": None,
            "output_path": None,
            "error_path": None,
            "request_counts": None,
            "usage": None,
            "submitted_at": None,
            "last_checked_at": None,
        })
        return [], [], 0

    for request in requests:
        encoded = (
            json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")

        if len(encoded) > MAX_BATCH_FILE_BYTES:
            raise RuntimeError(
                f"A single request line is {len(encoded):,} bytes, exceeding the "
                f"configured batch-file limit of {MAX_BATCH_FILE_BYTES:,} bytes."
            )

        would_exceed_count = len(current_lines) >= MAX_REQUESTS_PER_BATCH_FILE
        would_exceed_bytes = current_bytes + len(encoded) > MAX_BATCH_FILE_BYTES
        if current_lines and (would_exceed_count or would_exceed_bytes):
            current_lines, current_request_ids, current_bytes = flush_request_file(
                current_lines, current_request_ids
            )

        current_lines.append(encoded)
        current_request_ids.append(request["custom_id"])
        current_bytes += len(encoded)

    current_lines, current_request_ids, current_bytes = flush_request_file(
        current_lines, current_request_ids
    )

    total_estimated_input_tokens = sum(
        meta["estimated_input_tokens"] for meta in request_map.values()
    )
    llm_items = sum(len(meta["items"]) for meta in request_map.values())

    manifest = {
        **identity,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "input_json": str(INPUT_JSON),
        "request_map_file": str(REQUEST_MAP_FILE),
        "local_results_file": str(LOCAL_RESULTS_FILE),
        "batches": batch_records,
        "totals": {
            "source_objects": sum(1 for _ in iter_objects(source_data)),
            "monetary_items": total_monetary_items,
            "copied_years": copied_years,
            "copied_places": copied_places,
            "items_with_no_text": no_text_items,
            "llm_requests": len(requests),
            "llm_items": llm_items,
            "oversized_items": len(oversized_items),
            "build_errors": len(build_errors),
            "estimated_input_tokens": total_estimated_input_tokens,
        },
    }

    atomic_write_json(REQUEST_MAP_FILE, request_map)
    atomic_write_json(LOCAL_RESULTS_FILE, local_results_list)
    atomic_write_json(OVERSIZED_FILE, oversized_items)
    append_csv_rows(BUILD_ERRORS_FILE, build_errors)
    atomic_write_json(MANIFEST_FILE, manifest)

    print("New run prepared successfully.")
    print("Monetary items:", total_monetary_items)
    print("Years copied locally:", copied_years)
    print("Places copied locally:", copied_places)
    print("LLM items:", llm_items)
    print("LLM requests after grouping:", len(requests))
    print("Batch request files:", len(batch_records))
    print("Oversized items not submitted:", len(oversized_items))
    print("Build errors:", len(build_errors))


# =============================================================================
# TOKEN AND COST ESTIMATE
# =============================================================================

manifest = load_json(MANIFEST_FILE)
request_map = load_json(REQUEST_MAP_FILE)

request_token_values = [
    int(meta["estimated_input_tokens"]) for meta in request_map.values()
]
total_input_tokens = sum(request_token_values)
request_count = len(request_token_values)
llm_item_count = sum(len(meta["items"]) for meta in request_map.values())
estimated_output_tokens = llm_item_count * ESTIMATED_OUTPUT_TOKENS_PER_ITEM

batch_input_price = STANDARD_INPUT_PRICE_PER_MILLION * BATCH_DISCOUNT_FACTOR
batch_output_price = STANDARD_OUTPUT_PRICE_PER_MILLION * BATCH_DISCOUNT_FACTOR
estimated_batch_cost = (
    total_input_tokens / 1_000_000 * batch_input_price
    + estimated_output_tokens / 1_000_000 * batch_output_price
)

print("=" * 68)
print("PRE-SUBMISSION ESTIMATE")
print("=" * 68)
print(f"Grouped requests:                  {request_count:,}")
print(f"Monetary items sent to model:      {llm_item_count:,}")
print(f"Estimated total input tokens:      {total_input_tokens:,}")
if request_count:
    print(f"Average input tokens/request:      {total_input_tokens / request_count:,.1f}")
    print(f"Maximum input tokens/request:      {max(request_token_values):,}")
print(f"Assumed output tokens/item:        {ESTIMATED_OUTPUT_TOKENS_PER_ITEM:,}")
print(f"Estimated output tokens:           {estimated_output_tokens:,}")
print(f"Estimated Batch API cost:          ${estimated_batch_cost:,.2f}")
print("=" * 68)
print("Pricing is configurable and should be checked before submission.")

if (
    YOUR_BATCH_QUEUE_LIMIT_TOKENS is not None
    and total_input_tokens > YOUR_BATCH_QUEUE_LIMIT_TOKENS
):
    print(
        "\nWARNING: Estimated queued input tokens exceed the configured "
        "batch queue limit. Submit fewer batch files at a time or increase "
        "your API usage tier."
    )


# ## Submit request files
#
# The next cell is idempotent: it skips every request file that already has a saved `batch_id`. The manifest is updated immediately after each successful submission, so a disconnect does not require resubmitting completed work.


# =============================================================================
# IDEMPOTENT BATCH SUBMISSION
# =============================================================================

manifest = load_json(MANIFEST_FILE)

for batch_record in manifest["batches"]:
    if batch_record.get("batch_id"):
        print(
            "Already submitted; skipping:",
            Path(batch_record["request_file"]).name,
            "->",
            batch_record["batch_id"],
        )
        continue

    request_path = Path(batch_record["request_file"])
    if not request_path.exists():
        raise FileNotFoundError(f"Missing request file: {request_path}")
    if sha256_file(request_path) != batch_record["request_file_sha256"]:
        raise RuntimeError(f"Request file hash changed: {request_path}")

    with request_path.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={
            "run_id": RUN_ID[:64],
            "request_file": request_path.name[:64],
            "prompt_version": PROMPT_VERSION[:64],
        },
    )

    batch_record["input_file_id"] = uploaded.id
    batch_record["batch_id"] = batch.id
    batch_record["status"] = batch.status
    batch_record["submitted_at"] = utc_now_iso()
    batch_record["last_checked_at"] = utc_now_iso()
    manifest["updated_at"] = utc_now_iso()
    atomic_write_json(MANIFEST_FILE, manifest)

    print("Submitted:", request_path.name, "->", batch.id)

print("Submission pass complete.")


# ## Refresh statuses and download available results
#
# Run the next cell whenever you want to check progress, including after reconnecting to Colab. It checks **every** saved batch ID and downloads both successful-output and error files. It does not hold the notebook open for 24 hours.


# =============================================================================
# REFRESH ALL BATCHES AND DOWNLOAD OUTPUT/ERROR FILES
# =============================================================================


def download_openai_file(file_id: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return

    content = client.files.content(file_id)
    temp = destination.with_suffix(destination.suffix + ".tmp")
    if hasattr(content, "write_to_file"):
        content.write_to_file(temp)
    else:
        temp.write_bytes(content.read())
    temp.replace(destination)


manifest = load_json(MANIFEST_FILE)
status_counts: dict[str, int] = {}

for batch_number, batch_record in enumerate(manifest["batches"]):
    batch_id = batch_record.get("batch_id")
    if not batch_id:
        batch_record["status"] = "not_submitted"
        status_counts["not_submitted"] = status_counts.get("not_submitted", 0) + 1
        continue

    batch = client.batches.retrieve(batch_id)
    batch_record["status"] = batch.status
    batch_record["last_checked_at"] = utc_now_iso()
    batch_record["output_file_id"] = getattr(batch, "output_file_id", None)
    batch_record["error_file_id"] = getattr(batch, "error_file_id", None)
    batch_record["request_counts"] = sdk_to_plain(getattr(batch, "request_counts", None))
    batch_record["usage"] = sdk_to_plain(getattr(batch, "usage", None))

    status_counts[batch.status] = status_counts.get(batch.status, 0) + 1

    if batch_record["output_file_id"]:
        output_path = OUTPUTS_DIR / f"batch_output_{batch_number:04d}_{batch_id}.jsonl"
        download_openai_file(batch_record["output_file_id"], output_path)
        batch_record["output_path"] = str(output_path)

    if batch_record["error_file_id"]:
        error_path = ERROR_FILES_DIR / f"batch_errors_{batch_number:04d}_{batch_id}.jsonl"
        download_openai_file(batch_record["error_file_id"], error_path)
        batch_record["error_path"] = str(error_path)

    print(
        f"{batch_number + 1:>3}/{len(manifest['batches'])}: "
        f"{batch_id} -> {batch.status}; counts={batch_record['request_counts']}"
    )

manifest["updated_at"] = utc_now_iso()
atomic_write_json(MANIFEST_FILE, manifest)

print("\nStatus summary:", status_counts)

all_terminal = all(
    record.get("status") in TERMINAL_BATCH_STATUSES
    for record in manifest["batches"]
    if record.get("batch_id")
)
all_completed = bool(manifest["batches"]) and all(
    record.get("status") == "completed" for record in manifest["batches"]
)
print("All submitted batches terminal:", all_terminal)
print("All batches completed:", all_completed)

# Actual token usage is available on newer batch objects.
usage_rows = [record.get("usage") for record in manifest["batches"] if record.get("usage")]
if usage_rows:
    actual_input = sum(int(row.get("input_tokens", 0) or 0) for row in usage_rows)
    actual_output = sum(int(row.get("output_tokens", 0) or 0) for row in usage_rows)
    actual_reasoning = sum(
        int((row.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        for row in usage_rows
    )
    actual_cost = (
        actual_input / 1_000_000 * STANDARD_INPUT_PRICE_PER_MILLION * BATCH_DISCOUNT_FACTOR
        + actual_output / 1_000_000 * STANDARD_OUTPUT_PRICE_PER_MILLION * BATCH_DISCOUNT_FACTOR
    )
    print("Actual input tokens:", f"{actual_input:,}")
    print("Actual output tokens:", f"{actual_output:,}")
    print("Reasoning tokens included in output:", f"{actual_reasoning:,}")
    print("Estimated actual batch cost:", f"${actual_cost:,.2f}")


# =============================================================================
# OUTPUT EXTRACTION AND IMPROVED VALIDATION HELPERS
# =============================================================================


def extract_response_output_text(result_line: dict[str, Any]) -> str:
    if result_line.get("error"):
        raise RuntimeError(f"Batch request error: {result_line['error']}")

    response_wrapper = result_line.get("response")
    if not isinstance(response_wrapper, dict):
        raise RuntimeError("Missing response object")

    status_code = response_wrapper.get("status_code")
    if status_code != 200:
        raise RuntimeError(f"HTTP status {status_code}: {response_wrapper}")

    body = response_wrapper.get("body")
    if not isinstance(body, dict):
        raise RuntimeError("Missing response body")

    if body.get("error"):
        raise RuntimeError(f"Response body error: {body['error']}")
    if body.get("status") not in {None, "completed"}:
        raise RuntimeError(
            f"Response was not completed: status={body.get('status')}, "
            f"incomplete_details={body.get('incomplete_details')}"
        )

    output = body.get("output")
    if not isinstance(output, list):
        raise RuntimeError("Response body has no output list")

    text_parts: list[str] = []
    refusal_parts: list[str] = []

    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if not isinstance(part, dict):
                continue
            if (
                part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            ):
                text_parts.append(part["text"])
            elif part.get("type") == "refusal":
                refusal_parts.append(str(part.get("refusal", "")))

    if refusal_parts:
        raise RuntimeError("Model refusal: " + " ".join(refusal_parts))
    if not text_parts:
        raise RuntimeError("No output_text content found")

    return "".join(text_parts)


def _occurs_in_any(value: str, sources: list[str]) -> bool:
    return value != NULL_STRING and any(value in source for source in sources)


def validate_year_dimension(
    item: dict[str, Any],
    *,
    need_year: bool,
    txt: str,
    head: dict[str, str],
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    # Ignore the model's year-side output completely when this retry request
    # did not ask for a year. This prevents irrelevant side fields from
    # invalidating the requested place.
    if not need_year:
        return None, [], []

    errors: list[str] = []
    repairs: list[str] = []

    try:
        year_ar = normalize_model_string(
            item["year_of_transaction_approximate_Arabic"]
        )
        year_digits, digit_repairs = normalize_numeric_year(
            item["year_of_transaction_approximate_in_digits"]
        )
        repairs.extend(digit_repairs)
        evidence_type = normalize_enum_string(item["year_evidence_type"])
        evidence_quote = normalize_model_string(item["year_evidence_quote"])
        review_required = normalize_model_bool(item["year_review_required"])
        review_reason = normalize_model_string(item["year_review_reason"])
    except Exception as exc:
        return None, [f"year field/type error: {exc}"], repairs

    allowed = {
        "direct_event",
        "header",
        "life_period",
        "lifetime_proxy",
        "none",
        "conflict_review",
        "not_requested",
    }
    if evidence_type not in allowed:
        errors.append(f"invalid year_evidence_type={evidence_type!r}")

    header_values = header_text_values(head)

    # Safe correction for a Boolean-only inconsistency: the model supplied a
    # normal result and no review reason, but accidentally set the flag true.
    if (
        evidence_type
        in {"direct_event", "header", "life_period", "lifetime_proxy", "none"}
        and review_required
        and review_reason == NULL_STRING
    ):
        review_required = False
        repairs.append("cleared review_required because review_reason was null")

    if evidence_type == "conflict_review":
        if any(
            value != NULL_STRING
            for value in [year_ar, year_digits, evidence_quote]
        ):
            errors.append(
                "year conflict_review requires null year values and quotation"
            )
        if not review_required:
            errors.append("year conflict_review requires review_required=true")
        if review_reason == NULL_STRING:
            errors.append("year conflict_review requires a review reason")

    elif evidence_type == "none":
        if any(
            value != NULL_STRING
            for value in [year_ar, year_digits, evidence_quote]
        ):
            errors.append(
                "year evidence type none requires null values and quotation"
            )
        if review_required or review_reason != NULL_STRING:
            errors.append("year evidence type none cannot require review")

    elif evidence_type == "not_requested":
        errors.append("year was requested but evidence type is not_requested")

    else:
        if review_required or review_reason != NULL_STRING:
            errors.append("a resolved year cannot require review")

        if year_ar == NULL_STRING:
            errors.append("non-none year evidence requires an Arabic year")
        if (
            year_digits == NULL_STRING
            or not DIGIT_YEAR_RE.fullmatch(year_digits)
        ):
            errors.append("numeric year must contain 1-4 ASCII digits")
        if evidence_quote == NULL_STRING:
            errors.append("non-none year evidence requires a quotation")

        # If the model selected a header value but mislabeled the provenance,
        # reclassify only when both the value and quotation occur in a header
        # and the value does not occur in txt.
        if (
            evidence_type != "header"
            and year_ar != NULL_STRING
            and year_ar not in txt
            and _occurs_in_any(year_ar, header_values)
            and (
                _occurs_in_any(evidence_quote, header_values)
                or evidence_quote == NULL_STRING
            )
        ):
            evidence_type = "header"
            repairs.append(
                "reclassified year evidence as header from exact source occurrence"
            )

        if evidence_type == "header":
            if not _occurs_in_any(year_ar, header_values):
                errors.append(
                    "header-derived Arabic year is not a verbatim substring "
                    "of a supplied header"
                )
            if (
                evidence_quote != NULL_STRING
                and not _occurs_in_any(evidence_quote, header_values)
                and _occurs_in_any(year_ar, header_values)
            ):
                evidence_quote = year_ar
                repairs.append(
                    "replaced invalid header year quotation with the exact "
                    "header year value"
                )
            if not _occurs_in_any(evidence_quote, header_values):
                errors.append(
                    "header-derived year quotation is not a verbatim substring "
                    "of a supplied header"
                )
        else:
            if year_ar != NULL_STRING and year_ar not in txt:
                errors.append(
                    "text-derived Arabic year is not a verbatim substring of txt"
                )
            if (
                evidence_quote != NULL_STRING
                and evidence_quote not in txt
                and year_ar != NULL_STRING
                and year_ar in txt
            ):
                evidence_quote = year_ar
                repairs.append(
                    "replaced invalid text year quotation with the exact "
                    "text year value"
                )
            if (
                evidence_quote != NULL_STRING
                and evidence_quote not in txt
            ):
                errors.append(
                    "text-derived year quotation is not a verbatim substring of txt"
                )

    if errors:
        return None, errors, repairs

    return {
        "year_of_transaction_approximate_Arabic": year_ar,
        "year_of_transaction_approximate_in_digits": year_digits,
        "year_evidence_type": evidence_type,
        "year_evidence_quote": evidence_quote,
        "year_review_required": review_required,
        "year_review_reason": review_reason,
    }, [], repairs


def validate_place_dimension(
    item: dict[str, Any],
    *,
    need_place: bool,
    txt: str,
    head: dict[str, str],
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    # Ignore place-side output when only the year was requested.
    if not need_place:
        return None, [], []

    errors: list[str] = []
    repairs: list[str] = []

    try:
        place = normalize_model_string(
            item["place_of_transaction_approximate_Arabic"]
        )
        evidence_type = normalize_enum_string(item["place_evidence_type"])
        evidence_quote = normalize_model_string(item["place_evidence_quote"])
        review_required = normalize_model_bool(item["place_review_required"])
        review_reason = normalize_model_string(item["place_review_reason"])
    except Exception as exc:
        return None, [f"place field/type error: {exc}"], repairs

    allowed = {
        "direct_event",
        "header",
        "life_period",
        "lifetime_proxy",
        "none",
        "conflict_review",
        "not_requested",
    }
    if evidence_type not in allowed:
        errors.append(f"invalid place_evidence_type={evidence_type!r}")

    header_values = header_text_values(head)

    if (
        evidence_type
        in {"direct_event", "header", "life_period", "lifetime_proxy", "none"}
        and review_required
        and review_reason == NULL_STRING
    ):
        review_required = False
        repairs.append("cleared review_required because review_reason was null")

    if evidence_type == "conflict_review":
        if any(
            value != NULL_STRING for value in [place, evidence_quote]
        ):
            errors.append(
                "place conflict_review requires null place and quotation"
            )
        if not review_required:
            errors.append("place conflict_review requires review_required=true")
        if review_reason == NULL_STRING:
            errors.append("place conflict_review requires a review reason")

    elif evidence_type == "none":
        if any(
            value != NULL_STRING for value in [place, evidence_quote]
        ):
            errors.append(
                "place evidence type none requires null place and quotation"
            )
        if review_required or review_reason != NULL_STRING:
            errors.append("place evidence type none cannot require review")

    elif evidence_type == "not_requested":
        errors.append("place was requested but evidence type is not_requested")

    else:
        if review_required or review_reason != NULL_STRING:
            errors.append("a resolved place cannot require review")
        if place == NULL_STRING:
            errors.append("non-none place evidence requires a place")
        if evidence_quote == NULL_STRING:
            errors.append("non-none place evidence requires a quotation")

        if (
            evidence_type != "header"
            and place != NULL_STRING
            and place not in txt
            and _occurs_in_any(place, header_values)
            and (
                _occurs_in_any(evidence_quote, header_values)
                or evidence_quote == NULL_STRING
            )
        ):
            evidence_type = "header"
            repairs.append(
                "reclassified place evidence as header from exact source occurrence"
            )

        if evidence_type == "header":
            if not _occurs_in_any(place, header_values):
                errors.append(
                    "header-derived place is not a verbatim substring "
                    "of a supplied header"
                )
            if (
                evidence_quote != NULL_STRING
                and not _occurs_in_any(evidence_quote, header_values)
                and _occurs_in_any(place, header_values)
            ):
                evidence_quote = place
                repairs.append(
                    "replaced invalid header place quotation with the exact "
                    "header place value"
                )
            if not _occurs_in_any(evidence_quote, header_values):
                errors.append(
                    "header-derived place quotation is not a verbatim substring "
                    "of a supplied header"
                )
        else:
            if place != NULL_STRING and place not in txt:
                errors.append(
                    "text-derived place is not a verbatim substring of txt"
                )
            if (
                evidence_quote != NULL_STRING
                and evidence_quote not in txt
                and place != NULL_STRING
                and place in txt
            ):
                evidence_quote = place
                repairs.append(
                    "replaced invalid text place quotation with the exact "
                    "text place value"
                )
            if (
                evidence_quote != NULL_STRING
                and evidence_quote not in txt
            ):
                errors.append(
                    "text-derived place quotation is not a verbatim substring of txt"
                )

    if errors:
        return None, errors, repairs

    return {
        "place_of_transaction_approximate_Arabic": place,
        "place_evidence_type": evidence_type,
        "place_evidence_quote": evidence_quote,
        "place_review_required": review_required,
        "place_review_reason": review_reason,
    }, [], repairs

def insert_generated_fields_in_order(
    original_mi: dict[str, Any], generated: dict[str, Any]
) -> dict[str, Any]:
    """Replace stale generated fields and place the new fields predictably."""
    base = {
        key: deepcopy(value)
        for key, value in original_mi.items()
        if key not in FINAL_GENERATED_FIELDS
    }

    year_fields = [
        "year_of_transaction_approximate_Arabic",
        "year_of_transaction_approximate_in_digits",
        "year_evidence_type",
        "year_evidence_quote",
        "year_review_required",
        "year_review_reason",
    ]
    place_fields = [
        "place_of_transaction_approximate_Arabic",
        "place_evidence_type",
        "place_evidence_quote",
        "place_review_required",
        "place_review_reason",
    ]

    year_anchor = (
        "other_years_in_digits"
        if "other_years_in_digits" in base
        else "year_of_transaction_in_digits"
    )
    place_anchor = "location_of_transaction_Arabic"

    result: dict[str, Any] = {}
    inserted_year = False
    inserted_place = False

    for key, value in base.items():
        result[key] = value
        if key == year_anchor:
            for field in year_fields:
                result[field] = generated[field]
            inserted_year = True
        if key == place_anchor:
            for field in place_fields:
                result[field] = generated[field]
            inserted_place = True

    if not inserted_year:
        for field in year_fields:
            result[field] = generated[field]
    if not inserted_place:
        for field in place_fields:
            result[field] = generated[field]

    return result


# ## Merge, validate, audit, and write output
#
# Run this after refreshing statuses. The cell reads only output and error files registered in this run's manifest. It never uses a broad filename glob, so older runs cannot contaminate the result.
#
# - `updated_dataset.json` is written only when every requested dimension is resolved.
# - `updated_dataset_partial.json`, the audit CSV, and error reports are written even when work remains.
# - `retry_requests.jsonl` contains the original grouped requests associated with unresolved dimensions.


# =============================================================================
# MERGE ALL REGISTERED OUTPUTS
# =============================================================================

manifest = load_json(MANIFEST_FILE)
request_map: dict[str, dict[str, Any]] = load_json(REQUEST_MAP_FILE)
local_results_list: list[dict[str, Any]] = load_json(LOCAL_RESULTS_FILE)
local_results = {
    record_key(row["object_id"], row["monetary_index"]): row
    for row in local_results_list
}

with INPUT_JSON.open("r", encoding="utf-8") as f:
    original_data = json.load(f)
working_data = deepcopy(original_data)

merge_errors: list[dict[str, Any]] = []
batch_error_rows: list[dict[str, Any]] = []
llm_dimension_results: dict[str, dict[str, dict[str, Any]]] = {}
llm_dimension_repairs: dict[str, dict[str, list[str]]] = {}
seen_custom_ids: dict[str, str] = {}
valid_custom_ids: set[str] = set()


def save_merge_error(
    *, custom_id: str | None, category: str, detail: Any,
    object_id: str | None = None, monetary_index: int | None = None,
    dimension: str | None = None, source_file: str | None = None,
) -> None:
    merge_errors.append({
        "custom_id": custom_id,
        "object_id": object_id,
        "monetary_index": monetary_index,
        "dimension": dimension,
        "category": category,
        "detail": detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False),
        "source_file": source_file,
    })


# Parse successful output files explicitly listed in the manifest.
for batch_record in manifest["batches"]:
    output_path_value = batch_record.get("output_path")
    if not output_path_value:
        continue
    output_path = Path(output_path_value)
    if not output_path.exists():
        save_merge_error(
            custom_id=None,
            category="missing_registered_output_file",
            detail=str(output_path),
            source_file=str(output_path),
        )
        continue

    with output_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                result_line = json.loads(line)
            except Exception as exc:
                save_merge_error(
                    custom_id=None,
                    category="invalid_output_jsonl_line",
                    detail=f"line {line_number}: {exc}",
                    source_file=str(output_path),
                )
                continue

            custom_id = result_line.get("custom_id")
            if not isinstance(custom_id, str):
                save_merge_error(
                    custom_id=None,
                    category="missing_custom_id",
                    detail=f"line {line_number}",
                    source_file=str(output_path),
                )
                continue

            if custom_id not in request_map:
                save_merge_error(
                    custom_id=custom_id,
                    category="unknown_custom_id",
                    detail="Output does not belong to this run",
                    source_file=str(output_path),
                )
                continue

            if custom_id in seen_custom_ids:
                save_merge_error(
                    custom_id=custom_id,
                    category="duplicate_custom_id",
                    detail=f"also seen in {seen_custom_ids[custom_id]}",
                    source_file=str(output_path),
                )
                continue
            seen_custom_ids[custom_id] = str(output_path)

            meta = request_map[custom_id]
            object_id = meta["object_id"]
            obj = original_data.get(object_id)
            if not isinstance(obj, dict):
                save_merge_error(
                    custom_id=custom_id,
                    category="object_missing_from_input",
                    detail=object_id,
                    source_file=str(output_path),
                )
                continue
            txt = obj.get("txt", "")
            if not isinstance(txt, str):
                txt = scalar_to_string_or_null(txt)
                if txt == NULL_STRING:
                    txt = ""

            if sha256_text(txt) != meta["text_sha256"]:
                save_merge_error(
                    custom_id=custom_id,
                    category="text_hash_mismatch",
                    detail="Input text differs from the text used to build the request",
                    object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            head = clean_head_for_llm(obj)
            current_head_hash = sha256_text(
                json.dumps(head, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            )
            if current_head_hash != meta.get("head_sha256"):
                save_merge_error(
                    custom_id=custom_id,
                    category="head_hash_mismatch",
                    detail="Input headers differ from the headers used to build the request",
                    object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            try:
                raw_text = extract_response_output_text(result_line)
                parsed = json.loads(raw_text)
            except Exception as exc:
                save_merge_error(
                    custom_id=custom_id,
                    category="response_extraction_or_json_error",
                    detail=str(exc),
                    object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            if set(parsed.keys()) != {"results"} or not isinstance(parsed["results"], list):
                save_merge_error(
                    custom_id=custom_id,
                    category="invalid_top_level_schema",
                    detail=parsed,
                    object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            expected_items = {
                int(item["monetary_index"]): item for item in meta["items"]
            }
            returned_items: dict[int, dict[str, Any]] = {}

            for returned in parsed["results"]:
                if not isinstance(returned, dict):
                    save_merge_error(
                        custom_id=custom_id,
                        category="result_item_not_object",
                        detail=returned,
                        object_id=object_id,
                        source_file=str(output_path),
                    )
                    continue
                index = returned.get("monetary_index")
                if not isinstance(index, int):
                    save_merge_error(
                        custom_id=custom_id,
                        category="invalid_monetary_index",
                        detail=returned,
                        object_id=object_id,
                        source_file=str(output_path),
                    )
                    continue
                if index in returned_items:
                    save_merge_error(
                        custom_id=custom_id,
                        category="duplicate_monetary_index_in_response",
                        detail=index,
                        object_id=object_id,
                        monetary_index=index,
                        source_file=str(output_path),
                    )
                    continue
                returned_items[index] = returned

            missing_indices = sorted(set(expected_items) - set(returned_items))
            unexpected_indices = sorted(set(returned_items) - set(expected_items))
            for index in missing_indices:
                save_merge_error(
                    custom_id=custom_id,
                    category="missing_result_item",
                    detail=index,
                    object_id=object_id,
                    monetary_index=index,
                    source_file=str(output_path),
                )
            for index in unexpected_indices:
                save_merge_error(
                    custom_id=custom_id,
                    category="unexpected_result_item",
                    detail=index,
                    object_id=object_id,
                    monetary_index=index,
                    source_file=str(output_path),
                )

            all_expected_dimensions_valid = True
            for index, expected in expected_items.items():
                returned = returned_items.get(index)
                if returned is None:
                    all_expected_dimensions_valid = False
                    continue

                (
                    year_result,
                    year_errors,
                    year_repairs,
                ) = validate_year_dimension(
                    returned,
                    need_year=bool(expected["need_year"]),
                    txt=txt,
                    head=head,
                )
                (
                    place_result,
                    place_errors,
                    place_repairs,
                ) = validate_place_dimension(
                    returned,
                    need_place=bool(expected["need_place"]),
                    txt=txt,
                    head=head,
                )

                for detail in year_errors:
                    save_merge_error(
                        custom_id=custom_id,
                        category="year_validation_error",
                        detail=detail,
                        object_id=object_id,
                        monetary_index=index,
                        dimension="year",
                        source_file=str(output_path),
                    )
                for detail in place_errors:
                    save_merge_error(
                        custom_id=custom_id,
                        category="place_validation_error",
                        detail=detail,
                        object_id=object_id,
                        monetary_index=index,
                        dimension="place",
                        source_file=str(output_path),
                    )

                key = record_key(object_id, index)
                llm_dimension_results.setdefault(key, {})
                llm_dimension_repairs.setdefault(key, {})
                if expected["need_year"]:
                    if year_result is not None:
                        llm_dimension_results[key]["year"] = year_result
                        llm_dimension_repairs[key]["year"] = year_repairs
                    else:
                        all_expected_dimensions_valid = False
                if expected["need_place"]:
                    if place_result is not None:
                        llm_dimension_results[key]["place"] = place_result
                        llm_dimension_repairs[key]["place"] = place_repairs
                    else:
                        all_expected_dimensions_valid = False

            if all_expected_dimensions_valid and not missing_indices and not unexpected_indices:
                valid_custom_ids.add(custom_id)

# Parse Batch API error files for audit visibility.
for batch_record in manifest["batches"]:
    error_path_value = batch_record.get("error_path")
    if not error_path_value:
        continue
    error_path = Path(error_path_value)
    if not error_path.exists():
        continue
    with error_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                batch_error_rows.append({
                    "source_file": str(error_path),
                    "line_number": line_number,
                    "custom_id": None,
                    "error": f"Invalid JSONL error line: {exc}",
                })
                continue
            batch_error_rows.append({
                "source_file": str(error_path),
                "line_number": line_number,
                "custom_id": row.get("custom_id"),
                "error": json.dumps(row.get("error") or row, ensure_ascii=False),
            })

# Build final/partial data and one audit row per monetary_info item.
audit_rows: list[dict[str, Any]] = []
unresolved_rows: list[dict[str, Any]] = []
manual_review_rows: list[dict[str, Any]] = []
resolved_year_llm = 0
resolved_place_llm = 0
expected_year_llm = 0
expected_place_llm = 0
safe_validator_repairs = 0

# Reverse map: each monetary item belongs to at most one original request.
item_to_custom_id: dict[str, str] = {}
for custom_id, meta in request_map.items():
    for item in meta["items"]:
        item_to_custom_id[record_key(meta["object_id"], item["monetary_index"])] = custom_id

for object_id, obj in iter_objects(original_data):
    original_mon_list = get_monetary_list(obj)
    working_mon_list = get_monetary_list(working_data[object_id])

    for idx, original_mi in enumerate(original_mon_list):
        if not isinstance(original_mi, dict):
            continue

        key = record_key(object_id, idx)
        local = local_results.get(key, {"year": None, "place": None})
        llm = llm_dimension_results.get(key, {})
        llm_repairs = llm_dimension_repairs.get(key, {})
        year_repairs: list[str] = []
        place_repairs: list[str] = []

        exact_year_missing = is_missing(original_mi.get("year_of_transaction_Arabic"))
        exact_place_missing = is_missing(original_mi.get("location_of_transaction_Arabic"))

        year_result = local.get("year")
        place_result = local.get("place")

        if exact_year_missing:
            expected_year_llm += 1
            if llm.get("year") is not None:
                year_result = llm["year"]
                year_repairs = llm_repairs.get("year", [])
                safe_validator_repairs += len(year_repairs)
                if year_result.get("year_review_required"):
                    manual_review_rows.append({
                        "object_id": object_id,
                        "monetary_index": idx,
                        "dimension": "year",
                        "custom_id": item_to_custom_id.get(key),
                        "evidence_type": year_result.get("year_evidence_type"),
                        "review_reason": year_result.get("year_review_reason"),
                        "headers": json.dumps(clean_head_for_llm(obj), ensure_ascii=False),
                        "exact_phrase_in_text_Arabic": original_mi.get("exact_phrase_in_text_Arabic"),
                    })
                else:
                    resolved_year_llm += 1
            elif year_result is not None:
                # For example, an item with no usable text/header is locally null/none.
                resolved_year_llm += 1
            else:
                unresolved_rows.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "dimension": "year",
                    "custom_id": item_to_custom_id.get(key),
                    "reason": "No validated model result",
                })
                year_result = empty_dimension_result("year")

        if exact_place_missing:
            expected_place_llm += 1
            if llm.get("place") is not None:
                place_result = llm["place"]
                place_repairs = llm_repairs.get("place", [])
                safe_validator_repairs += len(place_repairs)
                if place_result.get("place_review_required"):
                    manual_review_rows.append({
                        "object_id": object_id,
                        "monetary_index": idx,
                        "dimension": "place",
                        "custom_id": item_to_custom_id.get(key),
                        "evidence_type": place_result.get("place_evidence_type"),
                        "review_reason": place_result.get("place_review_reason"),
                        "headers": json.dumps(clean_head_for_llm(obj), ensure_ascii=False),
                        "exact_phrase_in_text_Arabic": original_mi.get("exact_phrase_in_text_Arabic"),
                    })
                else:
                    resolved_place_llm += 1
            elif place_result is not None:
                # For example, an item with no usable text/header is locally null/none.
                resolved_place_llm += 1
            else:
                unresolved_rows.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "dimension": "place",
                    "custom_id": item_to_custom_id.get(key),
                    "reason": "No validated model result",
                })
                place_result = empty_dimension_result("place")

        # Defensive fallback for malformed local state.
        if year_result is None:
            year_result = empty_dimension_result("year")
        if place_result is None:
            place_result = empty_dimension_result("place")

        generated = {**year_result, **place_result}
        working_mon_list[idx] = insert_generated_fields_in_order(original_mi, generated)

        other_years_ar = set(flatten_strings(original_mi.get("other_years_Arabic")))
        other_years_digits = set(flatten_strings(original_mi.get("other_years_in_digits")))
        topo_strings = set(flatten_strings(obj.get("topo")))

        audit_rows.append({
            "object_id": object_id,
            "monetary_index": idx,
            "custom_id": item_to_custom_id.get(key),
            "year_validator_repairs": " | ".join(year_repairs),
            "place_validator_repairs": " | ".join(place_repairs),
            "year_of_transaction_Arabic": scalar_to_string_or_null(
                original_mi.get("year_of_transaction_Arabic")
            ),
            "year_of_transaction_in_digits": scalar_to_string_or_null(
                original_mi.get("year_of_transaction_in_digits")
            ),
            **year_result,
            "location_of_transaction_Arabic": scalar_to_string_or_null(
                original_mi.get("location_of_transaction_Arabic")
            ),
            **place_result,
            # Audit-only comparisons. These fields were not sent to the LLM and
            # never modify its extraction.
            "year_arabic_found_in_other_years": (
                year_result["year_of_transaction_approximate_Arabic"] in other_years_ar
                if year_result["year_of_transaction_approximate_Arabic"] != NULL_STRING
                else False
            ),
            "year_digits_found_in_other_years": (
                year_result["year_of_transaction_approximate_in_digits"] in other_years_digits
                if year_result["year_of_transaction_approximate_in_digits"] != NULL_STRING
                else False
            ),
            "place_found_in_topo": (
                place_result["place_of_transaction_approximate_Arabic"] in topo_strings
                if place_result["place_of_transaction_approximate_Arabic"] != NULL_STRING
                else False
            ),
            "resolved": not any(
                row["object_id"] == object_id
                and row["monetary_index"] == idx
                for row in unresolved_rows + manual_review_rows
            ),
        })

# Save all reports and the partial dataset.
json_indent = 2 if WRITE_INDENTED_JSON else None
atomic_write_json(PARTIAL_OUTPUT_JSON, working_data, indent=json_indent or 0)
append_csv_rows(AUDIT_CSV, audit_rows)
append_csv_rows(MERGE_ERRORS_CSV, merge_errors + batch_error_rows)
append_csv_rows(UNRESOLVED_CSV, unresolved_rows)
append_csv_rows(MANUAL_REVIEW_CSV, manual_review_rows)

# Generate retry input containing only original grouped requests associated with
# unresolved dimensions. It is not submitted automatically.
unresolved_custom_ids = {
    row["custom_id"] for row in unresolved_rows if row.get("custom_id")
}
request_by_custom_id: dict[str, dict[str, Any]] = {}
for batch_record in manifest["batches"]:
    request_path = Path(batch_record["request_file"])
    if not request_path.exists():
        continue
    with request_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            request = json.loads(line)
            if request["custom_id"] in unresolved_custom_ids:
                request_by_custom_id[request["custom_id"]] = request

with RETRY_REQUESTS_JSONL.open("w", encoding="utf-8") as f:
    for custom_id in sorted(request_by_custom_id):
        f.write(json.dumps(request_by_custom_id[custom_id], ensure_ascii=False) + "\n")

complete = len(unresolved_rows) == 0 and len(manual_review_rows) == 0
if complete:
    atomic_write_json(FINAL_OUTPUT_JSON, working_data, indent=json_indent or 0)
else:
    if FINAL_OUTPUT_JSON.exists():
        FINAL_OUTPUT_JSON.unlink()

print("=" * 72)
print("MERGE SUMMARY")
print("=" * 72)
print(f"Missing-main year dimensions:      {expected_year_llm:,}")
print(f"Resolved missing-main years:       {resolved_year_llm:,}")
print(f"Missing-main place dimensions:     {expected_place_llm:,}")
print(f"Resolved missing-main places:      {resolved_place_llm:,}")
print(f"Validated complete requests:       {len(valid_custom_ids):,}/{len(request_map):,}")
print(f"Unresolved dimensions:             {len(unresolved_rows):,}")
print(f"Manual-review conflicts:           {len(manual_review_rows):,}")
print(f"Merge/API error rows:              {len(merge_errors) + len(batch_error_rows):,}")
print(f"Safe validator repairs applied:    {safe_validator_repairs:,}")
print("=" * 72)
print("Partial output:", PARTIAL_OUTPUT_JSON)
print("Audit:", AUDIT_CSV)
print("Errors:", MERGE_ERRORS_CSV)
print("Manual review:", MANUAL_REVIEW_CSV)
print("Unresolved:", UNRESOLVED_CSV)
print("Retry requests:", RETRY_REQUESTS_JSONL)
if complete:
    print("FINAL COMPLETE OUTPUT:", FINAL_OUTPUT_JSON)
else:
    print("Final output was not written because unresolved dimensions or manual-review conflicts remain.")


# Optional: display the first audit rows interactively.
if AUDIT_CSV.exists():
    audit_df = pd.read_csv(AUDIT_CSV)
    display(audit_df.head(20))
    print("Audit rows:", len(audit_df))
