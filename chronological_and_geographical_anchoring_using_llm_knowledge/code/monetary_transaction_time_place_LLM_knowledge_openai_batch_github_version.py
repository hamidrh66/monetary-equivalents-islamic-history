from __future__ import annotations
# This is a cell-based Python export of the companion Colab notebook.
# Run the # %% sections individually and in order; pause after Batch
# submission until the remote jobs finish, exactly as in the notebook.

# %% [markdown]
# # Google Colab: infer transaction year/place from text and GPT-5.6 Luna knowledge
#
# This notebook processes a JSON corpus containing classical Arabic texts and
# `ann.monetary_info` records. It sends only hierarchical headers, the full text,
# and a minimal transaction locator to the OpenAI Responses API through Batch.
#
# It uses no tools and performs no web search. A dimension is sent only when its
# existing approximate field is missing. New LLM-knowledge fields are appended at
# the end of every monetary-information object. The workflow is resumable and
# produces manifests, validation reports, unresolved-dimension reports, and retry
# requests in Google Drive.
#
# Recommended workflow:
#
# 1. Edit the configuration cell.
# 2. Run through the request-building and cost-estimation cells.
# 3. Inspect the estimates and pilot counts.
# 4. Run the submission cell once.
# 5. Re-run the refresh cell until all batches are terminal.
# 6. Run the merge cell.

# %%
# Install or update the required packages.
import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-U",
     "openai", "tiktoken", "pandas"],
    check=True,
)

# %%
import csv
import difflib
import hashlib
import json
import os
import re
import shutil
import unicodedata
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import tiktoken
from openai import OpenAI

# =============================================================================
# CONFIGURATION: EDIT THESE VALUES
# =============================================================================

USE_GOOGLE_DRIVE = True
GOOGLE_DRIVE_MOUNT = "/content/drive"

INPUT_JSON = Path(
    "/content/drive/MyDrive/list_of_items_to_find_date_place_withList.json"
)
WORK_ROOT = Path(
    "/content/drive/MyDrive/monetary_time_place_llm_knowledge_runs"
)

# Use a new ID for a genuinely new run. Reuse it only to resume that run.
RUN_ID = "llm_knowledge_gpt56_luna_v2"

# Incremented when deterministic request-building logic changes.
REQUEST_BUILDER_VERSION = "transaction_locator_recovery_v2"

MODEL = "gpt-5.6-luna"
REASONING_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 12_000

# The full txt is sent once per group, not once per monetary item.
MAX_ITEMS_PER_REQUEST = 5

# Stay below the >272K long-context pricing threshold with a safety margin.
MAX_ESTIMATED_INPUT_TOKENS_PER_REQUEST = 260_000

# Official maxima are 50,000 requests and 200 MB per Batch input file.
MAX_REQUESTS_PER_BATCH_FILE = 40_000
MAX_BATCH_FILE_BYTES = 190 * 1024 * 1024

# Pilot mode. Use a different RUN_ID whenever this value changes.
MAX_OBJECTS = None  # e.g. 100 for a pilot; None for the whole corpus

COLAB_SECRET_NAME = "OPENAI_API_KEY"

# Current short-context Batch rates for GPT-5.6 Luna. Verify before a large run.
BATCH_INPUT_PRICE_PER_MILLION = 0.10
BATCH_OUTPUT_PRICE_PER_MILLION = 0.60
ESTIMATED_OUTPUT_TOKENS_PER_ITEM = 350

# Enter your account's queued Batch prompt-token limit if known.
YOUR_BATCH_QUEUE_LIMIT_TOKENS = None

WRITE_INDENTED_JSON = True

# =============================================================================
# DERIVED PATHS
# =============================================================================

RUN_DIR = WORK_ROOT / RUN_ID
REQUESTS_DIR = RUN_DIR / "requests"
OUTPUTS_DIR = RUN_DIR / "outputs"
ERROR_FILES_DIR = RUN_DIR / "batch_error_files"
AUDIT_DIR = RUN_DIR / "audit"

MANIFEST_FILE = RUN_DIR / "manifest.json"
REQUEST_MAP_FILE = RUN_DIR / "request_map.json"
OVERSIZED_FILE = AUDIT_DIR / "oversized_items.json"
BUILD_ERRORS_FILE = AUDIT_DIR / "build_errors.csv"
LOCATOR_REPAIRS_FILE = AUDIT_DIR / "transaction_locator_repairs.csv"

PARTIAL_OUTPUT_JSON = RUN_DIR / "updated_dataset_partial.json"
FINAL_OUTPUT_JSON = RUN_DIR / "updated_dataset.json"
AUDIT_CSV = AUDIT_DIR / "merge_audit.csv"
MERGE_ERRORS_CSV = AUDIT_DIR / "merge_errors.csv"
UNRESOLVED_CSV = AUDIT_DIR / "unresolved_dimensions.csv"
RETRY_REQUESTS_JSONL = AUDIT_DIR / "retry_requests.jsonl"

NULL_STRING = "null"
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}
HEADER_KEY_RE = re.compile(r"h([1-9][0-9]*)", re.IGNORECASE)
DIGIT_YEAR_RE = re.compile(r"[0-9]{1,4}")
ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)

# %%
# Mount Google Drive and initialize the OpenAI client.

if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive, userdata

        mount_path = Path(GOOGLE_DRIVE_MOUNT)
        if not os.path.ismount(str(mount_path)):
            if mount_path.exists() and any(mount_path.iterdir()):
                shutil.rmtree(mount_path)
            drive.mount(str(mount_path), force_remount=False)
    except ImportError:
        print("Not running in Google Colab; using configured local paths.")

for directory in [
    RUN_DIR, REQUESTS_DIR, OUTPUTS_DIR, ERROR_FILES_DIR, AUDIT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get(COLAB_SECRET_NAME)
    except Exception:
        api_key = None

if not api_key:
    raise RuntimeError(
        "No API key found. Add it to the Colab secret named "
        f"{COLAB_SECRET_NAME!r}, or set OPENAI_API_KEY."
    )

client = OpenAI(api_key=api_key)
print("Run directory:", RUN_DIR)
print("OpenAI client initialized.")

# %%
# =============================================================================
# SYSTEM INSTRUCTIONS AND STRICT STRUCTURED-OUTPUT SCHEMA
# =============================================================================

PROMPT_VERSION = "transaction_llm_knowledge_time_place_v1_2026-08-20"

SYSTEM_PROMPT = r"""
You are a highly precise specialist in classical Arabic historical and
biographical texts. Your task is to infer the Hijri year and/or place of
specific monetary transactions. You may use only:
(1) the supplied head and txt; and
(2) reliable historical and geographical knowledge already contained in
the model.

No web-search tool or other external retrieval tool is available. Do not
claim to have searched the web. Do not fabricate a date, place, event, reign,
office, residence, or biographical fact. When the evidence is insufficient,
return none for that dimension as specified below.

INPUT
=====
You receive one JSON object with:
- head: applicable hierarchical headers h1, h2, h3, etc. h1 is broadest;
  larger numbers are normally more specific. page_tag is omitted.
- txt: the complete Arabic passage.
- items: monetary references from this txt. Each item contains only:
  monetary_index, need_year, need_place, and exact_phrase_in_text_Arabic.

The exact phrase identifies the relevant transaction. Read its surrounding
narrative context in txt. Do not assume that every year, place, person, or
event mentioned anywhere in txt applies to every monetary item. Return
exactly one result for every input item and preserve monetary_index.

The strings "null" and "none" have different functions:
- "null" means an absent value.
- evidence type "none" means you attempted the requested dimension but
  could not justify an answer.
- evidence type "not_sent" is used only for a dimension whose need flag is
  false.

======================================================================
A. YEAR OF TRANSACTION
======================================================================

When need_year is true, try to identify the closest single Hijri year in
which the monetary transaction occurred.

Evidence types and priority:

1. explicit_text
   A year stated in txt is explicitly or contextually connected to the
   transaction. A nearby year is not sufficient unless the narrative makes
   the connection clear.

2. header
   An applicable header supplies the year governing the passage and the
   transaction, and no more specific connected year in txt overrides it.

3. event_inference
   The transaction is connected to an identifiable event whose year is
   known from reliable historical knowledge, for example يوم خيبر, a
   famous war, journey, accession, appointment, dismissal, or death.

4. reign_inference
   The transaction is clearly situated during a ruler's reign, but no more
   specific connected year is identifiable. Use the ruler's last year of
   reign or death year, as appropriate.

5. biographical_proxy
   As a last resort, the people and circumstances provide a defensible
   biographical or office-based date. Prefer a dated office or activity
   directly related to the transaction. The birth or death year of an
   individual involved in the monetary transaction may be used only as a
   last resort, when no other date can be identified for the transaction.

6. none
   No year can be justified.

Year-selection rules:
- Return exactly one year, never a range.
- Prefer the year most specifically connected to the transaction.
- If an event has a range or genuine chronological disagreement and no
  candidate is more directly connected, return the latest plausible year.
- If several plausible dates are mentioned for a person, reign, office, or
  event, prefer the most specifically connected date. If none is more
  directly connected, select the latest date.
- A span of up to 30 years is acceptable for the preceding latest-year rule.
  If plausible candidates are separated by more than 30 years and the text
  does not justify one, return none rather than manufacturing precision.
- Restore an omitted century only when it is confidently recoverable.
- Return Hijri years only. Do not convert a CE year to an invented AH year.
- For explicit_text, copy the Arabic year expression verbatim from txt.
- For header, copy the Arabic year expression verbatim from the applicable
  header.
- For event_inference, reign_inference, or biographical_proxy, generate a
  standardized Arabic expression, for example: سنة سبع للهجرة.
- The digits field must contain only 1-4 ASCII digits, for example 7 or 325.

year_LLM_knowledge_evidence_quote:
- It must be an exact contiguous quotation copied from txt or an applicable
  header.
- For explicit_text/header, quote the connected dating expression or the
  shortest passage that establishes its connection to the transaction.
- For knowledge inference, quote the exact person or event that triggers the
  inference, such as خيبر or هارون الرشيد. Never quote information that is
  absent from the supplied source.
- Prefer the shortest exact quotation that identifies the relevant year,
  person, or event. Preserve every character exactly, including footnote
  numbers and editorial markers. If such markers make a long quotation
  difficult to copy exactly, choose a shorter exact substring that avoids
  them.

year_LLM_knowledge_reason:
- Give one concise English sentence explaining the selection and the
  connection to the monetary transaction.
- Do not mention web search or pretend that the inferred external fact is
  explicitly written in the text.

year_LLM_knowledge_confidence:
- Return a JSON number from 0 through 1 when a year is resolved.
- Calibrate it to both confidence in the historical fact and confidence that
  the fact applies to this particular transaction.
- Use lower confidence for reign and biographical proxies than for a clearly
  connected explicit date or securely identifiable event.

If the year cannot be justified:
- both year values, quote, confidence, and reason = "null";
- year_LLM_knowledge_evidence_type = "none".
- Do not explain the non-answer in year_LLM_knowledge_reason.

When need_year is false:
- both year values, quote, confidence, and reason = "null";
- year_LLM_knowledge_evidence_type = "not_sent".

======================================================================
B. PLACE OF TRANSACTION
======================================================================

When need_place is true, try to identify the single place in which the
transaction occurred.

Evidence types and priority:

1. explicit_text
   Txt explicitly states or strongly establishes that the transaction took
   place in a named city, region, settlement, building, or other location.

2. header
   An applicable header supplies the place governing the passage and the
   transaction, with no more specific connected place in txt.

3. event_inference
   The transaction is connected to an identifiable event whose location is
   reliably known, for example يوم خيبر or a famous battle.

4. reign_inference
   The transaction clearly occurred at a ruler's court or seat of rule, and
   the location of that court at the relevant time is reliably known.

5. biographical_proxy
   As a last resort, a person's residence, office, or sphere of activity
   gives a defensible place for this transaction. A geographical nisba by
   itself is never sufficient.

6. none
   No place can be justified.

Place-selection rules:
- Return one place, not a list or range.
- Prefer the place most specifically connected to the monetary transaction.
- A place merely mentioned elsewhere in the passage does not qualify.
- For explicit_text or header, copy the place name verbatim from its source.
- For knowledge inference, return a concise conventional Arabic place name
  appropriate to the historical context, for example بغداد. Do not add a
  modern country unless it is needed to disambiguate the historical place.
- If a ruler had multiple courts or seats and the relevant one cannot be
  identified, return none.

place_LLM_knowledge_evidence_quote:
- It must be an exact contiguous quotation from txt or an applicable header.
- For knowledge inference, quote the exact person, court, office, or event
  that triggers the inference. The inferred place itself need not occur in
  the source.
- Prefer the shortest exact quotation that identifies the relevant place,
  person, court, office, or event. Preserve every character exactly,
  including footnote numbers and editorial markers. If such markers make a
  long quotation difficult to copy exactly, choose a shorter exact substring
  that avoids them.

place_LLM_knowledge_reason:
- Give one concise English sentence explaining why that place applies to the
  transaction.

place_LLM_knowledge_confidence:
- Return a JSON number from 0 through 1 when a place is resolved.
- Calibrate it to both the historical identification and its connection to
  the specific monetary event.

If the place cannot be justified:
- place, quote, confidence, and reason = "null";
- place_LLM_knowledge_evidence_type = "none".
- Do not explain the non-answer in place_LLM_knowledge_reason.

When need_place is false:
- place, quote, confidence, and reason = "null";
- place_LLM_knowledge_evidence_type = "not_sent".

======================================================================
C. OUTPUT DISCIPLINE
======================================================================

- Follow the supplied JSON schema exactly.
- Return one result per input item, with no omissions or duplicates.
- Do not alter monetary_index.
- Use the literal string "null", not JSON null, for absent output values.
- Use the evidence-type string "none" only for a requested but unresolved
  dimension.
- Use "not_sent" only when the corresponding need flag is false.
- Never return a confidence number when the corresponding value is "null".
""".strip()

EVIDENCE_TYPES = [
    "explicit_text",
    "header",
    "event_inference",
    "reign_inference",
    "biographical_proxy",
    "none",
    "not_sent",
]

CONFIDENCE_SCHEMA = {
    "anyOf": [
        {"type": "number", "minimum": 0, "maximum": 1},
        {"type": "string", "enum": ["null"]},
    ]
}

RESULT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "monetary_index": {"type": "integer"},
        "year_of_transaction_approximate_LLM_knowledge_Arabic": {"type": "string"},
        "year_of_transaction_approximate_LLM_knowledge_in_digits": {"type": "string"},
        "year_LLM_knowledge_evidence_type": {
            "type": "string", "enum": EVIDENCE_TYPES
        },
        "year_LLM_knowledge_evidence_quote": {"type": "string"},
        "year_LLM_knowledge_confidence": CONFIDENCE_SCHEMA,
        "year_LLM_knowledge_reason": {"type": "string"},
        "place_of_transaction_approximate_LLM_knowledge_Arabic": {"type": "string"},
        "place_LLM_knowledge_evidence_type": {
            "type": "string", "enum": EVIDENCE_TYPES
        },
        "place_LLM_knowledge_evidence_quote": {"type": "string"},
        "place_LLM_knowledge_confidence": CONFIDENCE_SCHEMA,
        "place_LLM_knowledge_reason": {"type": "string"},
    },
    "required": [
        "monetary_index",
        "year_of_transaction_approximate_LLM_knowledge_Arabic",
        "year_of_transaction_approximate_LLM_knowledge_in_digits",
        "year_LLM_knowledge_evidence_type",
        "year_LLM_knowledge_evidence_quote",
        "year_LLM_knowledge_confidence",
        "year_LLM_knowledge_reason",
        "place_of_transaction_approximate_LLM_knowledge_Arabic",
        "place_LLM_knowledge_evidence_type",
        "place_LLM_knowledge_evidence_quote",
        "place_LLM_knowledge_confidence",
        "place_LLM_knowledge_reason",
    ],
    "additionalProperties": False,
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "name": "transaction_llm_knowledge_time_place_results",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "results": {"type": "array", "items": RESULT_ITEM_SCHEMA}
        },
        "required": ["results"],
        "additionalProperties": False,
    },
}

YEAR_OUTPUT_FIELDS = [
    "year_of_transaction_approximate_LLM_knowledge_Arabic",
    "year_of_transaction_approximate_LLM_knowledge_in_digits",
    "year_LLM_knowledge_evidence_type",
    "year_LLM_knowledge_evidence_quote",
    "year_LLM_knowledge_confidence",
    "year_LLM_knowledge_reason",
]
PLACE_OUTPUT_FIELDS = [
    "place_of_transaction_approximate_LLM_knowledge_Arabic",
    "place_LLM_knowledge_evidence_type",
    "place_LLM_knowledge_evidence_quote",
    "place_LLM_knowledge_confidence",
    "place_LLM_knowledge_reason",
]
FINAL_GENERATED_FIELDS = set(YEAR_OUTPUT_FIELDS + PLACE_OUTPUT_FIELDS)

print("Prompt version:", PROMPT_VERSION)
print("Prompt SHA-256:", hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest())

# %%
# =============================================================================
# GENERAL HELPERS
# =============================================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=indent)
        f.write("\n")
    temp.replace(path)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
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
        return value.strip() == "" or value.strip().lower() in {
            "null", "none", "nan"
        }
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
    return json.dumps(value, ensure_ascii=False)


def normalize_model_string(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"Expected a string, received {type(value).__name__}")
    stripped = value.strip()
    return NULL_STRING if stripped.lower() in {"", "null", "nan"} else stripped


def normalize_confidence(value: Any) -> float | str:
    if isinstance(value, str):
        if value.strip().lower() == "null":
            return NULL_STRING
        raise TypeError("Confidence string must be the literal 'null'")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Confidence must be a number or the string 'null'")
    result = float(value)
    if not 0 <= result <= 1:
        raise ValueError("Confidence must be between 0 and 1")
    return result


def normalize_numeric_year(value: Any) -> tuple[str, list[str]]:
    raw = normalize_model_string(value)
    if raw == NULL_STRING:
        return NULL_STRING, []
    repairs: list[str] = []
    converted = raw.translate(ARABIC_DIGIT_TRANSLATION).strip()
    if converted != raw:
        repairs.append("converted Arabic/Persian digits to ASCII")
    cleaned = converted.strip(' "\'')
    cleaned = re.sub(r"^\s*(?:سنة|عام)\s+", "", cleaned)
    cleaned = re.sub(
        r"\s*(?:هـ|ه|AH|A\.H\.)\s*$", "", cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if DIGIT_YEAR_RE.fullmatch(cleaned):
        if cleaned != raw:
            repairs.append("removed a simple year wrapper")
        return cleaned, repairs
    simple_multi = re.fullmatch(
        r"[0-9]{1,4}(?:\s*(?:[-–—/;,،]|\b(?:إلى|الى|و)\b)\s*[0-9]{1,4})+",
        cleaned,
    )
    if simple_multi:
        numbers = [int(x) for x in re.findall(r"[0-9]{1,4}", cleaned)]
        repairs.append("selected latest year from a simple range/list")
        return str(max(numbers)), repairs
    return converted, repairs


def clean_head_for_llm(obj: dict[str, Any]) -> dict[str, str]:
    raw_head = obj.get("head")
    if not isinstance(raw_head, dict):
        return {}
    numbered: list[tuple[int, str, str]] = []
    for key, value in raw_head.items():
        match = HEADER_KEY_RE.fullmatch(str(key))
        if not match or is_missing(value):
            continue
        text = scalar_to_string_or_null(value)
        if text != NULL_STRING:
            numbered.append((int(match.group(1)), str(key), text))
    numbered.sort(key=lambda row: row[0])
    return {key: text for _, key, text in numbered}


def header_values(head: dict[str, str]) -> list[str]:
    return [value for value in head.values() if value.strip()]


# Include combining marks inside a token so fully vocalized words are not
# split into one-letter pieces before the marks are removed.
ARABIC_WORD_RE = re.compile(
    r"[\u0610-\u061A\u0621-\u063A\u0641-\u065F"
    r"\u066E-\u06D3\u06D6-\u06ED\u06FA-\u06FF]+"
)
ARABIC_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)
# These two Devanagari look-alikes occurred inside otherwise Arabic forms
# of درهم in the source annotations. They are normalized for matching only;
# every recovered locator is still sliced verbatim from txt.
ARABIC_HOMOGLYPH_TRANSLATION = str.maketrans({"द": "د", "र": "ر"})
LOCATOR_CONTEXT_TOKENS = 18

MONETARY_TOKEN_SUBSTRINGS = (
    "دينار", "دنانير", "درهم", "دراهم", "دراهيم",
    "فلس", "فلوس", "قيراط", "قراريط", "اوقي",
    "مثقال", "مثاقيل", "دانق", "دوانيق",
    "مجيدي", "غروش", "قرش",
)
MONETARY_METAL_TOKENS = {
    "ذهب", "الذهب", "ذهبا", "بالذهب",
    "فضة", "الفضة", "فضه", "الفضه",
}


def normalize_arabic_token(token: str) -> str:
    normalized = unicodedata.normalize("NFKC", token)
    normalized = ARABIC_DIACRITICS_RE.sub("", normalized)
    return normalized.translate(
        str.maketrans(
            {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ـ": ""}
        )
    )


def arabic_tokens_with_spans(text: str) -> list[tuple[str, int, int]]:
    tokens: list[tuple[str, int, int]] = []
    matching_text = text.translate(ARABIC_HOMOGLYPH_TRANSLATION)
    for match in ARABIC_WORD_RE.finditer(matching_text):
        normalized = normalize_arabic_token(match.group(0))
        if normalized:
            tokens.append((normalized, match.start(), match.end()))
    return tokens


def is_strong_monetary_token(token: str) -> bool:
    if token in MONETARY_METAL_TOKENS:
        return True
    if "فلسف" in token:
        return False
    return any(part in token for part in MONETARY_TOKEN_SUBSTRINGS)


def is_unambiguous_currency_token(token: str) -> bool:
    return (
        len(token) >= 4
        and token not in MONETARY_METAL_TOKENS
        and is_strong_monetary_token(token)
    )


def expand_source_token_window(
    source: str,
    source_tokens: list[tuple[str, int, int]],
    start_token: int,
    end_token: int,
    *,
    context_tokens: int = LOCATOR_CONTEXT_TOKENS,
) -> str:
    expanded_start = max(0, start_token - context_tokens)
    expanded_end = min(len(source_tokens), end_token + context_tokens)
    start_char = source_tokens[expanded_start][1]
    end_char = source_tokens[expanded_end - 1][2]
    return source[start_char:end_char]


TOKEN_SEQUENCE_SEPARATOR = "\x1f"


def build_token_sequence_index(
    tokens: list[tuple[str, int, int]],
) -> tuple[str, dict[int, int]]:
    words = [token for token, _, _ in tokens]
    joined = (
        TOKEN_SEQUENCE_SEPARATOR
        + TOKEN_SEQUENCE_SEPARATOR.join(words)
        + TOKEN_SEQUENCE_SEPARATOR
    )
    separator_to_token: dict[int, int] = {}
    cursor = 0
    for token_index, word in enumerate(words):
        separator_to_token[cursor] = token_index
        cursor += len(word) + 1
    return joined, separator_to_token


def find_token_sequence_starts(
    joined_source: str,
    separator_to_token: dict[int, int],
    wanted: list[str],
) -> list[int]:
    needle = (
        TOKEN_SEQUENCE_SEPARATOR
        + TOKEN_SEQUENCE_SEPARATOR.join(wanted)
        + TOKEN_SEQUENCE_SEPARATOR
    )
    starts: list[int] = []
    search_from = 0
    while True:
        character_start = joined_source.find(needle, search_from)
        if character_start < 0:
            break
        token_start = separator_to_token.get(character_start)
        if token_start is not None:
            starts.append(token_start)
        search_from = character_start + 1
    return starts


def recover_unique_arabic_span(
    query: str,
    sources: list[tuple[str, str]],
    *,
    max_edge_drop: int = 2,
    min_tokens: int = 3,
) -> tuple[str | None, str | None]:
    """Return a unique near-verbatim Arabic span sliced from its source.

    Matching ignores punctuation, whitespace, isolated footnote digits,
    Arabic diacritics, and common alif/ya Unicode variants. At most two
    query words may be dropped from either edge. Ambiguous matches fail.
    """
    query_tokens = arabic_tokens_with_spans(query)
    if len(query_tokens) < min_tokens:
        return None, None

    tokenized_sources = []
    for source_name, source in sources:
        source_tokens = arabic_tokens_with_spans(source)
        joined_source, separator_to_token = build_token_sequence_index(
            source_tokens
        )
        tokenized_sources.append((
            source_name,
            source,
            source_tokens,
            joined_source,
            separator_to_token,
        ))
    matches: list[tuple[int, int, str, int, int, str, int, int]] = []
    original_count = len(query_tokens)

    for left_drop in range(max_edge_drop + 1):
        for right_drop in range(max_edge_drop + 1):
            stop = original_count - right_drop if right_drop else original_count
            wanted = [
                token for token, _, _ in query_tokens[left_drop:stop]
            ]
            if len(wanted) < min_tokens or len(wanted) / original_count < 0.60:
                continue
            width = len(wanted)
            for (
                source_name,
                source,
                source_tokens,
                joined_source,
                separator_to_token,
            ) in tokenized_sources:
                for start_index in find_token_sequence_starts(
                    joined_source, separator_to_token, wanted
                ):
                    start_char = source_tokens[start_index][1]
                    end_char = source_tokens[start_index + width - 1][2]
                    matches.append(
                        (
                            width,
                            left_drop + right_drop,
                            source_name,
                            start_char,
                            end_char,
                            source[start_char:end_char],
                            left_drop,
                            right_drop,
                        )
                    )

    if not matches:
        return None, None
    best_width = max(match[0] for match in matches)
    best_drop = min(match[1] for match in matches if match[0] == best_width)
    best = [
        match for match in matches
        if match[0] == best_width and match[1] == best_drop
    ]
    unique_spans = {
        (
            source_name, start_char, end_char, recovered,
            left_drop, right_drop,
        )
        for (
            _, _, source_name, start_char, end_char, recovered,
            left_drop, right_drop,
        ) in best
    }
    if len(unique_spans) != 1:
        return None, None
    (
        source_name, _, _, recovered, left_drop, right_drop
    ) = next(iter(unique_spans))
    detail = (
        f"unique Arabic-token match in {source_name}; "
        f"dropped {left_drop} leading and {right_drop} trailing token(s)"
    )
    return recovered, detail


def recover_monetary_anchor_locator(
    query: str, source: str
) -> tuple[str | None, str | None]:
    """Recover around a monetary token only when its context is safe."""
    query_tokens = arabic_tokens_with_spans(query)
    source_tokens = arabic_tokens_with_spans(source)
    if not query_tokens or not source_tokens:
        return None, None

    source_positions: dict[str, list[int]] = {}
    for position, (token, _, _) in enumerate(source_tokens):
        source_positions.setdefault(token, []).append(position)

    runs: list[dict[str, Any]] = []
    for query_position, (token, _, _) in enumerate(query_tokens):
        if not is_strong_monetary_token(token):
            continue
        positions = source_positions.get(token, [])
        for source_position in positions:
            left = 0
            while (
                query_position - left - 1 >= 0
                and source_position - left - 1 >= 0
                and query_tokens[query_position - left - 1][0]
                == source_tokens[source_position - left - 1][0]
            ):
                left += 1
            right = 0
            while (
                query_position + right + 1 < len(query_tokens)
                and source_position + right + 1 < len(source_tokens)
                and query_tokens[query_position + right + 1][0]
                == source_tokens[source_position + right + 1][0]
            ):
                right += 1
            query_start = query_position - left
            source_start = source_position - left
            run_length = left + 1 + right
            runs.append({
                "run_length": run_length,
                "query_start": query_start,
                "query_end": query_start + run_length,
                "source_start": source_start,
                "source_end": source_start + run_length,
                "anchor_token": token,
                "anchor_source_count": len(positions),
            })

    if not runs:
        return None, None
    best_length = max(run["run_length"] for run in runs)
    best = [run for run in runs if run["run_length"] == best_length]
    source_starts = {run["source_start"] for run in best}
    query_sequences = {
        tuple(
            token for token, _, _ in query_tokens[
                run["query_start"]:run["query_end"]
            ]
        )
        for run in best
    }

    unique_position = len(source_starts) == 1
    unique_single_anchor = (
        best_length == 1
        and all(
            run["anchor_source_count"] == 1
            and is_unambiguous_currency_token(run["anchor_token"])
            for run in best
        )
    )
    if unique_position and (best_length >= 3 or unique_single_anchor):
        chosen = min(best, key=lambda run: run["source_start"])
        recovered = expand_source_token_window(
            source,
            source_tokens,
            chosen["source_start"],
            chosen["source_end"],
        )
        return (
            recovered,
            "unique monetary-anchor context "
            f"({best_length} matching token(s))",
        )

    equivalent_duplicate = (
        len(source_starts) > 1
        and len(query_sequences) == 1
        and best_length >= 20
        and best_length / len(query_tokens) >= 0.60
    )
    if equivalent_duplicate:
        chosen = min(best, key=lambda run: run["source_start"])
        recovered = expand_source_token_window(
            source,
            source_tokens,
            chosen["source_start"],
            chosen["source_end"],
        )
        return (
            recovered,
            "equivalent repeated monetary context "
            f"({len(source_starts)} matching passages)",
        )
    return None, None


def token_has_stem(token: str, stems: tuple[str, ...]) -> bool:
    candidates = {token}
    if len(token) > 2 and token[0] in "وفبكل":
        candidates.add(token[1:])
    candidates.update(
        candidate[2:]
        for candidate in list(candidates)
        if len(candidate) > 4 and candidate.startswith("ال")
    )
    return any(
        candidate.startswith(stem)
        for candidate in candidates
        for stem in stems
    )


def has_implicit_monetary_signal(
    query_tokens: list[tuple[str, int, int]]
) -> bool:
    words = [token for token, _, _ in query_tokens]
    has_amount = any(
        token_has_stem(
            word,
            ("الف", "الاف", "مائ", "مئة", "مليون", "خمسم"),
        )
        for word in words
    )
    has_payment = any(
        token_has_stem(
            word,
            ("اعط", "فرض", "امر", "دفع", "وهب", "وصل", "فرق", "حمل"),
        )
        for word in words
    )
    has_debt = (
        any(token_has_stem(word, ("دين",)) for word in words)
        and any(token_has_stem(word, ("قض",)) for word in words)
    )
    return (has_amount and has_payment) or has_debt


def recover_implicit_transaction_locator(
    query: str, source: str
) -> tuple[str | None, str | None]:
    """Recover a unique high-coverage payment/debt passage without a unit."""
    query_tokens = arabic_tokens_with_spans(query)
    source_tokens = arabic_tokens_with_spans(source)
    if (
        len(query_tokens) < 8
        or not source_tokens
        or not has_implicit_monetary_signal(query_tokens)
    ):
        return None, None

    query_words = [token for token, _, _ in query_tokens]
    source_words = [token for token, _, _ in source_tokens]
    match = difflib.SequenceMatcher(
        None, query_words, source_words, autojunk=False
    ).find_longest_match()
    if match.size < 8 or match.size / len(query_words) < 0.70:
        return None, None
    wanted = source_words[match.b:match.b + match.size]
    occurrences = [
        start
        for start in range(len(source_words) - match.size + 1)
        if source_words[start:start + match.size] == wanted
    ]
    if len(occurrences) != 1:
        return None, None
    recovered = expand_source_token_window(
        source,
        source_tokens,
        match.b,
        match.b + match.size,
    )
    return (
        recovered,
        "unique high-coverage implicit payment/debt context "
        f"({match.size}/{len(query_words)} matching tokens)",
    )


def recover_transaction_locator(
    exact_phrase: str, txt: str
) -> tuple[str | None, str | None]:
    """Recover a transaction locator only when it has one source match."""
    if exact_phrase in txt:
        return exact_phrase, "exact"

    stripped = exact_phrase.strip()
    if stripped:
        pieces = re.split(r"(\s+)", stripped)
        whitespace_pattern = "".join(
            r"\s+" if piece.isspace() else re.escape(piece)
            for piece in pieces
            if piece
        )
        whitespace_matches = list(re.finditer(whitespace_pattern, txt))
        if len(whitespace_matches) == 1:
            return (
                whitespace_matches[0].group(0),
                "unique match after normalizing whitespace",
            )

    recovered, detail = recover_unique_arabic_span(
        exact_phrase, [("txt", txt)], max_edge_drop=2, min_tokens=3
    )
    if recovered is not None:
        return recovered, detail

    recovered, detail = recover_monetary_anchor_locator(exact_phrase, txt)
    if recovered is not None:
        return recovered, detail

    return recover_implicit_transaction_locator(exact_phrase, txt)


def iter_objects(data: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for position, (object_id, obj) in enumerate(data.items()):
        if MAX_OBJECTS is not None and position >= MAX_OBJECTS:
            break
        if isinstance(obj, dict):
            yield object_id, obj


def get_monetary_list(obj: dict[str, Any]) -> list[Any]:
    ann = obj.get("ann")
    if not isinstance(ann, dict):
        return []
    monetary_info = ann.get("monetary_info")
    return monetary_info if isinstance(monetary_info, list) else []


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
    serialized = json.dumps(
        request["body"], ensure_ascii=False, separators=(",", ":")
    )
    return len(ENCODING.encode(serialized))


def make_response_request(custom_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    # No tools are supplied. In particular, web search is not available.
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": MODEL,
            "instructions": SYSTEM_PROMPT,
            "input": json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ),
            "reasoning": {"effort": REASONING_EFFORT},
            "text": {"format": RESPONSE_FORMAT},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False,
        },
    }


def not_sent_year_result() -> dict[str, Any]:
    return {
        "year_of_transaction_approximate_LLM_knowledge_Arabic": NULL_STRING,
        "year_of_transaction_approximate_LLM_knowledge_in_digits": NULL_STRING,
        "year_LLM_knowledge_evidence_type": "not_sent",
        "year_LLM_knowledge_evidence_quote": NULL_STRING,
        "year_LLM_knowledge_confidence": NULL_STRING,
        "year_LLM_knowledge_reason": NULL_STRING,
    }


def none_year_result() -> dict[str, Any]:
    result = not_sent_year_result()
    result["year_LLM_knowledge_evidence_type"] = "none"
    return result


def not_sent_place_result() -> dict[str, Any]:
    return {
        "place_of_transaction_approximate_LLM_knowledge_Arabic": NULL_STRING,
        "place_LLM_knowledge_evidence_type": "not_sent",
        "place_LLM_knowledge_evidence_quote": NULL_STRING,
        "place_LLM_knowledge_confidence": NULL_STRING,
        "place_LLM_knowledge_reason": NULL_STRING,
    }


def none_place_result() -> dict[str, Any]:
    result = not_sent_place_result()
    result["place_LLM_knowledge_evidence_type"] = "none"
    return result


def record_key(object_id: str, monetary_index: int) -> str:
    return json.dumps(
        [object_id, monetary_index], ensure_ascii=False, separators=(",", ":")
    )


def append_generated_fields(
    original_mi: dict[str, Any], generated: dict[str, Any]
) -> dict[str, Any]:
    # Remove stale copies, preserve every unrelated field and its order,
    # then append all new year fields followed by all new place fields.
    result = {
        key: deepcopy(value)
        for key, value in original_mi.items()
        if key not in FINAL_GENERATED_FIELDS
    }
    for field in YEAR_OUTPUT_FIELDS + PLACE_OUTPUT_FIELDS:
        result[field] = generated[field]
    return result

# %%
# =============================================================================
# BUILD REQUEST FILES, REQUEST MAP, AND RESUMABLE MANIFEST
# =============================================================================

if not INPUT_JSON.exists():
    raise FileNotFoundError(
        f"Input JSON not found: {INPUT_JSON}\nEdit INPUT_JSON in configuration."
    )

input_hash = sha256_file(INPUT_JSON)
prompt_hash = sha256_text(SYSTEM_PROMPT)
format_hash = sha256_text(
    json.dumps(RESPONSE_FORMAT, sort_keys=True, ensure_ascii=False)
)

with INPUT_JSON.open("r", encoding="utf-8") as f:
    source_data = json.load(f)
if not isinstance(source_data, dict):
    raise TypeError("The top level of INPUT_JSON must be a JSON object.")

identity = {
    "run_id": RUN_ID,
    "input_sha256": input_hash,
    "prompt_sha256": prompt_hash,
    "response_format_sha256": format_hash,
    "prompt_version": PROMPT_VERSION,
    "model": MODEL,
    "reasoning_effort": REASONING_EFFORT,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "request_builder_version": REQUEST_BUILDER_VERSION,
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
            "Existing RUN_ID belongs to a different input/prompt/config.\n"
            "Choose a new RUN_ID or restore the original settings.\n" + details
        )
    request_map = load_json(REQUEST_MAP_FILE)
    print("Existing compatible run loaded; requests were not rebuilt.")
    print("Requests:", manifest["totals"]["llm_requests"])
    print("LLM monetary items:", manifest["totals"]["llm_items"])
else:
    build_errors: list[dict[str, Any]] = []
    locator_repairs: list[dict[str, Any]] = []
    oversized_items: list[dict[str, Any]] = []
    request_map: dict[str, dict[str, Any]] = {}
    requests: list[dict[str, Any]] = []

    total_monetary_items = 0
    year_dimensions_requested = 0
    place_dimensions_requested = 0
    completely_not_sent_items = 0
    request_sequence = 0

    for object_id, obj in iter_objects(source_data):
        txt_raw = obj.get("txt", "")
        txt = txt_raw if isinstance(txt_raw, str) else scalar_to_string_or_null(txt_raw)
        if txt == NULL_STRING:
            txt = ""
        head = clean_head_for_llm(obj)
        pending_items: list[dict[str, Any]] = []

        for idx, mi in enumerate(get_monetary_list(obj)):
            total_monetary_items += 1
            if not isinstance(mi, dict):
                build_errors.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "error": "monetary_info item is not an object",
                    "value_type": type(mi).__name__,
                })
                continue

            need_year = is_missing(
                mi.get("year_of_transaction_approximate_Arabic")
            )
            need_place = is_missing(
                mi.get("place_of_transaction_approximate_Arabic")
            )
            year_dimensions_requested += int(need_year)
            place_dimensions_requested += int(need_place)

            if not need_year and not need_place:
                completely_not_sent_items += 1
                continue

            exact_phrase = scalar_to_string_or_null(
                mi.get("exact_phrase_in_text_Arabic")
            )
            if exact_phrase == NULL_STRING:
                build_errors.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "error": "missing exact_phrase_in_text_Arabic; item not submitted",
                })
                continue

            if exact_phrase not in txt:
                original_exact_phrase = exact_phrase
                recovered_phrase, repair_method = recover_transaction_locator(
                    exact_phrase, txt
                )
                if recovered_phrase is None:
                    build_errors.append({
                        "object_id": object_id,
                        "monetary_index": idx,
                        "error": (
                            "exact_phrase_in_text_Arabic is not a verbatim "
                            "substring of txt and could not be uniquely recovered"
                        ),
                    })
                    continue
                exact_phrase = recovered_phrase
                locator_repairs.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "repair_method": repair_method,
                    "original_exact_phrase_in_text_Arabic": original_exact_phrase,
                    "recovered_exact_phrase_in_text_Arabic": exact_phrase,
                })

            if not txt and not head:
                build_errors.append({
                    "object_id": object_id,
                    "monetary_index": idx,
                    "error": "missing both txt and usable headers; item not submitted",
                })
                continue

            pending_items.append({
                "monetary_index": idx,
                "need_year": need_year,
                "need_place": need_place,
                "exact_phrase_in_text_Arabic": exact_phrase,
            })

        queue = [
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
                "head_sha256": sha256_text(json.dumps(
                    head, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":")
                )),
            }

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
                f"Single request line is {len(encoded):,} bytes, exceeding "
                f"configured limit {MAX_BATCH_FILE_BYTES:,}."
            )
        exceeds_count = len(current_lines) >= MAX_REQUESTS_PER_BATCH_FILE
        exceeds_bytes = current_bytes + len(encoded) > MAX_BATCH_FILE_BYTES
        if current_lines and (exceeds_count or exceeds_bytes):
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
        "batches": batch_records,
        "totals": {
            "source_objects": sum(1 for _ in iter_objects(source_data)),
            "monetary_items": total_monetary_items,
            "year_dimensions_requested": year_dimensions_requested,
            "place_dimensions_requested": place_dimensions_requested,
            "completely_not_sent_items": completely_not_sent_items,
            "llm_requests": len(requests),
            "llm_items": llm_items,
            "oversized_items": len(oversized_items),
            "build_errors": len(build_errors),
            "transaction_locator_repairs": len(locator_repairs),
            "estimated_input_tokens": total_estimated_input_tokens,
        },
    }

    atomic_write_json(REQUEST_MAP_FILE, request_map)
    atomic_write_json(OVERSIZED_FILE, oversized_items)
    write_csv_rows(BUILD_ERRORS_FILE, build_errors)
    write_csv_rows(LOCATOR_REPAIRS_FILE, locator_repairs)
    atomic_write_json(MANIFEST_FILE, manifest)

    print("New run prepared successfully.")
    print("Monetary items:", total_monetary_items)
    print("Requested year dimensions:", year_dimensions_requested)
    print("Requested place dimensions:", place_dimensions_requested)
    print("LLM items:", llm_items)
    print("Grouped requests:", len(requests))
    print("Batch request files:", len(batch_records))
    print("Oversized items not submitted:", len(oversized_items))
    print("Build errors:", len(build_errors))
    print("Transaction locators safely repaired:", len(locator_repairs))

# %%
# =============================================================================
# TOKEN AND COST ESTIMATE — INSPECT BEFORE SUBMISSION
# =============================================================================

manifest = load_json(MANIFEST_FILE)
estimated_input = int(manifest["totals"]["estimated_input_tokens"])
estimated_output = (
    int(manifest["totals"]["llm_items"]) * ESTIMATED_OUTPUT_TOKENS_PER_ITEM
)
estimated_cost = (
    estimated_input / 1_000_000 * BATCH_INPUT_PRICE_PER_MILLION
    + estimated_output / 1_000_000 * BATCH_OUTPUT_PRICE_PER_MILLION
)

print("Estimated Batch input tokens:", f"{estimated_input:,}")
print("Assumed output tokens:", f"{estimated_output:,}")
print("Estimated Batch cost:", f"${estimated_cost:,.2f}")
print("Batch files:", len(manifest["batches"]))
for i, record in enumerate(manifest["batches"]):
    print(
        f"  {i:04d}: {record['request_count']:,} requests; "
        f"{record['request_bytes'] / (1024**2):.2f} MB"
    )

if YOUR_BATCH_QUEUE_LIMIT_TOKENS is not None:
    if estimated_input > YOUR_BATCH_QUEUE_LIMIT_TOKENS:
        print(
            "WARNING: estimated queued tokens exceed your configured limit. "
            "Submit files in waves and wait for capacity to clear."
        )
    else:
        print("Estimated queued tokens are within configured limit.")

print("\nNo web-search or other tool is present in any request body.")
print("Review the pilot and estimate before running the next cell.")

# %% [markdown]
# ## Submit request files
#
# This cell is idempotent for the current run: it skips request files that
# already have a recorded Batch ID. Run it only after inspecting the pilot and
# cost estimate.

# %%
# =============================================================================
# IDEMPOTENT BATCH SUBMISSION
# =============================================================================

manifest = load_json(MANIFEST_FILE)

for batch_record in manifest["batches"]:
    if batch_record.get("batch_id"):
        print("Already submitted:", batch_record["batch_id"])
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

# %% [markdown]
# ## Refresh statuses and download results
#
# Re-run this cell whenever you want to check progress. It downloads successful
# output files and Batch error files without overwriting existing downloads.

# %%
# =============================================================================
# REFRESH BATCHES AND DOWNLOAD OUTPUT/ERROR FILES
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
    batch_record["request_counts"] = sdk_to_plain(
        getattr(batch, "request_counts", None)
    )
    batch_record["usage"] = sdk_to_plain(getattr(batch, "usage", None))
    status_counts[batch.status] = status_counts.get(batch.status, 0) + 1

    if batch_record["output_file_id"]:
        output_path = (
            OUTPUTS_DIR / f"batch_output_{batch_number:04d}_{batch_id}.jsonl"
        )
        download_openai_file(batch_record["output_file_id"], output_path)
        batch_record["output_path"] = str(output_path)

    if batch_record["error_file_id"]:
        error_path = (
            ERROR_FILES_DIR / f"batch_errors_{batch_number:04d}_{batch_id}.jsonl"
        )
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

usage_rows = [
    record.get("usage") for record in manifest["batches"] if record.get("usage")
]
if usage_rows:
    actual_input = sum(int(row.get("input_tokens", 0) or 0) for row in usage_rows)
    actual_output = sum(int(row.get("output_tokens", 0) or 0) for row in usage_rows)
    actual_reasoning = sum(
        int((row.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        for row in usage_rows
    )
    actual_cost = (
        actual_input / 1_000_000 * BATCH_INPUT_PRICE_PER_MILLION
        + actual_output / 1_000_000 * BATCH_OUTPUT_PRICE_PER_MILLION
    )
    print("Actual input tokens:", f"{actual_input:,}")
    print("Actual output tokens:", f"{actual_output:,}")
    print("Reasoning tokens included in output:", f"{actual_reasoning:,}")
    print("Estimated actual Batch cost:", f"${actual_cost:,.2f}")

# %%
# =============================================================================
# OUTPUT EXTRACTION AND VALIDATION HELPERS
# =============================================================================

def extract_response_output_text(result_line: dict[str, Any]) -> str:
    if result_line.get("error"):
        raise RuntimeError(f"Batch request error: {result_line['error']}")
    wrapper = result_line.get("response")
    if not isinstance(wrapper, dict):
        raise RuntimeError("Missing response object")
    if wrapper.get("status_code") != 200:
        raise RuntimeError(
            f"HTTP status {wrapper.get('status_code')}: {wrapper}"
        )
    body = wrapper.get("body")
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
    refusals: list[str] = []
    for output_item in output:
        if not isinstance(output_item, dict) or output_item.get("type") != "message":
            continue
        for part in output_item.get("content", []):
            if not isinstance(part, dict):
                continue
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif part.get("type") == "refusal":
                refusals.append(str(part.get("refusal", "")))
    if refusals:
        raise RuntimeError("Model refusal: " + " ".join(refusals))
    if not text_parts:
        raise RuntimeError("No output_text content found")
    return "".join(text_parts)


def occurs_in(value: str, source: str) -> bool:
    return value != NULL_STRING and value in source


def occurs_in_headers(value: str, head: dict[str, str]) -> bool:
    return value != NULL_STRING and any(value in x for x in header_values(head))


def quote_occurs_in_source(quote: str, txt: str, head: dict[str, str]) -> bool:
    return occurs_in(quote, txt) or occurs_in_headers(quote, head)


def candidate_quote_sources(
    evidence_type: str, txt: str, head: dict[str, str]
) -> list[tuple[str, str]]:
    headers = [(f"header:{key}", value) for key, value in head.items()]
    if evidence_type == "explicit_text":
        return [("txt", txt)]
    if evidence_type == "header":
        return headers
    return [("txt", txt), *headers]


def quote_occurs_in_candidates(
    quote: str, sources: list[tuple[str, str]]
) -> bool:
    return quote != NULL_STRING and any(quote in source for _, source in sources)


def recover_verbatim_quote(
    quote: str,
    sources: list[tuple[str, str]],
    *,
    max_edge_drop: int = 2,
    min_tokens: int = 3,
) -> tuple[str | None, str | None]:
    """Recover only a unique, near-verbatim Arabic span from the source.

    Matching ignores punctuation, whitespace, editorial quotation marks,
    isolated footnote digits, Arabic diacritics, and a maximum of two words
    mistakenly added or changed at either edge. The returned value is always
    sliced from the original source, so it is a genuine verbatim quotation.
    """
    if quote == NULL_STRING:
        return None, None
    recovered, detail = recover_unique_arabic_span(
        quote,
        sources,
        max_edge_drop=max_edge_drop,
        min_tokens=min_tokens,
    )
    if recovered is None:
        return None, None
    return recovered, f"recovered a verbatim quote via {detail}"


REQUESTED_EVIDENCE_TYPES = {
    "explicit_text", "header", "event_inference", "reign_inference",
    "biographical_proxy", "none"
}


def validate_year_dimension(
    item: dict[str, Any], *, txt: str, head: dict[str, str]
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    errors: list[str] = []
    repairs: list[str] = []
    try:
        year_ar = normalize_model_string(
            item["year_of_transaction_approximate_LLM_knowledge_Arabic"]
        )
        year_digits, digit_repairs = normalize_numeric_year(
            item["year_of_transaction_approximate_LLM_knowledge_in_digits"]
        )
        repairs.extend(digit_repairs)
        evidence_type = normalize_model_string(
            item["year_LLM_knowledge_evidence_type"]
        )
        quote = normalize_model_string(
            item["year_LLM_knowledge_evidence_quote"]
        )
        confidence = normalize_confidence(
            item["year_LLM_knowledge_confidence"]
        )
        reason = normalize_model_string(item["year_LLM_knowledge_reason"])
    except Exception as exc:
        return None, [f"year field/type error: {exc}"], repairs

    if evidence_type not in REQUESTED_EVIDENCE_TYPES:
        errors.append(f"invalid requested year evidence type={evidence_type!r}")

    if evidence_type == "none":
        if (
            any(x != NULL_STRING for x in [year_ar, year_digits, quote, reason])
            or confidence != NULL_STRING
        ):
            repairs.append(
                "canonicalized year evidence type none to null side fields"
            )
        return none_year_result(), [], repairs
    else:
        sources = candidate_quote_sources(evidence_type, txt, head)
        if not quote_occurs_in_candidates(quote, sources):
            if evidence_type == "explicit_text" and occurs_in(year_ar, txt):
                quote = year_ar
                repairs.append(
                    "used the verbatim explicit year value as its evidence quote"
                )
            elif evidence_type == "header" and occurs_in_headers(year_ar, head):
                quote = year_ar
                repairs.append(
                    "used the verbatim header year value as its evidence quote"
                )
            else:
                recovered, repair = recover_verbatim_quote(quote, sources)
                if recovered is not None:
                    quote = recovered
                    repairs.append(str(repair))

        if year_ar == NULL_STRING:
            errors.append("resolved year requires Arabic year")
        if year_digits == NULL_STRING or not DIGIT_YEAR_RE.fullmatch(year_digits):
            errors.append("numeric year must contain 1-4 ASCII digits")
        if not quote_occurs_in_candidates(quote, sources):
            errors.append("year evidence quote is not a verbatim source substring")
        if confidence == NULL_STRING:
            errors.append("resolved year requires numeric confidence")
        if reason == NULL_STRING:
            errors.append("resolved year requires an English reason")

        if evidence_type == "explicit_text":
            if not occurs_in(year_ar, txt):
                errors.append("explicit_text Arabic year is not verbatim in txt")
            if not occurs_in(quote, txt):
                errors.append("explicit_text year quote is not verbatim in txt")
        elif evidence_type == "header":
            if not occurs_in_headers(year_ar, head):
                errors.append("header Arabic year is not verbatim in a header")
            if not occurs_in_headers(quote, head):
                errors.append("header year quote is not verbatim in a header")

    if errors:
        return None, errors, repairs
    return {
        "year_of_transaction_approximate_LLM_knowledge_Arabic": year_ar,
        "year_of_transaction_approximate_LLM_knowledge_in_digits": year_digits,
        "year_LLM_knowledge_evidence_type": evidence_type,
        "year_LLM_knowledge_evidence_quote": quote,
        "year_LLM_knowledge_confidence": confidence,
        "year_LLM_knowledge_reason": reason,
    }, [], repairs


def validate_place_dimension(
    item: dict[str, Any], *, txt: str, head: dict[str, str]
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    errors: list[str] = []
    repairs: list[str] = []
    try:
        place = normalize_model_string(
            item["place_of_transaction_approximate_LLM_knowledge_Arabic"]
        )
        evidence_type = normalize_model_string(
            item["place_LLM_knowledge_evidence_type"]
        )
        quote = normalize_model_string(
            item["place_LLM_knowledge_evidence_quote"]
        )
        confidence = normalize_confidence(
            item["place_LLM_knowledge_confidence"]
        )
        reason = normalize_model_string(item["place_LLM_knowledge_reason"])
    except Exception as exc:
        return None, [f"place field/type error: {exc}"], repairs

    if evidence_type not in REQUESTED_EVIDENCE_TYPES:
        errors.append(f"invalid requested place evidence type={evidence_type!r}")

    if evidence_type == "none":
        if (
            any(x != NULL_STRING for x in [place, quote, reason])
            or confidence != NULL_STRING
        ):
            repairs.append(
                "canonicalized place evidence type none to null side fields"
            )
        return none_place_result(), [], repairs
    else:
        sources = candidate_quote_sources(evidence_type, txt, head)
        if not quote_occurs_in_candidates(quote, sources):
            if evidence_type == "explicit_text" and occurs_in(place, txt):
                quote = place
                repairs.append(
                    "used the verbatim explicit place value as its evidence quote"
                )
            elif evidence_type == "header" and occurs_in_headers(place, head):
                quote = place
                repairs.append(
                    "used the verbatim header place value as its evidence quote"
                )
            else:
                recovered, repair = recover_verbatim_quote(quote, sources)
                if recovered is not None:
                    quote = recovered
                    repairs.append(str(repair))

        if place == NULL_STRING:
            errors.append("resolved place requires a place value")
        if not quote_occurs_in_candidates(quote, sources):
            errors.append("place evidence quote is not a verbatim source substring")
        if confidence == NULL_STRING:
            errors.append("resolved place requires numeric confidence")
        if reason == NULL_STRING:
            errors.append("resolved place requires an English reason")

        if evidence_type == "explicit_text":
            if not occurs_in(place, txt):
                errors.append("explicit_text place is not verbatim in txt")
            if not occurs_in(quote, txt):
                errors.append("explicit_text place quote is not verbatim in txt")
        elif evidence_type == "header":
            if not occurs_in_headers(place, head):
                errors.append("header place is not verbatim in a header")
            if not occurs_in_headers(quote, head):
                errors.append("header place quote is not verbatim in a header")

    if errors:
        return None, errors, repairs
    return {
        "place_of_transaction_approximate_LLM_knowledge_Arabic": place,
        "place_LLM_knowledge_evidence_type": evidence_type,
        "place_LLM_knowledge_evidence_quote": quote,
        "place_LLM_knowledge_confidence": confidence,
        "place_LLM_knowledge_reason": reason,
    }, [], repairs

# %% [markdown]
# ## Merge, validate, audit, and write output
#
# Run this after refreshing statuses. A model result with evidence type `none`
# is a valid scholarly unknown. An API failure, missing result, invalid schema, or
# failed validator is instead recorded as unresolved and included in the retry
# request file. The final complete JSON is written only when no requested
# dimension remains unresolved for technical reasons.

# %%
# =============================================================================
# MERGE VALIDATED RESULTS AND APPEND NEW FIELDS AT THE END
# =============================================================================

manifest = load_json(MANIFEST_FILE)
request_map = load_json(REQUEST_MAP_FILE)
with INPUT_JSON.open("r", encoding="utf-8") as f:
    original_data = json.load(f)
if sha256_file(INPUT_JSON) != manifest["input_sha256"]:
    raise RuntimeError("INPUT_JSON changed after request construction.")

working_data = deepcopy(original_data)
merge_errors: list[dict[str, Any]] = []
batch_error_rows: list[dict[str, Any]] = []
dimension_results: dict[str, dict[str, Any]] = {}
dimension_repairs: dict[str, dict[str, list[str]]] = {}
seen_custom_ids: dict[str, str] = {}
valid_custom_ids: set[str] = set()

def save_merge_error(
    *, custom_id: str | None, category: str, detail: Any,
    object_id: str | None = None, monetary_index: int | None = None,
    dimension: str | None = None, source_file: str | None = None
) -> None:
    merge_errors.append({
        "custom_id": custom_id,
        "category": category,
        "detail": (
            detail if isinstance(detail, str)
            else json.dumps(detail, ensure_ascii=False)
        ),
        "object_id": object_id,
        "monetary_index": monetary_index,
        "dimension": dimension,
        "source_file": source_file,
    })


for batch_record in manifest["batches"]:
    output_path_value = batch_record.get("output_path")
    if not output_path_value:
        continue
    output_path = Path(output_path_value)
    if not output_path.exists():
        continue

    with output_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                result_line = json.loads(line)
            except Exception as exc:
                save_merge_error(
                    custom_id=None, category="invalid_output_jsonl",
                    detail=f"line {line_number}: {exc}",
                    source_file=str(output_path),
                )
                continue

            custom_id = result_line.get("custom_id")
            if not isinstance(custom_id, str):
                save_merge_error(
                    custom_id=None, category="missing_custom_id",
                    detail=f"line {line_number}", source_file=str(output_path),
                )
                continue
            if custom_id not in request_map:
                save_merge_error(
                    custom_id=custom_id, category="unknown_custom_id",
                    detail="Output does not belong to this run",
                    source_file=str(output_path),
                )
                continue
            if custom_id in seen_custom_ids:
                save_merge_error(
                    custom_id=custom_id, category="duplicate_custom_id",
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
                    custom_id=custom_id, category="object_missing_from_input",
                    detail=object_id, source_file=str(output_path),
                )
                continue
            txt_raw = obj.get("txt", "")
            txt = txt_raw if isinstance(txt_raw, str) else scalar_to_string_or_null(txt_raw)
            if txt == NULL_STRING:
                txt = ""
            head = clean_head_for_llm(obj)

            if sha256_text(txt) != meta["text_sha256"]:
                save_merge_error(
                    custom_id=custom_id, category="text_hash_mismatch",
                    detail="Input text differs from request construction",
                    object_id=object_id, source_file=str(output_path),
                )
                continue
            current_head_hash = sha256_text(json.dumps(
                head, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ))
            if current_head_hash != meta["head_sha256"]:
                save_merge_error(
                    custom_id=custom_id, category="head_hash_mismatch",
                    detail="Headers differ from request construction",
                    object_id=object_id, source_file=str(output_path),
                )
                continue

            try:
                parsed = json.loads(extract_response_output_text(result_line))
            except Exception as exc:
                save_merge_error(
                    custom_id=custom_id,
                    category="response_extraction_or_json_error",
                    detail=str(exc), object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            if set(parsed.keys()) != {"results"} or not isinstance(parsed["results"], list):
                save_merge_error(
                    custom_id=custom_id, category="invalid_top_level_schema",
                    detail=parsed, object_id=object_id,
                    source_file=str(output_path),
                )
                continue

            expected_items = {
                int(x["monetary_index"]): x for x in meta["items"]
            }
            returned_items: dict[int, dict[str, Any]] = {}
            for returned in parsed["results"]:
                if not isinstance(returned, dict):
                    save_merge_error(
                        custom_id=custom_id, category="result_item_not_object",
                        detail=returned, object_id=object_id,
                        source_file=str(output_path),
                    )
                    continue
                index = returned.get("monetary_index")
                if not isinstance(index, int):
                    save_merge_error(
                        custom_id=custom_id, category="invalid_monetary_index",
                        detail=returned, object_id=object_id,
                        source_file=str(output_path),
                    )
                    continue
                if index in returned_items:
                    save_merge_error(
                        custom_id=custom_id,
                        category="duplicate_monetary_index_in_response",
                        detail=index, object_id=object_id, monetary_index=index,
                        source_file=str(output_path),
                    )
                    continue
                returned_items[index] = returned

            missing_indices = sorted(set(expected_items) - set(returned_items))
            unexpected_indices = sorted(set(returned_items) - set(expected_items))
            for index in missing_indices:
                save_merge_error(
                    custom_id=custom_id, category="missing_result_item",
                    detail=index, object_id=object_id, monetary_index=index,
                    source_file=str(output_path),
                )
            for index in unexpected_indices:
                save_merge_error(
                    custom_id=custom_id, category="unexpected_result_item",
                    detail=index, object_id=object_id, monetary_index=index,
                    source_file=str(output_path),
                )

            request_is_valid = not missing_indices and not unexpected_indices
            for index, expected in expected_items.items():
                returned = returned_items.get(index)
                if returned is None:
                    request_is_valid = False
                    continue
                key = record_key(object_id, index)
                dimension_results.setdefault(key, {})
                dimension_repairs.setdefault(key, {})

                if expected["need_year"]:
                    result, errors, repairs = validate_year_dimension(
                        returned, txt=txt, head=head
                    )
                    for detail in errors:
                        save_merge_error(
                            custom_id=custom_id, category="year_validation_error",
                            detail=detail, object_id=object_id,
                            monetary_index=index, dimension="year",
                            source_file=str(output_path),
                        )
                    if result is None:
                        request_is_valid = False
                    else:
                        dimension_results[key]["year"] = result
                        dimension_repairs[key]["year"] = repairs

                if expected["need_place"]:
                    result, errors, repairs = validate_place_dimension(
                        returned, txt=txt, head=head
                    )
                    for detail in errors:
                        save_merge_error(
                            custom_id=custom_id, category="place_validation_error",
                            detail=detail, object_id=object_id,
                            monetary_index=index, dimension="place",
                            source_file=str(output_path),
                        )
                    if result is None:
                        request_is_valid = False
                    else:
                        dimension_results[key]["place"] = result
                        dimension_repairs[key]["place"] = repairs

            if request_is_valid:
                valid_custom_ids.add(custom_id)

# Preserve errors returned in Batch error files.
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
                batch_error_rows.append({
                    "source_file": str(error_path),
                    "line_number": line_number,
                    "custom_id": row.get("custom_id"),
                    "error": json.dumps(row.get("error") or row, ensure_ascii=False),
                })
            except Exception as exc:
                batch_error_rows.append({
                    "source_file": str(error_path),
                    "line_number": line_number,
                    "custom_id": None,
                    "error": f"Invalid JSONL error line: {exc}",
                })

item_to_custom_id: dict[str, str] = {}
for custom_id, meta in request_map.items():
    for item in meta["items"]:
        item_to_custom_id[
            record_key(meta["object_id"], item["monetary_index"])
        ] = custom_id

# Request-construction errors are intentional exclusions, not missing
# Batch responses. Preserve the items and assign scholarly none values
# for their requested dimensions during the merge.
build_error_by_key: dict[str, str] = {}
if BUILD_ERRORS_FILE.exists():
    with BUILD_ERRORS_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            object_id = row.get("object_id")
            try:
                monetary_index = int(row.get("monetary_index", ""))
            except (TypeError, ValueError):
                continue
            if not object_id:
                continue
            build_error_by_key[
                record_key(object_id, monetary_index)
            ] = row.get("error") or "Request-construction error"

audit_rows: list[dict[str, Any]] = []
unresolved_rows: list[dict[str, Any]] = []
requested_years = resolved_years = none_years = 0
requested_places = resolved_places = none_places = 0
validator_repairs = 0

for object_id, obj in iter_objects(original_data):
    original_list = get_monetary_list(obj)
    working_list = get_monetary_list(working_data[object_id])

    for index, original_mi in enumerate(original_list):
        if not isinstance(original_mi, dict):
            continue
        key = record_key(object_id, index)
        need_year = is_missing(
            original_mi.get("year_of_transaction_approximate_Arabic")
        )
        need_place = is_missing(
            original_mi.get("place_of_transaction_approximate_Arabic")
        )
        model_result = dimension_results.get(key, {})
        repairs = dimension_repairs.get(key, {})
        build_error_reason = build_error_by_key.get(key)

        if need_year:
            requested_years += 1
            year_result = model_result.get("year")
            year_repairs = repairs.get("year", [])
            if year_result is None:
                year_result = none_year_result()
                if build_error_reason is not None:
                    none_years += 1
                    year_repairs = [
                        "assigned none after intentional request-construction exclusion"
                    ]
                else:
                    unresolved_rows.append({
                        "object_id": object_id,
                        "monetary_index": index,
                        "dimension": "year",
                        "custom_id": item_to_custom_id.get(key),
                        "reason": "No validated model result",
                    })
            elif year_result["year_LLM_knowledge_evidence_type"] == "none":
                none_years += 1
            else:
                resolved_years += 1
        else:
            year_result = not_sent_year_result()
            year_repairs = []

        if need_place:
            requested_places += 1
            place_result = model_result.get("place")
            place_repairs = repairs.get("place", [])
            if place_result is None:
                place_result = none_place_result()
                if build_error_reason is not None:
                    none_places += 1
                    place_repairs = [
                        "assigned none after intentional request-construction exclusion"
                    ]
                else:
                    unresolved_rows.append({
                        "object_id": object_id,
                        "monetary_index": index,
                        "dimension": "place",
                        "custom_id": item_to_custom_id.get(key),
                        "reason": "No validated model result",
                    })
            elif place_result["place_LLM_knowledge_evidence_type"] == "none":
                none_places += 1
            else:
                resolved_places += 1
        else:
            place_result = not_sent_place_result()
            place_repairs = []

        validator_repairs += len(year_repairs) + len(place_repairs)
        generated = {**year_result, **place_result}
        working_list[index] = append_generated_fields(original_mi, generated)

        audit_rows.append({
            "object_id": object_id,
            "monetary_index": index,
            "custom_id": item_to_custom_id.get(key),
            "need_year": need_year,
            "need_place": need_place,
            "build_error": build_error_reason is not None,
            "build_error_reason": build_error_reason or "",
            "year_validator_repairs": " | ".join(year_repairs),
            "place_validator_repairs": " | ".join(place_repairs),
            "existing_year_of_transaction_approximate_Arabic":
                scalar_to_string_or_null(
                    original_mi.get("year_of_transaction_approximate_Arabic")
                ),
            "existing_place_of_transaction_approximate_Arabic":
                scalar_to_string_or_null(
                    original_mi.get("place_of_transaction_approximate_Arabic")
                ),
            **generated,
            "technical_unresolved": any(
                row["object_id"] == object_id
                and row["monetary_index"] == index
                for row in unresolved_rows
            ),
        })

json_indent = 2 if WRITE_INDENTED_JSON else None
atomic_write_json(PARTIAL_OUTPUT_JSON, working_data, indent=json_indent)
write_csv_rows(AUDIT_CSV, audit_rows)
write_csv_rows(MERGE_ERRORS_CSV, merge_errors + batch_error_rows)
write_csv_rows(UNRESOLVED_CSV, unresolved_rows)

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
        f.write(json.dumps(
            request_by_custom_id[custom_id], ensure_ascii=False,
            separators=(",", ":")
        ) + "\n")

complete = len(unresolved_rows) == 0
if complete:
    atomic_write_json(FINAL_OUTPUT_JSON, working_data, indent=json_indent)
elif FINAL_OUTPUT_JSON.exists():
    FINAL_OUTPUT_JSON.unlink()

print("=" * 72)
print("MERGE SUMMARY")
print("=" * 72)
print(f"Requested year dimensions:         {requested_years:,}")
print(f"Resolved years:                    {resolved_years:,}")
print(f"Valid scholarly none years:        {none_years:,}")
print(f"Requested place dimensions:        {requested_places:,}")
print(f"Resolved places:                   {resolved_places:,}")
print(f"Valid scholarly none places:       {none_places:,}")
print(f"Validated complete requests:       {len(valid_custom_ids):,}/{len(request_map):,}")
print(f"Technically unresolved dimensions: {len(unresolved_rows):,}")
print(f"Merge/API error rows:              {len(merge_errors) + len(batch_error_rows):,}")
print(f"Safe validator repairs:            {validator_repairs:,}")
print("=" * 72)
print("Partial output:", PARTIAL_OUTPUT_JSON)
print("Audit:", AUDIT_CSV)
print("Errors:", MERGE_ERRORS_CSV)
print("Unresolved:", UNRESOLVED_CSV)
print("Retry requests:", RETRY_REQUESTS_JSONL)
if complete:
    print("FINAL COMPLETE OUTPUT:", FINAL_OUTPUT_JSON)
else:
    print("Final output not written because technical dimensions remain unresolved.")

# %%
# Optional: inspect the first audit rows interactively.
if AUDIT_CSV.exists():
    audit_df = pd.read_csv(AUDIT_CSV)
    display(audit_df.head(20))
    print("Audit rows:", len(audit_df))
