"""Pure normalization, source-locator, validation, and file helpers.

Arabic matching and scientific output validation are preserved from the Colab
notebook. Functions here never initialize a client or perform network requests.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import math
import re
import unicodedata
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .prompts import OUTPUT_FIELDS, FINAL_GENERATED_FIELDS, RESOLVED_EVIDENCE_TYPES

NULL_STRING = "null"
NOT_SENT_STRING = "not_sent"
CORRECT_STRING = "correct"
HEADER_KEY_RE = re.compile(r"h([1-9][0-9]*)", re.IGNORECASE)
DIGIT_YEAR_RE = re.compile(r"[0-9]{1,4}")
SHORT_YEAR_RE = re.compile(r"[0-9]{1,2}")
ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)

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
    return isinstance(value, float) and math.isnan(value)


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



def parse_short_final_year(value: Any) -> int | None:
    """Return 1-99 for an eligible value; otherwise return None.

    ASCII, Arabic-Indic, and Persian digits are accepted. Missing, empty,
    malformed, Boolean, zero, negative, decimal, and 100+ values are not sent.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        normalized = value.strip().translate(ARABIC_DIGIT_TRANSLATION)
        if not SHORT_YEAR_RE.fullmatch(normalized):
            return None
        number = int(normalized)
    else:
        return None
    return number if 1 <= number <= 99 else None


def not_sent_reason(value: Any) -> str:
    if is_missing(value):
        return "missing_or_null"
    if isinstance(value, bool):
        return "invalid"
    if isinstance(value, int):
        if value >= 100:
            return "year_100_or_greater"
        return "invalid"
    if isinstance(value, str):
        normalized = value.strip().translate(ARABIC_DIGIT_TRANSLATION)
        if re.fullmatch(r"[0-9]+", normalized):
            try:
                if int(normalized) >= 100:
                    return "year_100_or_greater"
            except ValueError:
                pass
    return "invalid"




def get_monetary_list(obj: dict[str, Any]) -> list[Any]:
    """Support both record['ann']['monetary_info'] and record['monetary_info']."""
    ann = obj.get("ann")
    if isinstance(ann, dict) and isinstance(ann.get("monetary_info"), list):
        return ann["monetary_info"]
    monetary_info = obj.get("monetary_info")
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










def not_sent_revision_result() -> dict[str, Any]:
    return {
        "year_of_transaction_less_than_hundred_revised_in_digits":
            NOT_SENT_STRING,
        "year_of_transaction_less_than_hundred_revised_evidence_type":
            NULL_STRING,
        "year_of_transaction_less_than_hundred_revised_evidence_quote":
            NULL_STRING,
        "year_of_transaction_less_than_hundred_revised_confidence":
            NULL_STRING,
        "year_of_transaction_less_than_hundred_revised_reason": NULL_STRING,
    }


def unresolved_revision_result() -> dict[str, Any]:
    return {field: NULL_STRING for field in OUTPUT_FIELDS}


def record_key(object_id: str, monetary_index: int) -> str:
    return json.dumps(
        [object_id, monetary_index], ensure_ascii=False, separators=(",", ":")
    )


def append_generated_fields(
    original_mi: dict[str, Any], generated: dict[str, Any]
) -> dict[str, Any]:
    # Remove stale copies, preserve every unrelated field and its order, then
    # append the five fields in the requested order.
    result = {
        key: deepcopy(value)
        for key, value in original_mi.items()
        if key not in FINAL_GENERATED_FIELDS
    }
    for field in OUTPUT_FIELDS:
        result[field] = generated[field]
    return result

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
        if (
            not isinstance(output_item, dict)
            or output_item.get("type") != "message"
        ):
            continue
        for part in output_item.get("content", []):
            if not isinstance(part, dict):
                continue
            if (
                part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            ):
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
    """Recover only a unique near-verbatim Arabic span from its source."""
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


def normalize_revision_value(value: Any) -> tuple[str, list[str]]:
    raw = normalize_model_string(value)
    if raw in {NULL_STRING, CORRECT_STRING}:
        return raw, []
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
    return converted, repairs


def validate_revision_result(
    item: dict[str, Any], *, short_year: int, txt: str,
    head: dict[str, str]
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    errors: list[str] = []
    repairs: list[str] = []
    try:
        revised, value_repairs = normalize_revision_value(
            item[
                "year_of_transaction_less_than_hundred_revised_in_digits"
            ]
        )
        repairs.extend(value_repairs)
        evidence_type = normalize_model_string(
            item[
                "year_of_transaction_less_than_hundred_revised_evidence_type"
            ]
        )
        quote = normalize_model_string(
            item[
                "year_of_transaction_less_than_hundred_revised_evidence_quote"
            ]
        )
        confidence = normalize_confidence(
            item[
                "year_of_transaction_less_than_hundred_revised_confidence"
            ]
        )
        reason = normalize_model_string(
            item["year_of_transaction_less_than_hundred_revised_reason"]
        )
    except Exception as exc:
        return None, [f"field/type error: {exc}"], repairs

    if revised == NULL_STRING:
        if (
            evidence_type != NULL_STRING
            or quote != NULL_STRING
            or confidence != NULL_STRING
            or reason != NULL_STRING
        ):
            repairs.append(
                "canonicalized unresolved result to null in all five fields"
            )
        return unresolved_revision_result(), [], repairs

    if evidence_type not in RESOLVED_EVIDENCE_TYPES:
        errors.append(
            f"resolved result has invalid evidence type={evidence_type!r}"
        )

    if revised != CORRECT_STRING:
        if not DIGIT_YEAR_RE.fullmatch(revised):
            errors.append(
                "revised year must be 'correct', 'null', or 1-4 ASCII digits"
            )
        else:
            revised_number = int(revised)
            if revised_number < 100:
                errors.append(
                    "numeric revision must be at least 100; use 'correct' "
                    "for a genuine first-century year"
                )
            if revised_number % 100 != short_year:
                errors.append(
                    f"revised year {revised_number} does not preserve short "
                    f"year {short_year}"
                )

    sources = candidate_quote_sources(evidence_type, txt, head)
    if not quote_occurs_in_candidates(quote, sources):
        recovered, repair = recover_verbatim_quote(quote, sources)
        if recovered is not None:
            quote = recovered
            repairs.append(str(repair))

    if not quote_occurs_in_candidates(quote, sources):
        errors.append("evidence quote is not a verbatim source substring")
    if confidence == NULL_STRING:
        errors.append("resolved result requires numeric confidence")
    if reason == NULL_STRING:
        errors.append("resolved result requires an English reason")
    elif not re.search(r"[A-Za-z]", reason):
        errors.append("resolved reason does not appear to be in English")

    if evidence_type == "explicit_text" and not occurs_in(quote, txt):
        errors.append("explicit_text quote is not verbatim in txt")
    elif evidence_type == "header" and not occurs_in_headers(quote, head):
        errors.append("header quote is not verbatim in a header")

    if errors:
        return None, errors, repairs
    return {
        "year_of_transaction_less_than_hundred_revised_in_digits": revised,
        "year_of_transaction_less_than_hundred_revised_evidence_type":
            evidence_type,
        "year_of_transaction_less_than_hundred_revised_evidence_quote": quote,
        "year_of_transaction_less_than_hundred_revised_confidence": confidence,
        "year_of_transaction_less_than_hundred_revised_reason": reason,
    }, [], repairs
