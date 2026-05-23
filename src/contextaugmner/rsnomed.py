from __future__ import annotations

from typing import Any


NO_LINK_PLACEHOLDER = "[NO_LINK]"
SNOMED_PREFIX = "SNOMED: "


def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().split())


def token_count_whitespace(text: str) -> int:
    txt = normalize_text(text)
    if not txt:
        return 0
    return len(txt.split())


def truncate_whitespace_tokens(text: str, max_tokens: int) -> str:
    txt = normalize_text(text)
    if not txt:
        return ""
    parts = txt.split()
    if len(parts) <= max_tokens:
        return txt
    return " ".join(parts[:max_tokens])


def format_rsnomed_rationale(snomed_short: str) -> str:
    short = normalize_text(snomed_short)
    if short == NO_LINK_PLACEHOLDER or not short:
        return NO_LINK_PLACEHOLDER
    return f"{SNOMED_PREFIX}{short}"


def entity_identity_key(
    *,
    dataset: str,
    split: str,
    doc_id: str,
    chunk_id: str,
    start: int,
    end: int,
    label: str,
) -> tuple[str, str, str, str, int, int, str]:
    return (
        normalize_text(dataset).lower(),
        normalize_text(split).lower(),
        normalize_text(doc_id),
        normalize_text(chunk_id),
        int(start),
        int(end),
        normalize_text(label).upper(),
    )

