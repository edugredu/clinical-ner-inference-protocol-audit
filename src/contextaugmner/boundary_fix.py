from __future__ import annotations

from dataclasses import dataclass
import unicodedata
from typing import Any


@dataclass(frozen=True)
class MatchCandidate:
    start: int
    end: int
    text: str
    distance: int
    stage: str


def _normalize_accent_fold(text: str) -> tuple[str, list[int]]:
    folded: list[str] = []
    backmap: list[int] = []
    for i, ch in enumerate(text):
        normalized = unicodedata.normalize("NFD", ch)
        for n in normalized:
            if unicodedata.category(n) == "Mn":
                continue
            lowered = n.lower()
            folded.append(lowered)
            backmap.append(i)
    return "".join(folded), backmap


def _all_occurrences(haystack: str, needle: str) -> list[int]:
    out: list[int] = []
    if not needle:
        return out
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        out.append(idx)
        start = idx + 1
    return out


def _find_candidates_exact(source_text: str, mention_text: str, start_hint: int) -> list[MatchCandidate]:
    out: list[MatchCandidate] = []
    for pos in _all_occurrences(source_text, mention_text):
        out.append(
            MatchCandidate(
                start=pos,
                end=pos + len(mention_text),
                text=source_text[pos : pos + len(mention_text)],
                distance=abs(pos - start_hint),
                stage="exact",
            )
        )
    return out


def _find_candidates_casefold(source_text: str, mention_text: str, start_hint: int) -> list[MatchCandidate]:
    source_low = source_text.lower()
    mention_low = mention_text.lower()
    out: list[MatchCandidate] = []
    for pos in _all_occurrences(source_low, mention_low):
        end = pos + len(mention_low)
        out.append(
            MatchCandidate(
                start=pos,
                end=end,
                text=source_text[pos:end],
                distance=abs(pos - start_hint),
                stage="casefold",
            )
        )
    return out


def _find_candidates_accent_fold(source_text: str, mention_text: str, start_hint: int) -> list[MatchCandidate]:
    source_norm, source_backmap = _normalize_accent_fold(source_text)
    mention_norm, _ = _normalize_accent_fold(mention_text)
    if not mention_norm:
        return []

    # Approximate hint in normalized coordinate space.
    hint_norm = 0
    if source_backmap:
        hint_norm = min(range(len(source_backmap)), key=lambda i: abs(source_backmap[i] - start_hint))

    out: list[MatchCandidate] = []
    for pos_norm in _all_occurrences(source_norm, mention_norm):
        end_norm = pos_norm + len(mention_norm) - 1
        if pos_norm >= len(source_backmap) or end_norm >= len(source_backmap):
            continue
        start = source_backmap[pos_norm]
        end = source_backmap[end_norm] + 1
        if not (0 <= start < end <= len(source_text)):
            continue
        out.append(
            MatchCandidate(
                start=start,
                end=end,
                text=source_text[start:end],
                distance=abs(pos_norm - hint_norm),
                stage="accent_fold",
            )
        )
    return out


def _parse_entity(ent: dict[str, Any]) -> tuple[int, int, str, str, str] | None:
    try:
        start = int(ent["start"])
        end = int(ent["end"])
        text = str(ent["text"])
        ent_type = str(ent["type"])
        rationale = str(ent.get("rationale", ""))
    except Exception:  # noqa: BLE001
        return None
    return start, end, text, ent_type, rationale


def _is_exact_consistent(source_text: str, start: int, end: int, mention_text: str) -> bool:
    if not (0 <= start < end <= len(source_text)):
        return False
    return source_text[start:end] == mention_text


def fix_entities_boundaries(
    text: str,
    entities: list[dict[str, Any]],
    *,
    mismatch_only: bool = True,
    drop_unfound: bool = True,
    unique_assignment: bool = True,
    casefold: bool = True,
    accent_fold: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "input_entities": 0,
        "kept_unchanged": 0,
        "fixed_count": 0,
        "dropped_unfound": 0,
        "dedup_dropped": 0,
        "invalid_span_dropped": 0,
        "invalid_entity_dropped": 0,
    }

    fixed: list[dict[str, Any]] = []
    used_keys: set[tuple[int, int, str]] = set()

    for ent in entities:
        stats["input_entities"] += 1
        if not isinstance(ent, dict):
            stats["invalid_entity_dropped"] += 1
            continue

        parsed = _parse_entity(ent)
        if parsed is None:
            stats["invalid_entity_dropped"] += 1
            continue

        start, end, mention_text, ent_type, rationale = parsed

        # Keep exact valid spans as-is.
        if _is_exact_consistent(text, start, end, mention_text):
            key = (start, end, ent_type)
            if key in used_keys:
                stats["dedup_dropped"] += 1
                continue
            used_keys.add(key)
            fixed.append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "type": ent_type,
                    "rationale": rationale,
                }
            )
            stats["kept_unchanged"] += 1
            continue

        if not mismatch_only:
            start_hint = start
        else:
            start_hint = start

        candidates: list[MatchCandidate] = []
        candidates.extend(_find_candidates_exact(text, mention_text, start_hint))

        if not candidates and casefold:
            candidates.extend(_find_candidates_casefold(text, mention_text, start_hint))

        if not candidates and accent_fold:
            candidates.extend(_find_candidates_accent_fold(text, mention_text, start_hint))

        if not candidates:
            if drop_unfound:
                stats["dropped_unfound"] += 1
                continue
            if not (0 <= start < end <= len(text)):
                stats["invalid_span_dropped"] += 1
                continue
            key = (start, end, ent_type)
            if key in used_keys:
                stats["dedup_dropped"] += 1
                continue
            used_keys.add(key)
            fixed.append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "type": ent_type,
                    "rationale": rationale,
                }
            )
            continue

        candidates.sort(key=lambda c: (c.distance, c.start, c.end))

        selected: MatchCandidate | None = None
        if unique_assignment:
            for cand in candidates:
                key = (cand.start, cand.end, ent_type)
                if key not in used_keys:
                    selected = cand
                    break
        else:
            selected = candidates[0]

        if selected is None:
            stats["dedup_dropped"] += 1
            continue

        key = (selected.start, selected.end, ent_type)
        used_keys.add(key)

        fixed.append(
            {
                "start": selected.start,
                "end": selected.end,
                "text": selected.text,
                "type": ent_type,
                "rationale": rationale,
            }
        )
        stats["fixed_count"] += 1

    fixed.sort(key=lambda e: (int(e["start"]), int(e["end"]), str(e["type"])))
    return fixed, stats


def span_text_consistency_rate(source_text: str, entities: list[dict[str, Any]]) -> float:
    total = 0
    ok = 0
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        parsed = _parse_entity(ent)
        if parsed is None:
            continue
        start, end, mention_text, _, _ = parsed
        total += 1
        if _is_exact_consistent(source_text, start, end, mention_text):
            ok += 1
    return (ok / total) if total else 1.0
