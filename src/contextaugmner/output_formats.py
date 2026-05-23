from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .prompt_contract import (
    AUX_RATIONALES_DELIMITER,
    OUTPUT_FORMAT_AUX_RATIONALES_STOP,
    OUTPUT_FORMAT_BRACKET_TAGGING,
    OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
    OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
    OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES,
    OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES,
    OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
)

BRACKET_RE = re.compile(r"\[\[(.*?)\|(.*?)\]\]")
BRACKET_ID_ENTITY_RE = re.compile(r"^\s*\[\[(E\d+)\|(.+?)\|([A-Z_]+)\]\]\s*$")
BRACKET_ID_RATIONALE_RE = re.compile(r"^\s*\[\[(E\d+)\]\]\s*(.*)$")


@dataclass(frozen=True)
class SerializedTarget:
    text: str
    rationale_value_spans: list[tuple[int, int]]


@dataclass(frozen=True)
class BracketIdMention:
    entity_id: str
    text: str
    label: str
    rationale: str


@dataclass(frozen=True)
class JsonPointerMention:
    text: str
    label: str
    occ_idx: int | None
    anchor_left: str
    anchor_right: str
    rationale: str


def sort_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        entities,
        key=lambda e: (int(e.get("start", 0)), int(e.get("end", 0)), str(e.get("type", ""))),
    )


def _find_rationale_value_spans(serialized: str, rationales_in_order: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for rationale in rationales_in_order:
        escaped = json.dumps(str(rationale), ensure_ascii=False)
        needle = f'"rationale":{escaped}'
        idx = serialized.find(needle, cursor)
        if idx < 0:
            continue
        value_start = idx + len('"rationale":')
        value_end = value_start + len(escaped)
        # Exclude surrounding quotes; keep escaped-content span.
        inner_start = value_start + 1 if len(escaped) >= 2 and escaped[0] == '"' else value_start
        inner_end = value_end - 1 if len(escaped) >= 2 and escaped[-1] == '"' else value_end
        if inner_end > inner_start:
            spans.append((inner_start, inner_end))
        cursor = value_end
    return spans


def _serialize_payload_with_spans(payload: dict[str, Any], rationales_in_order: list[str]) -> SerializedTarget:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    spans = _find_rationale_value_spans(text, rationales_in_order)
    return SerializedTarget(text=text, rationale_value_spans=spans)


def _find_all_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    if not needle:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        out.append((idx, idx + len(needle)))
        start = idx + 1
    return out


def _sanitize_rationale_line(value: str) -> str:
    txt = str(value).replace("\n", " ").strip()
    return txt if txt else '""'


def _word_before(text: str, start: int) -> str:
    prefix = text[: max(0, start)]
    matches = re.findall(r"\w+", prefix, flags=re.UNICODE)
    return matches[-1] if matches else ""


def _word_after(text: str, end: int) -> str:
    suffix = text[min(len(text), max(0, end)) :]
    matches = re.findall(r"\w+", suffix, flags=re.UNICODE)
    return matches[0] if matches else ""


def _occ_idx_from_start(text: str, mention_text: str, start: int) -> int:
    occs = _find_all_occurrences(text, mention_text)
    for idx, (s, _e) in enumerate(occs, start=1):
        if s == start:
            return idx
    return 1


def _extract_first_json_value(text: str) -> Any | None:
    s = str(text).strip()
    if not s:
        return None

    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        pass

    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
        try:
            return json.loads(s)
        except Exception:  # noqa: BLE001
            pass

    for opener, closer in [("{", "}"), ("[", "]")]:
        starts = [i for i, ch in enumerate(s) if ch == opener]
        for start in starts:
            depth = 0
            in_string = False
            escape = False
            for i in range(start, len(s)):
                ch = s[i]
                if in_string:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_string = False
                    continue

                if ch == '"':
                    in_string = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        candidate = s[start : i + 1]
                        try:
                            return json.loads(candidate)
                        except Exception:  # noqa: BLE001
                            break
    return None


def truncate_before_delimiter(text: str, delimiter: str) -> str:
    s = str(text)
    idx = s.find(delimiter)
    if idx < 0:
        return s
    return s[:idx]


def _anchor_score(
    *,
    source_text: str,
    occ_start: int,
    occ_end: int,
    anchor_left: str,
    anchor_right: str,
    window_chars: int = 50,
) -> int:
    score = 0
    if anchor_left:
        left_word = _word_before(source_text, occ_start).casefold()
        if left_word and left_word == anchor_left.casefold():
            score += 2
        left_ctx = source_text[max(0, occ_start - window_chars) : occ_start]
        if anchor_left in left_ctx:
            score += 1
    if anchor_right:
        right_word = _word_after(source_text, occ_end).casefold()
        if right_word and right_word == anchor_right.casefold():
            score += 2
        right_ctx = source_text[occ_end : min(len(source_text), occ_end + window_chars)]
        if anchor_right in right_ctx:
            score += 1
    return score


def _choose_occurrence_monotonic(
    *,
    occs: list[tuple[int, int]],
    prev_start: int,
) -> tuple[tuple[int, int] | None, bool]:
    if not occs:
        return None, False
    for occ in occs:
        if occ[0] >= prev_start:
            return occ, False
    return occs[0], True


def _choose_occurrence_with_anchors(
    *,
    source_text: str,
    occs: list[tuple[int, int]],
    prev_start: int,
    anchor_left: str,
    anchor_right: str,
) -> tuple[int, int]:
    scored: list[tuple[int, int, int]] = []
    for idx, (start, end) in enumerate(occs):
        score = _anchor_score(
            source_text=source_text,
            occ_start=start,
            occ_end=end,
            anchor_left=anchor_left,
            anchor_right=anchor_right,
        )
        scored.append((score, idx, start))
    best_score = max(s[0] for s in scored)
    best_idxs = {idx for score, idx, _ in scored if score == best_score}
    preferred = [occs[i] for i in best_idxs if occs[i][0] >= prev_start]
    if preferred:
        return sorted(preferred, key=lambda x: x[0])[0]
    return sorted([occs[i] for i in best_idxs], key=lambda x: x[0])[0]


def _empty_diag() -> dict[str, int]:
    return {
        "matched_count": 0,
        "unmatched_count": 0,
        "ungrounded_count": 0,
        "fallback_alignment_count": 0,
        "invalid_label_count": 0,
        "occ_idx_invalid_count": 0,
        "dedup_count": 0,
        "mentions_total": 0,
        "candidate_count": 0,
        "trailing_non_entity_text_count": 0,
        "unexpected_rationales_count": 0,
        "malformed_output_count": 0,
        "parse_stopped_before_eof_count": 0,
    }


def parse_bracket_id_mentions_with_diagnostics(
    raw_output: str,
    *,
    allow_rationales: bool = True,
) -> tuple[list[BracketIdMention], dict[str, int]]:
    section = None
    entity_lines: list[str] = []
    rationale_lines: list[str] = []
    saw_valid_entity_line = False
    diag = _empty_diag()

    for raw_line in str(raw_output).splitlines():
        line = raw_line.rstrip("\n")
        stripped = line.strip()
        if not stripped:
            continue
        head = stripped.upper()
        if head == "### ENTITIES":
            section = "entities"
            continue
        if head == "### RATIONALES":
            if allow_rationales:
                section = "rationales"
            else:
                diag["unexpected_rationales_count"] += 1
                diag["parse_stopped_before_eof_count"] += 1
                break
            continue

        if section == "entities":
            if BRACKET_ID_ENTITY_RE.match(stripped):
                entity_lines.append(stripped)
                saw_valid_entity_line = True
                continue
            diag["malformed_output_count"] += 1
            if saw_valid_entity_line:
                diag["trailing_non_entity_text_count"] += 1
            diag["parse_stopped_before_eof_count"] += 1
            break

        if section == "rationales":
            rationale_lines.append(stripped)

    if not entity_lines and str(raw_output).strip() and section is None:
        diag["malformed_output_count"] += 1
        diag["parse_stopped_before_eof_count"] += 1

    rationale_by_id: dict[str, str] = {}
    if allow_rationales:
        for line in rationale_lines:
            m = BRACKET_ID_RATIONALE_RE.match(line)
            if not m:
                diag["malformed_output_count"] += 1
                continue
            rationale_by_id[m.group(1)] = m.group(2).strip()

    mentions: list[BracketIdMention] = []
    for line in entity_lines:
        m = BRACKET_ID_ENTITY_RE.match(line)
        if not m:
            diag["malformed_output_count"] += 1
            continue
        ent_id = m.group(1).strip()
        text = m.group(2).strip()
        label = m.group(3).strip()
        if not ent_id or not text or not label:
            diag["malformed_output_count"] += 1
            continue
        mentions.append(
            BracketIdMention(
                entity_id=ent_id,
                text=text,
                label=label,
                rationale=rationale_by_id.get(ent_id, ""),
            )
        )
    return mentions, diag


def parse_bracket_id_mentions(raw_output: str) -> list[BracketIdMention]:
    mentions, _ = parse_bracket_id_mentions_with_diagnostics(raw_output)
    return mentions


def reconstruct_entities_from_bracket_id_mentions(
    *,
    source_text: str,
    mentions: list[BracketIdMention],
    allowed_labels: set[str],
    max_entities_per_doc: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    entities: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    prev_start = 0
    diag = _empty_diag()
    diag["mentions_total"] = len(mentions)

    for mention in mentions[:max_entities_per_doc]:
        diag["candidate_count"] += 1
        if mention.label not in allowed_labels:
            diag["invalid_label_count"] += 1
            continue

        occs = _find_all_occurrences(source_text, mention.text)
        if not occs:
            diag["unmatched_count"] += 1
            diag["ungrounded_count"] += 1
            continue

        chosen, used_fallback = _choose_occurrence_monotonic(occs=occs, prev_start=prev_start)
        if chosen is None:
            diag["unmatched_count"] += 1
            diag["ungrounded_count"] += 1
            continue
        if used_fallback:
            diag["fallback_alignment_count"] += 1

        start, end = chosen
        prev_start = start
        key = (start, end, mention.label)
        if key in seen:
            diag["dedup_count"] += 1
            continue
        seen.add(key)
        entities.append(
            {
                "start": start,
                "end": end,
                "text": source_text[start:end],
                "type": mention.label,
                "rationale": mention.rationale if mention.rationale != '""' else "",
            }
        )
        diag["matched_count"] += 1

    return entities, diag


def parse_json_pointer_mentions(raw_output: str) -> list[JsonPointerMention] | None:
    payload = _extract_first_json_value(raw_output)
    if payload is None:
        return None

    if isinstance(payload, dict):
        entities = payload.get("entities")
    elif isinstance(payload, list):
        entities = payload
    else:
        return None

    if not isinstance(entities, list):
        return None

    out: list[JsonPointerMention] = []
    for item in entities:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        label = str(item.get("type", "")).strip()
        if not text or not label:
            continue

        occ_idx_raw = item.get("occ_idx")
        occ_idx: int | None
        try:
            occ_idx = int(occ_idx_raw) if occ_idx_raw is not None else None
        except Exception:  # noqa: BLE001
            occ_idx = None

        out.append(
            JsonPointerMention(
                text=text,
                label=label,
                occ_idx=occ_idx,
                anchor_left=str(item.get("anchor_left", "")).strip(),
                anchor_right=str(item.get("anchor_right", "")).strip(),
                rationale=str(item.get("rationale", "")).strip(),
            )
        )
    return out


def reconstruct_entities_from_json_pointer_mentions(
    *,
    source_text: str,
    mentions: list[JsonPointerMention],
    allowed_labels: set[str],
    max_entities_per_doc: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    entities: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    prev_start = 0
    diag = _empty_diag()
    diag["mentions_total"] = len(mentions)

    for mention in mentions[:max_entities_per_doc]:
        diag["candidate_count"] += 1
        if mention.label not in allowed_labels:
            diag["invalid_label_count"] += 1
            continue

        occs = _find_all_occurrences(source_text, mention.text)
        if not occs:
            diag["unmatched_count"] += 1
            diag["ungrounded_count"] += 1
            continue

        candidate: tuple[int, int] | None = None
        used_fallback = False
        if mention.occ_idx is not None and 1 <= mention.occ_idx <= len(occs):
            candidate = occs[mention.occ_idx - 1]
        else:
            if mention.occ_idx is not None:
                diag["occ_idx_invalid_count"] += 1
            candidate, used_fallback = _choose_occurrence_monotonic(occs=occs, prev_start=prev_start)

        if candidate is None:
            diag["unmatched_count"] += 1
            diag["ungrounded_count"] += 1
            continue

        if mention.anchor_left or mention.anchor_right:
            candidate = _choose_occurrence_with_anchors(
                source_text=source_text,
                occs=occs,
                prev_start=prev_start,
                anchor_left=mention.anchor_left,
                anchor_right=mention.anchor_right,
            )

        if used_fallback:
            diag["fallback_alignment_count"] += 1

        start, end = candidate
        prev_start = start
        key = (start, end, mention.label)
        if key in seen:
            diag["dedup_count"] += 1
            continue
        seen.add(key)
        entities.append(
            {
                "start": start,
                "end": end,
                "text": source_text[start:end],
                "type": mention.label,
                "rationale": mention.rationale if mention.rationale != '""' else "",
            }
        )
        diag["matched_count"] += 1

    return entities, diag


def serialize_target(
    *,
    output_format: str,
    doc_id: str,
    entities: list[dict[str, Any]],
    source_text: str | None = None,
) -> SerializedTarget:
    ordered = sort_entities(entities)

    if output_format == OUTPUT_FORMAT_BRACKET_TAGGING:
        lines = [f"[[{str(e.get('text', ''))}|{str(e.get('type', ''))}]]" for e in ordered]
        return SerializedTarget(text="\n".join(lines), rationale_value_spans=[])

    if output_format in {OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES, OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP}:
        lines: list[str] = ["### ENTITIES"]
        for idx, ent in enumerate(ordered, start=1):
            lines.append(f"[[E{idx}|{str(ent.get('text', ''))}|{str(ent.get('type', ''))}]]")
        lines.append("### RATIONALES")
        rationale_spans: list[tuple[int, int]] = []
        text_parts: list[str] = []
        cursor = 0
        for i, line in enumerate(lines):
            if i > 0:
                text_parts.append("\n")
                cursor += 1
            text_parts.append(line)
            cursor += len(line)
        for idx, ent in enumerate(ordered, start=1):
            rationale = _sanitize_rationale_line(str(ent.get("rationale", "")))
            line = f"[[E{idx}]] {rationale}"
            text_parts.append("\n")
            start_line = cursor + 1
            text_parts.append(line)
            cursor = start_line + len(line)
            val_start = start_line + len(f"[[E{idx}]] ")
            val_end = val_start + len(rationale)
            if val_end > val_start:
                rationale_spans.append((val_start, val_end))
        return SerializedTarget(text="".join(text_parts), rationale_value_spans=rationale_spans)

    if output_format == OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES:
        lines = ["### ENTITIES"]
        for idx, ent in enumerate(ordered, start=1):
            lines.append(f"[[E{idx}|{str(ent.get('text', ''))}|{str(ent.get('type', ''))}]]")
        return SerializedTarget(text="\n".join(lines), rationale_value_spans=[])

    if output_format == OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES:
        src = source_text or ""
        pointer_entities: list[dict[str, Any]] = []
        rationales: list[str] = []
        for ent in ordered:
            mention_text = str(ent.get("text", ""))
            start = int(ent.get("start", 0))
            end = int(ent.get("end", 0))
            rationale = str(ent.get("rationale", ""))
            pointer_entities.append(
                {
                    "text": mention_text,
                    "type": str(ent.get("type", "")),
                    "occ_idx": _occ_idx_from_start(src, mention_text, start) if src and mention_text else 1,
                    "anchor_left": _word_before(src, start) if src else "",
                    "anchor_right": _word_after(src, end) if src else "",
                    "rationale": rationale,
                }
            )
            rationales.append(rationale)
        text = json.dumps(pointer_entities, ensure_ascii=False, separators=(",", ":"))
        spans = _find_rationale_value_spans(text, rationales)
        return SerializedTarget(text=text, rationale_value_spans=spans)

    if output_format == OUTPUT_FORMAT_AUX_RATIONALES_STOP:
        entities_payload = {
            "entities": [
                {
                    "start": int(e.get("start", 0)),
                    "end": int(e.get("end", 0)),
                    "text": str(e.get("text", "")),
                    "type": str(e.get("type", "")),
                }
                for e in ordered
            ],
            "meta": {"doc_id": str(doc_id)},
        }
        rationales_payload = {
            "rationales": [
                {
                    "start": int(e.get("start", 0)),
                    "end": int(e.get("end", 0)),
                    "rationale": str(e.get("rationale", "")),
                }
                for e in ordered
            ],
            "meta": {"doc_id": str(doc_id)},
        }
        entities_json = json.dumps(entities_payload, ensure_ascii=False, separators=(",", ":"))
        rationales_json = json.dumps(rationales_payload, ensure_ascii=False, separators=(",", ":"))
        spans_local = _find_rationale_value_spans(
            rationales_json,
            [str(e.get("rationale", "")) for e in ordered],
        )
        offset = len(entities_json) + len(AUX_RATIONALES_DELIMITER)
        spans = [(a + offset, b + offset) for a, b in spans_local]
        return SerializedTarget(
            text=f"{entities_json}{AUX_RATIONALES_DELIMITER}{rationales_json}",
            rationale_value_spans=spans,
        )

    payload = {
        "entities": [
            {
                "start": int(e.get("start", 0)),
                "end": int(e.get("end", 0)),
                "text": str(e.get("text", "")),
                "type": str(e.get("type", "")),
                "rationale": str(e.get("rationale", "")),
            }
            for e in ordered
        ],
        "meta": {"doc_id": str(doc_id)},
    }
    return _serialize_payload_with_spans(payload, [str(e.get("rationale", "")) for e in ordered])


def split_aux_sections(raw_output: str, delimiter: str = AUX_RATIONALES_DELIMITER) -> tuple[str, str | None]:
    if delimiter in raw_output:
        left, right = raw_output.split(delimiter, 1)
        return left.strip(), right.strip()
    return raw_output.strip(), None


def parse_bracket_mentions(raw_output: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for match in BRACKET_RE.finditer(raw_output):
        text = match.group(1).strip()
        label = match.group(2).strip()
        if not text or not label:
            continue
        pairs.append((text, label))
    return pairs


def reconstruct_entities_from_brackets(
    *,
    source_text: str,
    mentions: list[tuple[str, str]],
    allowed_labels: set[str],
    max_entities_per_doc: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    cursor = 0
    matched_count = 0
    unmatched_count = 0
    invalid_label_count = 0
    dedup_count = 0
    total_ambiguity = 0

    seen: set[tuple[int, int, str]] = set()

    for text, label in mentions[:max_entities_per_doc]:
        if label not in allowed_labels:
            invalid_label_count += 1
            continue

        # Count ambiguity from current cursor.
        ambiguity = 0
        scan = cursor
        while True:
            pos = source_text.find(text, scan)
            if pos < 0:
                break
            ambiguity += 1
            scan = pos + 1
        total_ambiguity += ambiguity

        start = source_text.find(text, cursor)
        if start < 0:
            unmatched_count += 1
            continue
        end = start + len(text)

        key = (start, end, label)
        if key in seen:
            dedup_count += 1
            cursor = end
            continue
        seen.add(key)

        entities.append(
            {
                "start": start,
                "end": end,
                "text": source_text[start:end],
                "type": label,
                "rationale": "",
            }
        )
        matched_count += 1
        cursor = end

    diagnostics = {
        "matched_count": matched_count,
        "unmatched_count": unmatched_count,
        "invalid_label_count": invalid_label_count,
        "dedup_count": dedup_count,
        "mentions_total": len(mentions),
        "max_entities_per_doc": int(max_entities_per_doc),
        "avg_ambiguity": (total_ambiguity / len(mentions)) if mentions else 0.0,
        "ungrounded_count": unmatched_count,
        "fallback_alignment_count": 0,
        "occ_idx_invalid_count": 0,
        "candidate_count": min(len(mentions), int(max_entities_per_doc)),
    }
    return entities, diagnostics


def normalize_output_format(
    value: str,
    *,
    for_inference: bool = False,
) -> str:
    v = str(value).strip().lower()
    if for_inference and v == "json_offsets":
        return OUTPUT_FORMAT_PER_ENTITY_RATIONALE
    if v in {
        OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
        OUTPUT_FORMAT_AUX_RATIONALES_STOP,
        OUTPUT_FORMAT_BRACKET_TAGGING,
        OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
        OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
        OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES,
        OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES,
    }:
        return v
    raise ValueError(f"Unsupported output format: {value}")
