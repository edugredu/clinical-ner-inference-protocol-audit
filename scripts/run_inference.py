#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contextaugmner.boundary_fix import fix_entities_boundaries
from contextaugmner.chunking import chunk_text
from contextaugmner.config_utils import load_yaml
from contextaugmner.io_utils import read_jsonl, write_jsonl
from contextaugmner.output_formats import (
    normalize_output_format,
    parse_bracket_id_mentions_with_diagnostics,
    parse_bracket_mentions,
    parse_json_pointer_mentions,
    reconstruct_entities_from_bracket_id_mentions,
    reconstruct_entities_from_brackets,
    reconstruct_entities_from_json_pointer_mentions,
    split_aux_sections,
    truncate_before_delimiter,
)
from contextaugmner.prompt_contract import (
    AUX_RATIONALES_DELIMITER,
    OUTPUT_FORMAT_AUX_RATIONALES_STOP,
    OUTPUT_FORMAT_BRACKET_TAGGING,
    OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
    OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
    OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES,
    OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES,
    OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
    PROMPT_VERSION_V1,
    PROMPT_VERSION_V2,
    build_prompt,
    build_prompt_spec,
    serialize_prompt_spec,
)
from contextaugmner.provenance import (
    build_protocol_hash_payload,
    sha256_obj,
    sha256_text,
)
from contextaugmner.run_registry import (
    init_run_paths,
    new_run_id,
    snapshot_config,
    write_metadata,
    write_stage_metadata,
)
from contextaugmner.schemas import build_entity_schema, build_entity_schema_rationale_empty


def _find_dataset(config: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    for ds in config.get("datasets", []):
        if ds.get("name") == dataset_name:
            return ds
    raise ValueError(f"Dataset '{dataset_name}' not found in config")


def _normalize_decoding_mode(decoding: str) -> str:
    dec = str(decoding).strip().lower()
    if dec in {"d0", "free"}:
        return "free"
    if dec in {"d1", "schema"}:
        return "schema"
    raise ValueError(f"Unsupported decoding mode: {decoding}")


def _load_schema_from_path(schema_path: Path) -> dict[str, Any]:
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema path not found: {schema_path}")
    payload = json.loads(schema_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Schema at {schema_path} must be a JSON object")
    return payload


def _build_decoding_schema(
    *,
    decoding_mode: str,
    labels: list[str],
    schema_mode: str,
    schema_path: str | None,
    force_empty_rationale: bool,
) -> dict[str, Any] | None:
    if decoding_mode != "schema":
        return None

    strict = schema_mode == "strict"

    if force_empty_rationale:
        return build_entity_schema_rationale_empty(labels=labels, strict=strict)

    if schema_path:
        return _load_schema_from_path(Path(schema_path))

    return build_entity_schema(labels=labels, strict=strict)


def _load_prompt_spec_override(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    spec_path = Path(path)
    if not spec_path.is_absolute():
        spec_path = ROOT / spec_path
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Prompt spec override must be a JSON object: {spec_path}")
    if not isinstance(payload.get("template_prompt"), str) or not payload["template_prompt"]:
        raise ValueError(f"Prompt spec override lacks template_prompt: {spec_path}")
    return payload


def _format_seconds(seconds: float) -> str:
    if seconds <= 0 or seconds == float("inf"):
        return "NA"
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _iter_with_progress(rows: list[dict[str, Any]], desc: str, log_every: int):
    total = len(rows)
    started = time.time()

    pbar = None
    tqdm_pref = os.environ.get("INFER_TQDM", "auto").strip().lower()
    if tqdm_pref in {"0", "false", "no", "off"}:
        use_tqdm = False
    elif tqdm_pref in {"1", "true", "yes", "on"}:
        use_tqdm = True
    else:
        use_tqdm = bool(sys.stdout.isatty())
    try:
        if use_tqdm:
            from tqdm.auto import tqdm

            pbar = tqdm(
                total=total,
                desc=desc,
                unit="doc",
                dynamic_ncols=False,
                mininterval=5.0,
                leave=True,
                file=sys.stdout,
            )
    except Exception:  # noqa: BLE001
        pbar = None

    for idx, row in enumerate(rows, start=1):
        yield idx, row

        elapsed = max(time.time() - started, 1e-9)
        rate = idx / elapsed
        remaining = (total - idx) / rate if rate > 0 else float("inf")

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix_str(f"eta={_format_seconds(remaining)}")

        if log_every > 0 and (idx % log_every == 0 or idx == total):
            print(
                f"[progress] {desc}: {idx}/{total} ({idx/total:.1%}) "
                f"elapsed={_format_seconds(elapsed)} eta={_format_seconds(remaining)} "
                f"rate={rate:.2f} doc/s",
                flush=True,
            )

    if pbar is not None:
        pbar.close()


def _collect_env_fingerprint() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version, "versions": {}, "cuda": {}}
    for name in ["torch", "transformers", "trl", "peft", "accelerate", "vllm"]:
        try:
            mod = __import__(name)
            out["versions"][name] = getattr(mod, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out["versions"][name] = None

    try:
        import torch

        out["cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() > 0 else None,
            "version": torch.version.cuda,
        }
    except Exception:  # noqa: BLE001
        out["cuda"] = {"available": False, "device_count": 0, "name": None, "version": None}

    return out


def _prompt(
    text: str,
    labels: list[str],
    doc_id: str,
    output_format: str,
    prompt_version: str,
    prompt_template_override: str | None = None,
) -> str:
    if prompt_template_override:
        return (
            prompt_template_override.replace("<INPUT_TEXT>", text).replace("<DOC_ID>", doc_id)
        )
    return build_prompt(
        text=text,
        labels=labels,
        doc_id=doc_id,
        strict_json=True,
        output_format=output_format,
        prompt_version=prompt_version,
        include_no_extra_text_rule=True,
        include_labels_rule=True,
        include_doc_id_rule=True,
    )


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if not s:
        return None

    try:
        payload = json.loads(s)
        if isinstance(payload, dict):
            return payload
    except Exception:  # noqa: BLE001
        pass

    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
        try:
            payload = json.loads(s)
            if isinstance(payload, dict):
                return payload
        except Exception:  # noqa: BLE001
            pass

    starts = [i for i, ch in enumerate(s) if ch == "{"]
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
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = s[start : i + 1]
                    try:
                        payload = json.loads(candidate)
                        if isinstance(payload, dict):
                            return payload
                    except Exception:  # noqa: BLE001
                        break
    return None


def _normalize_payload_with_stats(
    payload: dict[str, Any],
    doc_id: str,
    source_text: str,
    *,
    boundary_fix: bool,
    boundary_fix_mismatch_only: bool,
    boundary_fix_drop_unfound: bool,
    boundary_fix_unique_assignment: bool,
    boundary_fix_accent_fold: bool,
    force_empty_rationale: bool,
) -> tuple[dict[str, Any], dict[str, int]]:
    entities = payload.get("entities", [])
    if not isinstance(entities, list):
        entities = []

    if boundary_fix:
        fixed_entities, stats = fix_entities_boundaries(
            text=source_text,
            entities=entities,
            mismatch_only=boundary_fix_mismatch_only,
            drop_unfound=boundary_fix_drop_unfound,
            unique_assignment=boundary_fix_unique_assignment,
            casefold=True,
            accent_fold=boundary_fix_accent_fold,
        )
        if force_empty_rationale:
            for ent in fixed_entities:
                if isinstance(ent, dict):
                    ent["rationale"] = ""
    else:
        fixed_entities = []
        stats = {
            "input_entities": 0,
            "kept_unchanged": 0,
            "fixed_count": 0,
            "dropped_unfound": 0,
            "dedup_dropped": 0,
            "invalid_span_dropped": 0,
            "invalid_entity_dropped": 0,
        }
        for ent in entities:
            if not isinstance(ent, dict):
                continue
            try:
                start = int(ent["start"])
                end = int(ent["end"])
                mention_text = str(ent["text"])
                ent_type = str(ent["type"])
                rationale = str(ent.get("rationale", ""))
            except Exception:  # noqa: BLE001
                continue
            if not (0 <= start < end <= len(source_text)):
                continue
            if source_text[start:end] != mention_text:
                continue
            fixed_entities.append(
                {
                    "start": start,
                    "end": end,
                    "text": mention_text,
                    "type": ent_type,
                    "rationale": "" if force_empty_rationale else rationale,
                }
            )

    normalized = {
        "entities": fixed_entities,
        "meta": {"doc_id": str(doc_id)},
    }
    return normalized, stats


def _normalize_raw_output(
    raw_output: str,
    *,
    doc_id: str,
    source_text: str,
    output_format: str,
    pre_parse_truncate_delimiter: str,
    allowed_labels: set[str],
    max_entities_per_doc: int,
    postprocess_mode: str,
    boundary_fix: bool,
    boundary_fix_mismatch_only: bool,
    boundary_fix_drop_unfound: bool,
    boundary_fix_unique_assignment: bool,
    boundary_fix_accent_fold: bool,
    force_empty_rationale: bool,
) -> tuple[str, dict[str, int], bool]:
    if output_format == OUTPUT_FORMAT_BRACKET_TAGGING:
        mentions = parse_bracket_mentions(raw_output)
        entities, diag = reconstruct_entities_from_brackets(
            source_text=source_text,
            mentions=mentions,
            allowed_labels=allowed_labels,
            max_entities_per_doc=max_entities_per_doc,
        )
        payload = {"entities": entities, "meta": {"doc_id": str(doc_id)}}
        out = json.dumps(payload, ensure_ascii=False)
        stats = {
            "input_entities": int(diag.get("mentions_total", 0)),
            "kept_unchanged": int(diag.get("matched_count", 0)),
            "fixed_count": 0,
            "dropped_unfound": int(diag.get("unmatched_count", 0)),
            "dedup_dropped": int(diag.get("dedup_count", 0)),
            "invalid_span_dropped": 0,
            "invalid_entity_dropped": int(diag.get("invalid_label_count", 0)),
            "matched_count": int(diag.get("matched_count", 0)),
            "unmatched_count": int(diag.get("unmatched_count", 0)),
            "invalid_label_count": int(diag.get("invalid_label_count", 0)),
            "parse_recovered_count": 0,
            "parse_failed_count": 0,
        }
        return out, stats, True

    if output_format in {
        OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
        OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
        OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES,
    }:
        parse_text = raw_output
        delimiter = str(pre_parse_truncate_delimiter or "")
        if delimiter:
            parse_text = truncate_before_delimiter(raw_output, delimiter)
        mentions, parse_diag = parse_bracket_id_mentions_with_diagnostics(
            parse_text,
            allow_rationales=(output_format != OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES),
        )
        entities, diag = reconstruct_entities_from_bracket_id_mentions(
            source_text=source_text,
            mentions=mentions,
            allowed_labels=allowed_labels,
            max_entities_per_doc=max_entities_per_doc,
        )
        payload = {"entities": entities, "meta": {"doc_id": str(doc_id)}}
        out = json.dumps(payload, ensure_ascii=False)
        stats = {
            "input_entities": int(diag.get("mentions_total", 0)),
            "kept_unchanged": int(diag.get("matched_count", 0)),
            "fixed_count": 0,
            "dropped_unfound": int(diag.get("unmatched_count", 0)),
            "dedup_dropped": int(diag.get("dedup_count", 0)),
            "invalid_span_dropped": 0,
            "invalid_entity_dropped": int(diag.get("invalid_label_count", 0)),
            "matched_count": int(diag.get("matched_count", 0)),
            "unmatched_count": int(diag.get("unmatched_count", 0)),
            "invalid_label_count": int(diag.get("invalid_label_count", 0)),
            "ungrounded_count": int(diag.get("ungrounded_count", 0)),
            "fallback_alignment_count": int(diag.get("fallback_alignment_count", 0)),
            "occ_idx_invalid_count": 0,
            "candidate_count": int(diag.get("candidate_count", 0)),
            "parse_recovered_count": 0,
            "parse_failed_count": 0,
            "trailing_non_entity_text_count": int(parse_diag.get("trailing_non_entity_text_count", 0)),
            "unexpected_rationales_count": int(parse_diag.get("unexpected_rationales_count", 0)),
            "malformed_output_count": int(parse_diag.get("malformed_output_count", 0)),
            "parse_stopped_before_eof_count": int(parse_diag.get("parse_stopped_before_eof_count", 0)),
        }
        return out, stats, True

    if output_format == OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES:
        mentions = parse_json_pointer_mentions(raw_output)
        if mentions is None:
            return raw_output.strip(), {
                "input_entities": 0,
                "kept_unchanged": 0,
                "fixed_count": 0,
                "dropped_unfound": 0,
                "dedup_dropped": 0,
                "invalid_span_dropped": 0,
                "invalid_entity_dropped": 0,
                "parse_recovered_count": 0,
                "parse_failed_count": 1,
                "matched_count": 0,
                "unmatched_count": 0,
                "invalid_label_count": 0,
                "ungrounded_count": 0,
                "fallback_alignment_count": 0,
                "occ_idx_invalid_count": 0,
                "candidate_count": 0,
            }, False

        entities, diag = reconstruct_entities_from_json_pointer_mentions(
            source_text=source_text,
            mentions=mentions,
            allowed_labels=allowed_labels,
            max_entities_per_doc=max_entities_per_doc,
        )
        payload = {"entities": entities, "meta": {"doc_id": str(doc_id)}}
        out = json.dumps(payload, ensure_ascii=False)
        stats = {
            "input_entities": int(diag.get("mentions_total", 0)),
            "kept_unchanged": int(diag.get("matched_count", 0)),
            "fixed_count": 0,
            "dropped_unfound": int(diag.get("unmatched_count", 0)),
            "dedup_dropped": int(diag.get("dedup_count", 0)),
            "invalid_span_dropped": 0,
            "invalid_entity_dropped": int(diag.get("invalid_label_count", 0)),
            "matched_count": int(diag.get("matched_count", 0)),
            "unmatched_count": int(diag.get("unmatched_count", 0)),
            "invalid_label_count": int(diag.get("invalid_label_count", 0)),
            "ungrounded_count": int(diag.get("ungrounded_count", 0)),
            "fallback_alignment_count": int(diag.get("fallback_alignment_count", 0)),
            "occ_idx_invalid_count": int(diag.get("occ_idx_invalid_count", 0)),
            "candidate_count": int(diag.get("candidate_count", 0)),
            "parse_recovered_count": 0,
            "parse_failed_count": 0,
        }
        return out, stats, True

    parse_recovered = 0
    parse_failed = 0
    parse_source = raw_output
    if output_format == OUTPUT_FORMAT_AUX_RATIONALES_STOP:
        entities_part, _ = split_aux_sections(raw_output, delimiter=AUX_RATIONALES_DELIMITER)
        parse_source = entities_part

    payload = _extract_first_json_object(parse_source)
    if payload is None:
        if output_format == OUTPUT_FORMAT_AUX_RATIONALES_STOP:
            # Recovery path: trim to last object close and retry.
            last = parse_source.rfind("}")
            if last >= 0:
                trimmed = parse_source[: last + 1]
                payload = _extract_first_json_object(trimmed)
                if payload is not None:
                    parse_recovered = 1
        if payload is None:
            parse_failed = 1
            return raw_output.strip(), {
            "input_entities": 0,
            "kept_unchanged": 0,
            "fixed_count": 0,
            "dropped_unfound": 0,
            "dedup_dropped": 0,
            "invalid_span_dropped": 0,
            "invalid_entity_dropped": 0,
            "parse_recovered_count": parse_recovered,
            "parse_failed_count": parse_failed,
        }, False

    normalized, stats = _normalize_payload_with_stats(
        payload,
        doc_id=doc_id,
        source_text=source_text,
        boundary_fix=boundary_fix and postprocess_mode == "repair",
        boundary_fix_mismatch_only=boundary_fix_mismatch_only,
        boundary_fix_drop_unfound=boundary_fix_drop_unfound,
        boundary_fix_unique_assignment=boundary_fix_unique_assignment,
        boundary_fix_accent_fold=boundary_fix_accent_fold,
        force_empty_rationale=force_empty_rationale,
    )
    stats["parse_recovered_count"] = parse_recovered
    stats["parse_failed_count"] = parse_failed
    return json.dumps(normalized, ensure_ascii=False), stats, True


def _expand_rows_with_chunks(
    rows: list[dict[str, Any]],
    max_chars: int,
    overlap_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    chunk_rows: list[dict[str, Any]] = []
    chunk_meta: dict[str, dict[str, Any]] = {}

    for row in rows:
        doc_id = str(row["doc_id"])
        text = str(row["text"])
        chunks = chunk_text(
            doc_id=doc_id,
            text=text,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        for chunk in chunks:
            chunk_rows.append({"doc_id": chunk.chunk_id, "text": chunk.text})
            chunk_meta[chunk.chunk_id] = {
                "parent_doc_id": doc_id,
                "start_char": int(chunk.start_char),
                "end_char": int(chunk.end_char),
            }

    return chunk_rows, chunk_meta


def _merge_chunk_outputs(
    base_rows: list[dict[str, Any]],
    chunk_outputs: list[dict[str, Any]],
    chunk_meta: dict[str, dict[str, Any]],
    *,
    postprocess_mode: str,
    boundary_fix: bool,
    boundary_fix_mismatch_only: bool,
    boundary_fix_drop_unfound: bool,
    boundary_fix_unique_assignment: bool,
    boundary_fix_accent_fold: bool,
    force_empty_rationale: bool,
) -> list[dict[str, Any]]:
    parent_text_by_doc_id = {str(row["doc_id"]): str(row["text"]) for row in base_rows}
    merged_entities: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for out in chunk_outputs:
        chunk_doc_id = str(out.get("doc_id", ""))
        meta = chunk_meta.get(chunk_doc_id)
        if meta is None:
            continue
        parent_doc_id = str(meta["parent_doc_id"])
        parent_text = parent_text_by_doc_id.get(parent_doc_id, "")
        if not parent_text:
            continue

        payload = _extract_first_json_object(str(out.get("raw_output", "")))
        if payload is None:
            continue

        chunk_text_value = str(out.get("text", ""))
        normalized, _ = _normalize_payload_with_stats(
            payload,
            doc_id=chunk_doc_id,
            source_text=chunk_text_value,
            boundary_fix=boundary_fix and postprocess_mode == "repair",
            boundary_fix_mismatch_only=boundary_fix_mismatch_only,
            boundary_fix_drop_unfound=boundary_fix_drop_unfound,
            boundary_fix_unique_assignment=boundary_fix_unique_assignment,
            boundary_fix_accent_fold=boundary_fix_accent_fold,
            force_empty_rationale=force_empty_rationale,
        )
        start_char = int(meta["start_char"])

        for ent in normalized.get("entities", []):
            local_start = int(ent["start"])
            local_end = int(ent["end"])
            global_start = local_start + start_char
            global_end = local_end + start_char
            if not (0 <= global_start < global_end <= len(parent_text)):
                continue

            merged_entities[parent_doc_id].append(
                {
                    "start": global_start,
                    "end": global_end,
                    "text": parent_text[global_start:global_end],
                    "type": str(ent["type"]),
                    "rationale": "" if force_empty_rationale else str(ent.get("rationale", "")),
                }
            )

    outputs: list[dict[str, Any]] = []
    for row in base_rows:
        doc_id = str(row["doc_id"])
        text = str(row["text"])
        unique: dict[tuple[int, int, str], dict[str, Any]] = {}
        for ent in merged_entities.get(doc_id, []):
            key = (int(ent["start"]), int(ent["end"]), str(ent["type"]))
            if key not in unique:
                unique[key] = ent

        entities = sorted(
            unique.values(),
            key=lambda e: (int(e["start"]), int(e["end"]), str(e["type"])),
        )
        outputs.append(
            {
                "doc_id": doc_id,
                "text": text,
                "raw_output": json.dumps(
                    {"entities": entities, "meta": {"doc_id": doc_id}},
                    ensure_ascii=False,
                ),
            }
        )

    return outputs


def _run_vllm_openai(
    rows: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    labels: list[str],
    output_format: str,
    prompt_version: str,
    decoding_mode: str,
    decoding_schema: dict[str, Any] | None,
    max_new_tokens: int,
    temperature: float,
    progress_log_every: int,
    vllm_client_concurrency: int,
    boundary_fix: bool,
    boundary_fix_mismatch_only: bool,
    boundary_fix_drop_unfound: bool,
    boundary_fix_unique_assignment: bool,
    boundary_fix_accent_fold: bool,
    force_empty_rationale: bool,
    postprocess_mode: str,
    max_entities_per_doc: int,
    pre_parse_truncate_delimiter: str,
    prompt_template_override: str | None = None,
) -> list[dict[str, Any]]:
    from openai import OpenAI

    thread_local = threading.local()

    def _get_client() -> OpenAI:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(base_url=base_url, api_key=api_key)
            thread_local.client = client
        return client

    response_format = None
    if decoding_mode == "schema":
        if decoding_schema is None:
            raise ValueError("decoding_mode=schema requires a JSON schema")
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "ner_output",
                "schema": decoding_schema,
            },
        }

    def _infer_one(row: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(row["doc_id"])
        text = str(row["text"])
        messages = [
            {"role": "system", "content": "You are a precise clinical NER extraction model."},
            {
                "role": "user",
                "content": _prompt(
                    text,
                    labels,
                    doc_id,
                    output_format,
                    prompt_version,
                    prompt_template_override=prompt_template_override,
                ),
            },
        ]

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            client = _get_client()
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            normalized_raw, post_stats, parsed_ok = _normalize_raw_output(
                content,
                doc_id=doc_id,
                source_text=text,
                output_format=output_format,
                pre_parse_truncate_delimiter=pre_parse_truncate_delimiter,
                allowed_labels=set(labels),
                max_entities_per_doc=max_entities_per_doc,
                postprocess_mode=postprocess_mode,
                boundary_fix=boundary_fix,
                boundary_fix_mismatch_only=boundary_fix_mismatch_only,
                boundary_fix_drop_unfound=boundary_fix_drop_unfound,
                boundary_fix_unique_assignment=boundary_fix_unique_assignment,
                boundary_fix_accent_fold=boundary_fix_accent_fold,
                force_empty_rationale=force_empty_rationale,
            )
            out = {
                "doc_id": doc_id,
                "text": text,
                "raw_output": normalized_raw,
                "postfix_stats": post_stats,
            }
            if not parsed_ok:
                out["normalization_warning"] = "raw_output_not_json"
            return out
        except Exception as exc:  # noqa: BLE001
            return {"doc_id": doc_id, "text": text, "raw_output": "", "error": str(exc)}

    safe_concurrency = max(1, int(vllm_client_concurrency))
    if safe_concurrency == 1:
        outputs = []
        for _, row in _iter_with_progress(rows, desc="infer-vllm", log_every=progress_log_every):
            outputs.append(_infer_one(row))
        return outputs

    total = len(rows)
    started = time.time()
    outputs_by_idx: list[dict[str, Any] | None] = [None] * total
    done = 0

    pbar = None
    tqdm_pref = os.environ.get("INFER_TQDM", "auto").strip().lower()
    if tqdm_pref in {"0", "false", "no", "off"}:
        use_tqdm = False
    elif tqdm_pref in {"1", "true", "yes", "on"}:
        use_tqdm = True
    else:
        use_tqdm = bool(sys.stdout.isatty())
    try:
        if use_tqdm:
            from tqdm.auto import tqdm

            pbar = tqdm(
                total=total,
                desc="infer-vllm",
                unit="doc",
                dynamic_ncols=False,
                mininterval=5.0,
                leave=True,
                file=sys.stdout,
            )
    except Exception:  # noqa: BLE001
        pbar = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=safe_concurrency) as executor:
        future_to_idx = {executor.submit(_infer_one, row): i for i, row in enumerate(rows)}
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            outputs_by_idx[idx] = future.result()
            done += 1

            elapsed = max(time.time() - started, 1e-9)
            rate = done / elapsed
            remaining = (total - done) / rate if rate > 0 else float("inf")

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix_str(f"eta={_format_seconds(remaining)}")

            if progress_log_every > 0 and (done % progress_log_every == 0 or done == total):
                print(
                    f"[progress] infer-vllm: {done}/{total} ({done/total:.1%}) "
                    f"elapsed={_format_seconds(elapsed)} eta={_format_seconds(remaining)} "
                    f"rate={rate:.2f} doc/s",
                    flush=True,
                )

    if pbar is not None:
        pbar.close()

    outputs = [o for o in outputs_by_idx if o is not None]
    return outputs


def _run_transformers(
    rows: list[dict[str, Any]],
    model: str,
    labels: list[str],
    output_format: str,
    prompt_version: str,
    max_new_tokens: int,
    temperature: float,
    allow_bitsandbytes: bool,
    progress_log_every: int,
    batch_size: int,
    group_by_prompt_len: bool,
    boundary_fix: bool,
    boundary_fix_mismatch_only: bool,
    boundary_fix_drop_unfound: bool,
    boundary_fix_unique_assignment: bool,
    boundary_fix_accent_fold: bool,
    force_empty_rationale: bool,
    postprocess_mode: str,
    max_entities_per_doc: int,
    stop_strings: list[str],
    pre_parse_truncate_delimiter: str,
    prompt_template_override: str | None = None,
    padding_side: str | None = None,
    disable_tf32: bool = False,
    save_raw_output: bool = False,
) -> list[dict[str, Any]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Missing transformers/torch for local inference backend. "
            "Install dependencies via setup_env.sh"
        ) from exc

    if not allow_bitsandbytes:
        try:
            import peft.tuners.lora.model as peft_lora_model

            peft_lora_model.is_bnb_available = lambda: False
            peft_lora_model.is_bnb_4bit_available = lambda: False
        except Exception:  # noqa: BLE001
            pass

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if padding_side is not None:
        tokenizer.padding_side = padding_side

    net = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
    net.eval()
    if torch.cuda.is_available() and not disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"[infer-hf] cuda_available={torch.cuda.is_available()} "
        f"device={net.device} batch_size={batch_size} max_new_tokens={max_new_tokens}",
        flush=True,
    )

    outputs = []
    pending_rows: list[dict[str, Any]] = []

    stop_token_patterns = [
        tokenizer.encode(s, add_special_tokens=False) for s in stop_strings if str(s).strip()
    ]
    stop_token_patterns = [p for p in stop_token_patterns if p]

    from transformers import StoppingCriteria

    class _StopOnPattern(StoppingCriteria):
        def __init__(self, patterns: list[list[int]]) -> None:
            self.patterns = patterns

        def __call__(self, input_ids, scores, **kwargs):  # noqa: ANN001
            if not self.patterns:
                return False
            for seq in input_ids:
                seq_list = seq.tolist()
                for pattern in self.patterns:
                    if len(seq_list) >= len(pattern) and seq_list[-len(pattern) :] == pattern:
                        return True
            return False

    stopping_criteria = None
    if stop_token_patterns:
        from transformers import StoppingCriteriaList

        stopping_criteria = StoppingCriteriaList([_StopOnPattern(stop_token_patterns)])

    def _flush_batch(batch_rows: list[dict[str, Any]]) -> None:
        if not batch_rows:
            return

        rows_to_decode = batch_rows
        if group_by_prompt_len:
            rows_to_decode = sorted(
                batch_rows,
                key=lambda r: len(str(r.get("text", ""))),
                reverse=True,
            )

        prompts = []
        for row in rows_to_decode:
            doc_id = str(row["doc_id"])
            text = str(row["text"])
            prompts.append(
                _prompt(
                    text,
                    labels,
                    doc_id,
                    output_format,
                    prompt_version,
                    prompt_template_override=prompt_template_override,
                )
            )

        tokens = tokenizer(prompts, return_tensors="pt", padding=True).to(net.device)
        prompt_lens = tokens["attention_mask"].sum(dim=1).tolist()

        with torch.inference_mode():
            gen_kwargs = {
                **tokens,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0,
                "temperature": temperature if temperature > 0 else None,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if stopping_criteria is not None:
                gen_kwargs["stopping_criteria"] = stopping_criteria
            generated = net.generate(**gen_kwargs)

        for i, row in enumerate(rows_to_decode):
            doc_id = str(row["doc_id"])
            text = str(row["text"])
            out = tokenizer.decode(generated[i][int(prompt_lens[i]) :], skip_special_tokens=True)
            normalized_raw, post_stats, parsed_ok = _normalize_raw_output(
                out,
                doc_id=doc_id,
                source_text=text,
                output_format=output_format,
                pre_parse_truncate_delimiter=pre_parse_truncate_delimiter,
                allowed_labels=set(labels),
                max_entities_per_doc=max_entities_per_doc,
                postprocess_mode=postprocess_mode,
                boundary_fix=boundary_fix,
                boundary_fix_mismatch_only=boundary_fix_mismatch_only,
                boundary_fix_drop_unfound=boundary_fix_drop_unfound,
                boundary_fix_unique_assignment=boundary_fix_unique_assignment,
                boundary_fix_accent_fold=boundary_fix_accent_fold,
                force_empty_rationale=force_empty_rationale,
            )
            row_out = {
                "doc_id": doc_id,
                "text": text,
                "raw_output": normalized_raw,
                "postfix_stats": post_stats,
            }
            if save_raw_output:
                row_out["model_raw_text"] = out
            if not parsed_ok:
                row_out["normalization_warning"] = "raw_output_not_json"
            outputs.append(row_out)

    safe_batch_size = max(1, int(batch_size))
    if stop_token_patterns:
        # Prevent one sequence stop signal from prematurely truncating peers.
        safe_batch_size = 1
    for _, row in _iter_with_progress(rows, desc="infer-hf", log_every=progress_log_every):
        pending_rows.append(row)
        if len(pending_rows) >= safe_batch_size:
            _flush_batch(pending_rows)
            pending_rows = []

    if pending_rows:
        _flush_batch(pending_rows)

    return outputs


def _compute_global_span_consistency(outputs: list[dict[str, Any]]) -> float:
    total = 0
    consistent = 0
    for row in outputs:
        payload = _extract_first_json_object(str(row.get("raw_output", "")))
        if payload is None:
            continue
        entities = payload.get("entities", [])
        if not isinstance(entities, list):
            continue
        source_text = str(row.get("text", ""))
        total += len(entities)
        for ent in entities:
            try:
                start = int(ent["start"])
                end = int(ent["end"])
                mention = str(ent["text"])
            except Exception:  # noqa: BLE001
                continue
            if 0 <= start < end <= len(source_text) and source_text[start:end] == mention:
                consistent += 1
    return (consistent / total) if total else 1.0


def _compute_entities_per_unit(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    total = 0
    for row in rows:
        payload = _extract_first_json_object(str(row.get("raw_output", "")))
        if isinstance(payload, dict) and isinstance(payload.get("entities"), list):
            total += len(payload["entities"])
    return total / len(rows)


def _aggregate_postfix_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    keys = [
        "input_entities",
        "matched_count",
        "unmatched_count",
        "invalid_label_count",
        "ungrounded_count",
        "fallback_alignment_count",
        "occ_idx_invalid_count",
        "dedup_dropped",
        "parse_recovered_count",
        "parse_failed_count",
        "candidate_count",
        "trailing_non_entity_text_count",
        "unexpected_rationales_count",
        "malformed_output_count",
        "parse_stopped_before_eof_count",
    ]
    out = {k: 0 for k in keys}
    for row in rows:
        stats = row.get("postfix_stats")
        if not isinstance(stats, dict):
            continue
        for k in keys:
            try:
                out[k] += int(stats.get(k, 0) or 0)
            except Exception:  # noqa: BLE001
                continue
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D0/D1 inference for a model on a dataset split")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--variant-root",
        default=None,
        help="Optional path containing train/dev/test JSONL for this run.",
    )
    parser.add_argument(
        "--output_format",
        default="json_offsets",
        choices=[
            "json_offsets",
            OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
            OUTPUT_FORMAT_AUX_RATIONALES_STOP,
            OUTPUT_FORMAT_BRACKET_TAGGING,
            OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
            OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
            OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES,
            OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES,
        ],
        help="Prediction output format contract.",
    )
    parser.add_argument("--backend", choices=["vllm_openai", "transformers"], default="vllm_openai")
    parser.add_argument(
        "--prompt-version",
        choices=[PROMPT_VERSION_V1, PROMPT_VERSION_V2],
        default=PROMPT_VERSION_V1,
        help="Prompt contract version used to build the model input.",
    )
    parser.add_argument(
        "--prompt-spec-override-file",
        default=None,
        help=(
            "Optional JSON prompt_spec whose template_prompt is used verbatim. "
            "Used for matched-prompt reruns against historical canonical prompts."
        ),
    )
    parser.add_argument(
        "--decoding",
        choices=["free", "schema", "d0", "d1"],
        default="free",
        help="Decoding mode. d0/d1 are backward-compatible aliases for free/schema.",
    )
    parser.add_argument("--schema-mode", choices=["min", "strict"], default="strict")
    parser.add_argument("--schema_path", default=None, help="Optional path to JSON schema for schema decoding.")
    parser.add_argument(
        "--force_empty_rationale",
        action="store_true",
        default=os.environ.get("INFER_FORCE_EMPTY_RATIONALE", "0") == "1",
        help="Force entity.rationale == \"\" using constrained JSON schema and post-normalization.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("INFER_MAX_NEW_TOKENS", "960")))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--stop-strings",
        default="",
        help="Optional ||-separated stop strings for generation. Leave empty for primary parity.",
    )
    parser.add_argument(
        "--matched-stop-only",
        action="store_true",
        default=os.environ.get("INFER_MATCHED_STOP_ONLY", "0") == "1",
        help=(
            "Keep the normal opt1 bracket-ID rationale prompt/output format, but enable "
            "delimiter stopping and pre-parse truncation at the rationale boundary."
        ),
    )
    parser.add_argument(
        "--pre-parse-truncate-delimiter",
        default=os.environ.get("INFER_PRE_PARSE_TRUNCATE_DELIMITER", ""),
        help=(
            "Optional delimiter used to truncate raw model text before bracket-ID parsing. "
            "Mainly for matched-prompt stop-only diagnostics."
        ),
    )
    parser.add_argument(
        "--disable-matched-stop-auto-truncation",
        action="store_true",
        default=os.environ.get("INFER_DISABLE_MATCHED_STOP_AUTO_TRUNCATION", "0") == "1",
        help=(
            "When used with --matched-stop-only, do not automatically add the same "
            "delimiter as a pre-parse truncation boundary."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("INFER_BATCH_SIZE", "1")),
        help="Local HF backend micro-batch size. Keep small to avoid OOM.",
    )
    parser.add_argument(
        "--group-by-prompt-len",
        action="store_true",
        default=os.environ.get("INFER_GROUP_BY_PROMPT_LEN", "1") == "1",
        help="Sort rows inside each micro-batch by prompt length for more stable throughput.",
    )
    parser.add_argument("--no-group-by-prompt-len", dest="group_by_prompt_len", action="store_false")
    parser.add_argument(
        "--padding-side",
        choices=["left", "right"],
        default=None,
        help="Override tokenizer padding side. Default: use tokenizer's built-in default.",
    )
    parser.add_argument(
        "--no-tf32",
        dest="no_tf32",
        action="store_true",
        default=False,
        help="Disable TF32 for matmul and cuDNN (forces full FP32 precision).",
    )
    parser.add_argument(
        "--save-raw-output",
        action="store_true",
        default=False,
        help="Store pre-normalization model text as model_raw_text in prediction JSONL.",
    )
    parser.add_argument(
        "--chunk-max-chars",
        type=int,
        default=int(os.environ.get("INFER_CHUNK_MAX_CHARS", "1800")),
        help="If >0, split each document into overlapping char chunks before inference.",
    )
    parser.add_argument(
        "--chunk-overlap-chars",
        type=int,
        default=int(os.environ.get("INFER_CHUNK_OVERLAP_CHARS", "200")),
        help="Overlap chars between neighboring chunks when chunking is enabled.",
    )
    parser.add_argument(
        "--progress-log-every",
        type=int,
        default=int(os.environ.get("INFER_PROGRESS_LOG_EVERY", "10")),
        help="Print plain progress+ETA every N docs for SLURM logs.",
    )
    parser.add_argument(
        "--vllm-client-concurrency",
        type=int,
        default=int(os.environ.get("INFER_VLLM_CLIENT_CONCURRENCY", "1")),
        help="Concurrent client requests for backend=vllm_openai. Keep low (e.g., 1-4).",
    )
    parser.add_argument(
        "--allow-bitsandbytes",
        action="store_true",
        default=os.environ.get("RUN_ALLOW_BITSANDBYTES", "0") == "1",
        help="Enable PEFT bitsandbytes dispatch (disabled by default for stability).",
    )
    parser.add_argument(
        "--boundary-fix",
        action="store_true",
        default=os.environ.get("INFER_BOUNDARY_FIX", "1") == "1",
        help="Enable boundary repair post-processing.",
    )
    parser.add_argument("--no-boundary-fix", dest="boundary_fix", action="store_false")
    parser.add_argument(
        "--boundary-fix-mismatch-only",
        action="store_true",
        default=os.environ.get("INFER_BOUNDARY_FIX_MISMATCH_ONLY", "1") == "1",
    )
    parser.add_argument("--no-boundary-fix-mismatch-only", dest="boundary_fix_mismatch_only", action="store_false")
    parser.add_argument(
        "--boundary-fix-drop-unfound",
        action="store_true",
        default=os.environ.get("INFER_BOUNDARY_FIX_DROP_UNFOUND", "1") == "1",
    )
    parser.add_argument("--no-boundary-fix-drop-unfound", dest="boundary_fix_drop_unfound", action="store_false")
    parser.add_argument(
        "--boundary-fix-unique-assignment",
        action="store_true",
        default=os.environ.get("INFER_BOUNDARY_FIX_UNIQUE", "1") == "1",
    )
    parser.add_argument("--no-boundary-fix-unique-assignment", dest="boundary_fix_unique_assignment", action="store_false")
    parser.add_argument(
        "--boundary-fix-accent-fold",
        action="store_true",
        default=os.environ.get("INFER_BOUNDARY_FIX_ACCENT_FOLD", "1") == "1",
    )
    parser.add_argument("--no-boundary-fix-accent-fold", dest="boundary_fix_accent_fold", action="store_false")
    parser.add_argument(
        "--postprocess-mode",
        choices=["strict_parse", "repair"],
        default=os.environ.get("INFER_POSTPROCESS_MODE", "repair"),
        help="strict_parse: no heuristic repair; repair: apply boundary fix pipeline.",
    )
    parser.add_argument(
        "--max-entities-per-doc",
        type=int,
        default=int(os.environ.get("INFER_MAX_ENTITIES_PER_DOC", "128")),
        help="Safety guard used by bracket_tagging parser.",
    )
    parser.add_argument(
        "--min-span-consistency-rate",
        type=float,
        default=float(os.environ.get("INFER_MIN_SPAN_CONSISTENCY_RATE", "0.999")),
        help="Fail run if global span-text consistency falls below this threshold.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--outputs-root", default="outputs/runs")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    output_format = normalize_output_format(args.output_format, for_inference=True)
    stop_strings = [s for s in str(args.stop_strings).split("||") if s]
    prompt_version = str(args.prompt_version).strip().lower()
    pre_parse_truncate_delimiter = str(args.pre_parse_truncate_delimiter or "")
    prompt_spec_override = _load_prompt_spec_override(args.prompt_spec_override_file)
    prompt_template_override = (
        str(prompt_spec_override["template_prompt"]) if prompt_spec_override else None
    )

    config = load_yaml(args.config)
    ds_cfg = _find_dataset(config, args.dataset)
    labels = [str(x) for x in ds_cfg.get("labels", [])]
    if not labels:
        raise ValueError(f"Dataset '{args.dataset}' has empty labels in config")

    decoding_mode = _normalize_decoding_mode(args.decoding)
    if prompt_version == PROMPT_VERSION_V2 and output_format != OUTPUT_FORMAT_PER_ENTITY_RATIONALE:
        raise ValueError(
            "prompt_version=v2 is currently supported only for output_format=per_entity_rationale/json_offsets"
        )
    if output_format != OUTPUT_FORMAT_PER_ENTITY_RATIONALE and decoding_mode == "schema":
        raise ValueError(
            "Schema constrained decoding is currently supported only for output_format=per_entity_rationale/json_offsets"
        )
    if args.force_empty_rationale and decoding_mode != "schema":
        print("[infer] --force_empty_rationale enabled: switching decoding to schema mode.", flush=True)
        decoding_mode = "schema"
    if args.matched_stop_only and output_format != OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES:
        raise ValueError(
            "--matched-stop-only requires output_format=opt1_bracket_id_rationales"
        )
    if args.matched_stop_only:
        if not stop_strings:
            stop_strings = [AUX_RATIONALES_DELIMITER]
        if not pre_parse_truncate_delimiter and not args.disable_matched_stop_auto_truncation:
            pre_parse_truncate_delimiter = AUX_RATIONALES_DELIMITER
    if output_format == OUTPUT_FORMAT_AUX_RATIONALES_STOP and not stop_strings:
        stop_strings = [AUX_RATIONALES_DELIMITER]
    if output_format == OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP and not stop_strings:
        stop_strings = [AUX_RATIONALES_DELIMITER]
    if output_format == OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP and not pre_parse_truncate_delimiter:
        pre_parse_truncate_delimiter = AUX_RATIONALES_DELIMITER
    decoding_schema = _build_decoding_schema(
        decoding_mode=decoding_mode,
        labels=labels,
        schema_mode=args.schema_mode,
        schema_path=args.schema_path,
        force_empty_rationale=args.force_empty_rationale,
    )

    if args.variant_root:
        variant_root = Path(args.variant_root)
    else:
        variant_root = Path("data/variants") / args.dataset / args.regime
    input_path = variant_root / f"{args.split}.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing variant input: {input_path}")

    rows = read_jsonl(input_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    chunking_enabled = args.chunk_max_chars > 0
    chunk_meta: dict[str, dict[str, Any]] = {}
    rows_for_inference = rows
    if chunking_enabled:
        rows_for_inference, chunk_meta = _expand_rows_with_chunks(
            rows=rows,
            max_chars=args.chunk_max_chars,
            overlap_chars=args.chunk_overlap_chars,
        )

    run_id = args.run_id or new_run_id(prefix=f"infer_{args.dataset}_{args.regime}_{decoding_mode}")
    run_paths = init_run_paths(run_id=run_id, outputs_root=args.outputs_root)
    snapshot_config(config, run_paths)

    if prompt_spec_override is not None:
        override_format = str(prompt_spec_override.get("output_format", ""))
        override_version = str(prompt_spec_override.get("prompt_version", ""))
        if override_format and override_format != output_format:
            raise ValueError(
                f"Prompt spec override output_format={override_format} does not match {output_format}"
            )
        if override_version and override_version != prompt_version:
            raise ValueError(
                f"Prompt spec override prompt_version={override_version} does not match {prompt_version}"
            )
        prompt_spec = prompt_spec_override
    else:
        prompt_spec = build_prompt_spec(
            labels=labels,
            output_format=output_format,
            prompt_version=prompt_version,
            dataset_name=args.dataset,
        )
    prompt_hash = sha256_text(serialize_prompt_spec(prompt_spec))
    config_hash = sha256_obj(config)
    protocol_payload = build_protocol_hash_payload(
        training_recipe={"regime": args.regime},
        inference_lock={
            "backend": args.backend,
            "decoding": decoding_mode,
            "temperature": float(args.temperature),
            "max_new_tokens": int(args.max_new_tokens),
            "stop_strings": stop_strings,
            "matched_stop_only": bool(args.matched_stop_only),
            "disable_matched_stop_auto_truncation": bool(args.disable_matched_stop_auto_truncation),
            "pre_parse_truncate_delimiter": pre_parse_truncate_delimiter,
            "output_format": output_format,
            "prompt_version": prompt_version,
        },
        scoring_mode={"official_primary": True, "postprocess_mode": args.postprocess_mode},
        prompt_hash=prompt_hash,
        chunking={"chunk_max_chars": args.chunk_max_chars, "chunk_overlap_chars": args.chunk_overlap_chars},
    )
    protocol_hash = sha256_obj(protocol_payload)

    metadata = {
        "stage": "inference",
        "dataset": args.dataset,
        "regime": args.regime,
        "split": args.split,
        "model": args.model,
        "output_format": output_format,
        "backend": args.backend,
        "decoding": decoding_mode,
        "schema_mode": args.schema_mode,
        "schema_path": args.schema_path,
        "force_empty_rationale": bool(args.force_empty_rationale),
        "prompt_version": prompt_version,
        "stop_strings": stop_strings,
        "matched_stop_only": bool(args.matched_stop_only),
        "disable_matched_stop_auto_truncation": bool(args.disable_matched_stop_auto_truncation),
        "pre_parse_truncate_delimiter": pre_parse_truncate_delimiter,
        "postprocess_mode": args.postprocess_mode,
        "config_hash": config_hash,
        "prompt_hash": prompt_hash,
        "protocol_hash": protocol_hash,
        "prompt_spec": prompt_spec,
        "protocol_payload": protocol_payload,
        "rows": len(rows),
        "rows_for_inference": len(rows_for_inference),
        "variant_root": str(variant_root),
        "chunking_enabled": chunking_enabled,
        "chunk_max_chars": args.chunk_max_chars,
        "chunk_overlap_chars": args.chunk_overlap_chars,
        "vllm_client_concurrency": int(args.vllm_client_concurrency),
        "args": vars(args),
        "environment": _collect_env_fingerprint(),
    }
    write_metadata(metadata, run_paths)
    write_stage_metadata(metadata, run_paths, stage="infer")

    if args.backend == "vllm_openai":
        raw_outputs = _run_vllm_openai(
            rows=rows_for_inference,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            labels=labels,
            output_format=output_format,
            prompt_version=prompt_version,
            decoding_mode=decoding_mode,
            decoding_schema=decoding_schema,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            progress_log_every=args.progress_log_every,
            vllm_client_concurrency=args.vllm_client_concurrency,
            boundary_fix=args.boundary_fix,
            boundary_fix_mismatch_only=args.boundary_fix_mismatch_only,
            boundary_fix_drop_unfound=args.boundary_fix_drop_unfound,
            boundary_fix_unique_assignment=args.boundary_fix_unique_assignment,
            boundary_fix_accent_fold=args.boundary_fix_accent_fold,
            force_empty_rationale=args.force_empty_rationale,
            postprocess_mode=args.postprocess_mode,
            max_entities_per_doc=args.max_entities_per_doc,
            pre_parse_truncate_delimiter=pre_parse_truncate_delimiter,
            prompt_template_override=prompt_template_override,
        )
    else:
        if decoding_mode == "schema":
            raise ValueError("Schema constrained decoding is only supported with backend=vllm_openai")
        raw_outputs = _run_transformers(
            rows=rows_for_inference,
            model=args.model,
            labels=labels,
            output_format=output_format,
            prompt_version=prompt_version,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            allow_bitsandbytes=args.allow_bitsandbytes,
            progress_log_every=args.progress_log_every,
            batch_size=args.batch_size,
            group_by_prompt_len=args.group_by_prompt_len,
            boundary_fix=args.boundary_fix,
            boundary_fix_mismatch_only=args.boundary_fix_mismatch_only,
            boundary_fix_drop_unfound=args.boundary_fix_drop_unfound,
            boundary_fix_unique_assignment=args.boundary_fix_unique_assignment,
            boundary_fix_accent_fold=args.boundary_fix_accent_fold,
            force_empty_rationale=args.force_empty_rationale,
            postprocess_mode=args.postprocess_mode,
            max_entities_per_doc=args.max_entities_per_doc,
            stop_strings=stop_strings,
            pre_parse_truncate_delimiter=pre_parse_truncate_delimiter,
            prompt_template_override=prompt_template_override,
            padding_side=args.padding_side,
            disable_tf32=args.no_tf32,
            save_raw_output=args.save_raw_output,
        )

    if chunking_enabled:
        outputs = _merge_chunk_outputs(
            base_rows=rows,
            chunk_outputs=raw_outputs,
            chunk_meta=chunk_meta,
            postprocess_mode=args.postprocess_mode,
            boundary_fix=args.boundary_fix,
            boundary_fix_mismatch_only=args.boundary_fix_mismatch_only,
            boundary_fix_drop_unfound=args.boundary_fix_drop_unfound,
            boundary_fix_unique_assignment=args.boundary_fix_unique_assignment,
            boundary_fix_accent_fold=args.boundary_fix_accent_fold,
            force_empty_rationale=args.force_empty_rationale,
        )
    else:
        outputs = raw_outputs

    align_diag = _aggregate_postfix_stats(raw_outputs)
    candidate_den = max(1, int(align_diag.get("candidate_count", 0)))
    align_diag["ungrounded_rate"] = float(align_diag.get("ungrounded_count", 0)) / candidate_den
    align_diag["fallback_alignment_rate"] = float(align_diag.get("fallback_alignment_count", 0)) / candidate_den
    align_diag["invalid_label_rate"] = float(align_diag.get("invalid_label_count", 0)) / candidate_den
    align_diag["occ_idx_invalid_rate"] = float(align_diag.get("occ_idx_invalid_count", 0)) / candidate_den
    row_den = max(1, len(raw_outputs))
    align_diag["trailing_non_entity_text_rate"] = (
        float(align_diag.get("trailing_non_entity_text_count", 0)) / row_den
    )
    align_diag["unexpected_rationales_rate"] = (
        float(align_diag.get("unexpected_rationales_count", 0)) / row_den
    )
    align_diag["malformed_output_rate"] = float(align_diag.get("malformed_output_count", 0)) / row_den
    align_diag["parse_stopped_before_eof_rate"] = (
        float(align_diag.get("parse_stopped_before_eof_count", 0)) / row_den
    )

    entities_per_chunk = _compute_entities_per_unit(raw_outputs) if chunking_enabled else None
    entities_per_original_doc = _compute_entities_per_unit(outputs)

    span_consistency = _compute_global_span_consistency(outputs)
    if span_consistency < args.min_span_consistency_rate:
        raise RuntimeError(
            f"Global span-text consistency {span_consistency:.6f} is below threshold "
            f"{args.min_span_consistency_rate:.6f}."
        )

    pred_path = run_paths.predictions / f"{args.dataset}.jsonl"
    write_jsonl(pred_path, outputs)

    metadata["entities_per_chunk"] = entities_per_chunk
    metadata["entities_per_original_doc"] = entities_per_original_doc
    metadata["alignment_diagnostics"] = align_diag
    write_metadata(metadata, run_paths)
    write_stage_metadata(metadata, run_paths, stage="infer")

    print(
        json.dumps(
            {
                "run_id": run_id,
                "predictions": str(pred_path),
                "rows": len(outputs),
                "global_span_consistency_rate": span_consistency,
                "entities_per_chunk": entities_per_chunk,
                "entities_per_original_doc": entities_per_original_doc,
                "alignment_diagnostics": align_diag,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
