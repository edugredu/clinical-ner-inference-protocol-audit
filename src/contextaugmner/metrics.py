from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .chunking import span_text_matches
from .models import DocumentRecord, Entity
from .schemas import validate_payload


@dataclass(frozen=True)
class StrictF1:
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int



def compute_strict_micro_f1(gold_docs: list[DocumentRecord], pred_docs: list[DocumentRecord]) -> StrictF1:
    gold_by_id = {d.doc_id: d for d in gold_docs}
    pred_by_id = {d.doc_id: d for d in pred_docs}
    all_doc_ids = sorted(set(gold_by_id) | set(pred_by_id))

    tp = 0
    fp = 0
    fn = 0

    for doc_id in all_doc_ids:
        gold_set = set(ent.as_key() for ent in gold_by_id.get(doc_id, DocumentRecord(doc_id, "", [])).entities)
        pred_set = set(ent.as_key() for ent in pred_by_id.get(doc_id, DocumentRecord(doc_id, "", [])).entities)

        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return StrictF1(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
    )



def _entities_from_payload(payload: dict[str, Any]) -> list[Entity]:
    return [Entity.from_dict(x) for x in payload.get("entities", [])]



def _as_payload_from_pred_row(row: dict[str, Any]) -> tuple[str, str | None, dict[str, Any] | None, bool]:
    # returns (doc_id, source_text, payload, parsed_ok)
    if "raw_output" in row:
        doc_id = str(row.get("doc_id", ""))
        source_text = row.get("text")
        try:
            payload = json.loads(row["raw_output"])
            return doc_id, source_text, payload, True
        except json.JSONDecodeError:
            return doc_id, source_text, None, False

    if "entities" in row and "doc_id" in row:
        entities = []
        for ent in row.get("entities", []):
            if isinstance(ent, dict) and "rationale" not in ent:
                ent = {**ent, "rationale": ""}
            entities.append(ent)
        payload = {
            "entities": entities,
            "meta": {"doc_id": row["doc_id"]},
        }
        return str(row["doc_id"]), row.get("text"), payload, True

    if "meta" in row and "entities" in row and isinstance(row["meta"], dict):
        doc_id = str(row["meta"].get("doc_id", ""))
        return doc_id, row.get("text"), row, True

    return "", row.get("text"), None, False



def compute_reliability_metrics(
    pred_rows: list[dict[str, Any]],
    gold_by_doc_id: dict[str, DocumentRecord],
    labels: set[str],
    schema: dict[str, Any] | None,
) -> dict[str, Any]:
    total_rows = len(pred_rows)
    parsed_ok = 0
    schema_ok = 0

    total_entities = 0
    entities_type_valid = 0
    entities_grounded = 0
    entities_span_match = 0
    entities_hallucinated = 0
    entities_field_complete = 0
    wrong_occurrence = 0

    missing_field_counter: Counter[str] = Counter()

    for row in pred_rows:
        doc_id, source_text_override, payload, was_parsed = _as_payload_from_pred_row(row)
        if was_parsed:
            parsed_ok += 1
        if payload is None:
            continue

        if schema is not None:
            v = validate_payload(payload, schema)
            if v.is_valid:
                schema_ok += 1

        entities = _entities_from_payload(payload)
        if doc_id and not source_text_override and doc_id in gold_by_doc_id:
            source_text = gold_by_doc_id[doc_id].text
        else:
            source_text = source_text_override or ""

        for ent in entities:
            total_entities += 1

            # Field completeness.
            ent_row = ent.to_dict()
            required_fields = ["start", "end", "text", "type", "rationale"]
            missing = [field for field in required_fields if field not in ent_row]
            if not missing:
                entities_field_complete += 1
            else:
                missing_field_counter.update(missing)

            if ent.type in labels:
                entities_type_valid += 1

            appears = ent.text in source_text if source_text else False
            if appears:
                entities_grounded += 1
            else:
                entities_hallucinated += 1

            if source_text and span_text_matches(source_text, ent, normalize=True):
                entities_span_match += 1

            if source_text and appears and ent.text:
                all_positions = []
                start = source_text.find(ent.text)
                while start != -1:
                    all_positions.append(start)
                    start = source_text.find(ent.text, start + 1)
                if len(all_positions) > 1 and ent.start not in all_positions:
                    wrong_occurrence += 1

    def safe_div(n: int, d: int) -> float:
        return (n / d) if d else 0.0

    result = {
        "total_rows": total_rows,
        "json_parsability_rate": safe_div(parsed_ok, total_rows),
        "schema_compliance_rate": safe_div(schema_ok, total_rows) if schema is not None else None,
        "total_entities": total_entities,
        "type_valid_rate": safe_div(entities_type_valid, total_entities),
        "field_completeness_rate": safe_div(entities_field_complete, total_entities),
        "substring_grounding_rate": safe_div(entities_grounded, total_entities),
        "span_text_consistency_rate": safe_div(entities_span_match, total_entities),
        "hallucination_rate": safe_div(entities_hallucinated, total_entities),
        "wrong_occurrence_rate": safe_div(wrong_occurrence, total_entities),
        "missing_fields": dict(missing_field_counter),
    }
    return result



def parse_prediction_rows_to_documents(pred_rows: list[dict[str, Any]]) -> list[DocumentRecord]:
    docs: list[DocumentRecord] = []
    for row in pred_rows:
        doc_id, source_text, payload, parsed = _as_payload_from_pred_row(row)
        if not parsed or payload is None or not doc_id:
            continue
        entities = _entities_from_payload(payload)
        docs.append(DocumentRecord(doc_id=doc_id, text=str(source_text or ""), entities=entities))
    return docs


def compute_prediction_cardinality_diagnostics(
    pred_rows: list[dict[str, Any]],
    *,
    max_empty_doc_ids: int = 50,
) -> dict[str, Any]:
    """Compute doc-level prediction cardinality after dedup by (start, end, label)."""
    counts: list[int] = []
    empty_doc_ids: list[str] = []

    for idx, row in enumerate(pred_rows):
        doc_id, _, payload, parsed = _as_payload_from_pred_row(row)
        if not doc_id:
            doc_id = f"<row_{idx}>"

        if not parsed or payload is None or not isinstance(payload.get("entities"), list):
            count = 0
        else:
            uniq: set[tuple[int, int, str]] = set()
            for ent in payload.get("entities", []):
                if not isinstance(ent, dict):
                    continue
                try:
                    key = (int(ent["start"]), int(ent["end"]), str(ent["type"]))
                except Exception:  # noqa: BLE001
                    continue
                uniq.add(key)
            count = len(uniq)

        counts.append(count)
        if count == 0 and len(empty_doc_ids) < max_empty_doc_ids:
            empty_doc_ids.append(doc_id)

    n_docs = len(counts)
    total_predicted_entities = int(sum(counts))
    mean_entities_per_doc = (total_predicted_entities / n_docs) if n_docs else 0.0
    empty_doc_count = sum(1 for c in counts if c == 0)
    empty_doc_rate = (empty_doc_count / n_docs) if n_docs else 0.0

    if n_docs:
        sorted_counts = sorted(counts)
        p95_idx = max(0, math.ceil(0.95 * n_docs) - 1)
        p95_entities_per_doc = float(sorted_counts[p95_idx])
    else:
        p95_entities_per_doc = 0.0

    return {
        "n_docs": n_docs,
        "total_predicted_entities": total_predicted_entities,
        "mean_entities_per_doc": float(mean_entities_per_doc),
        "p95_entities_per_doc": float(p95_entities_per_doc),
        "empty_doc_count": int(empty_doc_count),
        "empty_doc_rate": float(empty_doc_rate),
        "empty_doc_ids": empty_doc_ids,
    }
