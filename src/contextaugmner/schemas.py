from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - fallback used in lightweight envs
    Draft202012Validator = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    errors: list[str]



def build_entity_schema(labels: list[str] | None = None, strict: bool = False) -> dict[str, Any]:
    if strict and not labels:
        raise ValueError("Strict schema requires a non-empty label set.")

    entity_props: dict[str, Any] = {
        "start": {"type": "integer", "minimum": 0},
        "end": {"type": "integer", "minimum": 0},
        "text": {"type": "string"},
        "type": {"type": "string"},
        "rationale": {"type": "string"},
    }
    if strict:
        entity_props["type"] = {"type": "string", "enum": sorted(set(labels or []))}

    entity_schema: dict[str, Any] = {
        "type": "object",
        "required": ["start", "end", "text", "type", "rationale"],
        "properties": entity_props,
    }
    if strict:
        entity_schema["additionalProperties"] = False

    root_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["entities", "meta"],
        "properties": {
            "entities": {"type": "array", "items": entity_schema},
            "meta": {
                "type": "object",
                "required": ["doc_id"],
                "properties": {"doc_id": {"type": "string"}},
            },
        },
    }
    if strict:
        root_schema["additionalProperties"] = False
        root_schema["properties"]["meta"]["additionalProperties"] = False
    return root_schema


def build_entity_schema_rationale_empty(labels: list[str] | None = None, strict: bool = False) -> dict[str, Any]:
    schema = build_entity_schema(labels=labels, strict=strict)
    entity_props = schema["properties"]["entities"]["items"]["properties"]
    entity_props["rationale"] = {"type": "string", "const": ""}
    return schema



def build_payload(doc_id: str, entities: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(entities, key=lambda x: (int(x["start"]), int(x["end"]), str(x["type"])))
    return {
        "entities": ordered,
        "meta": {"doc_id": doc_id},
    }



def validate_payload(payload: dict[str, Any], schema: dict[str, Any]) -> ValidationResult:
    if Draft202012Validator is not None:
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(payload), key=lambda e: e.path)
        if not errors:
            return ValidationResult(is_valid=True, errors=[])

        messages = []
        for err in errors:
            loc = "/".join([str(x) for x in err.path])
            messages.append(f"{loc or '<root>'}: {err.message}")
        return ValidationResult(is_valid=False, errors=messages)

    # Minimal fallback validator for environments without jsonschema installed.
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ValidationResult(is_valid=False, errors=["<root>: payload must be an object"])

    if "entities" not in payload or not isinstance(payload["entities"], list):
        errors.append("entities: must be an array")
    if "meta" not in payload or not isinstance(payload["meta"], dict):
        errors.append("meta: must be an object")
    elif not isinstance(payload["meta"].get("doc_id"), str):
        errors.append("meta/doc_id: must be a string")

    root_props = schema.get("properties", {})
    entity_schema = root_props.get("entities", {}).get("items", {})
    required = set(entity_schema.get("required", []))
    type_enum = set(entity_schema.get("properties", {}).get("type", {}).get("enum", []))
    rationale_const = entity_schema.get("properties", {}).get("rationale", {}).get("const", None)
    strict_entities = bool(entity_schema.get("additionalProperties", False))

    entities = payload.get("entities", [])
    if isinstance(entities, list):
        for i, ent in enumerate(entities):
            if not isinstance(ent, dict):
                errors.append(f"entities/{i}: must be an object")
                continue

            missing = sorted(required - set(ent.keys()))
            for field in missing:
                errors.append(f"entities/{i}/{field}: missing required field")

            if strict_entities:
                allowed = {"start", "end", "text", "type", "rationale"}
                extras = sorted(set(ent.keys()) - allowed)
                for extra in extras:
                    errors.append(f"entities/{i}/{extra}: additional property not allowed")

            start = ent.get("start")
            end = ent.get("end")
            if not isinstance(start, int) or start < 0:
                errors.append(f"entities/{i}/start: must be non-negative integer")
            if not isinstance(end, int) or end < 0:
                errors.append(f"entities/{i}/end: must be non-negative integer")
            if isinstance(start, int) and isinstance(end, int) and end < start:
                errors.append(f"entities/{i}/end: must be >= start")

            text = ent.get("text")
            etype = ent.get("type")
            rationale = ent.get("rationale")
            if not isinstance(text, str):
                errors.append(f"entities/{i}/text: must be a string")
            if not isinstance(etype, str):
                errors.append(f"entities/{i}/type: must be a string")
            if not isinstance(rationale, str):
                errors.append(f"entities/{i}/rationale: must be a string")
            if rationale_const is not None and isinstance(rationale, str) and rationale != rationale_const:
                errors.append(f"entities/{i}/rationale: must equal {rationale_const!r}")
            if type_enum and isinstance(etype, str) and etype not in type_enum:
                errors.append(f"entities/{i}/type: must be one of {sorted(type_enum)}")

    return ValidationResult(is_valid=not errors, errors=errors)
