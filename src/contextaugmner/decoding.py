from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .schemas import validate_payload



def decode_with_model(
    model_generate: Callable[[str], dict[str, Any]],
    prompt: str,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generic interface for D0/D1 integrations.

    `model_generate` should return a parsed payload dict shaped like:
    {"entities": [...], "meta": {"doc_id": "..."}}
    """
    payload = model_generate(prompt)
    if schema is not None:
        result = validate_payload(payload, schema)
        if not result.is_valid:
            errors = "; ".join(result.errors[:3])
            raise ValueError(f"Schema validation failed: {errors}")
    return payload
