from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def stable_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def sha256_file(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def build_protocol_hash_payload(
    *,
    training_recipe: dict[str, Any],
    inference_lock: dict[str, Any],
    scoring_mode: dict[str, Any],
    prompt_hash: str,
    chunking: dict[str, Any],
) -> dict[str, Any]:
    return {
        "training_recipe": training_recipe,
        "inference_lock": inference_lock,
        "scoring_mode": scoring_mode,
        "prompt_hash": prompt_hash,
        "chunking": chunking,
    }

