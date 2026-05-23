from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config_utils import dump_yaml


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    root: Path
    predictions: Path
    metrics: Path
    logs: Path



def new_run_id(prefix: str = "run") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    return f"{prefix}_{ts}"



def init_run_paths(run_id: str, outputs_root: str | Path = "outputs/runs") -> RunPaths:
    root = Path(outputs_root) / run_id
    predictions = root / "predictions"
    metrics = root / "metrics"
    logs = root / "logs"
    for path in (predictions, metrics, logs):
        path.mkdir(parents=True, exist_ok=True)
    return RunPaths(run_id=run_id, root=root, predictions=predictions, metrics=metrics, logs=logs)



def snapshot_config(config: dict[str, Any], run_paths: RunPaths) -> Path:
    out_path = run_paths.root / "config_snapshot.yaml"
    dump_yaml(config, out_path)
    return out_path



def write_metadata(metadata: dict[str, Any], run_paths: RunPaths) -> Path:
    out_path = run_paths.root / "metadata.json"
    out_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def write_stage_metadata(metadata: dict[str, Any], run_paths: RunPaths, stage: str) -> Path:
    safe_stage = str(stage).strip().lower() or "stage"
    out_path = run_paths.root / f"metadata.{safe_stage}.json"
    out_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path
