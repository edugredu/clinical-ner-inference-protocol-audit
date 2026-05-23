#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contextaugmner.config_utils import load_yaml
from contextaugmner.io_utils import load_document_records, read_jsonl
from contextaugmner.metrics import (
    compute_reliability_metrics,
    compute_strict_micro_f1,
    parse_prediction_rows_to_documents,
)
from contextaugmner.schemas import build_entity_schema


def _collect_env_fingerprint() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for module_name in ["pandas", "numpy", "jsonschema"]:
        try:
            versions[module_name] = importlib.metadata.version(module_name)
        except Exception:  # noqa: BLE001
            versions[module_name] = None
    return {"python": sys.version, "versions": versions}



def _evaluate_one(
    gold_path: Path,
    pred_path: Path,
    labels: list[str],
    schema_mode: str,
) -> dict[str, Any]:
    gold_docs = load_document_records(gold_path)
    gold_by_doc_id = {d.doc_id: d for d in gold_docs}

    pred_rows = read_jsonl(pred_path)
    pred_docs = parse_prediction_rows_to_documents(pred_rows)

    strict = compute_strict_micro_f1(gold_docs=gold_docs, pred_docs=pred_docs)

    schema = None
    if schema_mode == "min":
        schema = build_entity_schema(labels=labels, strict=False)
    elif schema_mode == "strict":
        schema = build_entity_schema(labels=labels, strict=True)

    reliability = compute_reliability_metrics(
        pred_rows=pred_rows,
        gold_by_doc_id=gold_by_doc_id,
        labels=set(labels),
        schema=schema,
    )

    return {
        "strict_micro": {
            "precision": strict.precision,
            "recall": strict.recall,
            "f1": strict.f1,
            "tp": strict.true_positive,
            "fp": strict.false_positive,
            "fn": strict.false_negative,
        },
        "reliability": reliability,
        "n_gold_docs": len(gold_docs),
        "n_pred_docs_parsed": len(pred_docs),
        "labels": labels,
        "schema_mode": schema_mode,
    }



def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all dataset predictions under a run directory")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True, help="outputs/runs/<run_id>")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--schema", default="strict", choices=["none", "min", "strict"])
    args = parser.parse_args()

    config = load_yaml(args.config)
    run_dir = Path(args.run_dir)
    pred_dir = run_dir / "predictions"
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    internal_dir = metrics_dir / "internal"
    internal_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "split": args.split,
        "schema": args.schema,
        "environment": _collect_env_fingerprint(),
        "datasets": {},
    }
    infer_meta_path = run_dir / "metadata.infer.json"
    if infer_meta_path.exists():
        infer_meta = json.loads(infer_meta_path.read_text(encoding="utf-8"))
        for key in ["config_hash", "prompt_hash", "protocol_hash", "output_format"]:
            if key in infer_meta:
                summary[key] = infer_meta[key]

    for ds in config.get("datasets", []):
        name = str(ds["name"])
        labels = [str(x) for x in ds.get("labels", [])]
        gold_path = Path(ds.get(f"{args.split}_path", f"data/processed/{name}/{args.split}.jsonl"))
        pred_path = pred_dir / f"{name}.jsonl"

        if not pred_path.exists():
            summary["datasets"][name] = {"status": "missing_prediction", "path": str(pred_path)}
            continue
        if not gold_path.exists():
            summary["datasets"][name] = {"status": "missing_gold", "path": str(gold_path)}
            continue

        result = _evaluate_one(
            gold_path=gold_path,
            pred_path=pred_path,
            labels=labels,
            schema_mode=args.schema,
        )
        summary["datasets"][name] = result

        (internal_dir / f"{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        # Backward compatibility with prior tooling.
        (metrics_dir / f"{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    (internal_dir / "summary_internal.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (metrics_dir / "summary_internal.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Backward compatibility with prior tooling.
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "metadata.eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
