#!/usr/bin/env python3
"""Build uncertainty and diagnostic tables for the central revision.

All inputs are frozen experiment artefacts already present in the repository.
No training or inference is run by this script.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/analysis/central_metrics"
TABLES = ROOT / "paper_new/tables"
OUT.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

COND_LABELS = {
    "r0_normal": "R0-normal",
    "r0_auxstop_historical": "Historical R0-AuxStop",
    "r1_normal": "R1-normal",
    "r1_auxstop": "R1-AuxStop",
    "r0_matched_stop_truncation": "R0-matched-stop/truncation",
    "r0_matched_batching": "R0 matched-batching",
    "r0_online_stop_only": "R0 online-stop-only",
    "r0_offline_truncate": "R0 offline-truncate",
}
DATASET_LABELS = {"distemist": "DisTEMIST", "medprocner": "MedProcNER", "symptemist": "SympTEMIST"}
MODEL_LABELS = {"llama3b": "Llama-3B", "qwen3b": "Qwen2.5-3B"}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f(x: Any) -> float | None:
    if x is None or x == "":
        return None
    try:
        return float(x)
    except Exception:
        return None


def seed_from_run_id(run_id: str) -> int | None:
    m = re.search(r"seed(\d+)", run_id)
    return int(m.group(1)) if m else None


def norm_model(value: str) -> str:
    s = str(value).lower()
    if "qwen" in s:
        return "qwen3b"
    if "llama" in s:
        return "llama3b"
    return s


def internal_metrics(run_id: str, dataset: str) -> dict[str, float | int | None]:
    path = ROOT / "outputs/runs" / run_id / "metrics/internal" / f"{dataset}.json"
    out: dict[str, float | int | None] = {
        "tp": None,
        "fp": None,
        "fn": None,
        "total_entities_internal": None,
        "span_text_consistency_rate": None,
    }
    if not path.exists():
        return out
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return out
    strict = obj.get("strict_micro") or {}
    rel = obj.get("reliability") or {}
    for key in ["tp", "fp", "fn"]:
        if strict.get(key) is not None:
            out[key] = int(strict[key])
    if rel.get("total_entities") is not None:
        out["total_entities_internal"] = int(rel["total_entities"])
    if rel.get("span_text_consistency_rate") is not None:
        out["span_text_consistency_rate"] = float(rel["span_text_consistency_rate"])
    return out


def official_metrics(run_id: str, dataset: str) -> dict[str, float | None]:
    path = ROOT / "outputs/runs" / run_id / "metrics/official" / f"{dataset}.json"
    out = {"precision": None, "recall": None, "f1": None}
    if not path.exists():
        return out
    try:
        metrics = (json.loads(path.read_text(encoding="utf-8")).get("metrics") or {})
    except Exception:
        return out
    out["precision"] = f(metrics.get("precision"))
    out["recall"] = f(metrics.get("recall"))
    out["f1"] = f(metrics.get("f1"))
    return out


def empty_doc_metrics(run_id: str) -> dict[str, float | None]:
    path = ROOT / "outputs/analysis" / f"empty_docs_{run_id}.json"
    out = {
        "empty_doc_rate": None,
        "mean_entities_per_doc": None,
        "total_predicted_entities": None,
    }
    if not path.exists():
        return out
    try:
        diagnostics = (json.loads(path.read_text(encoding="utf-8")).get("diagnostics") or {})
    except Exception:
        return out
    out["empty_doc_rate"] = f(diagnostics.get("empty_doc_rate"))
    out["mean_entities_per_doc"] = f(diagnostics.get("mean_entities_per_doc"))
    out["total_predicted_entities"] = f(diagnostics.get("total_predicted_entities"))
    return out


records: list[dict[str, Any]] = []

# Primary grid: R0-normal, R1-normal, R1-AuxStop.
main_rows = read_csv(ROOT / "outputs/analysis/main_matrix_registry_20260309T181226Z.csv")
main_map = {"opt1_r0": "r0_normal", "opt1_r1_normal": "r1_normal", "opt1_r1_auxstop": "r1_auxstop"}
for r in main_rows:
    cond = main_map.get(r.get("config", ""))
    if not cond:
        continue
    dataset = r["dataset"].lower()
    model = r["model"].lower()
    seed = int(r["seed"])
    run_id = r["run_id"]
    rec = {
        "condition": cond,
        "condition_label": COND_LABELS[cond],
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "run_id": run_id,
        "precision": f(r.get("official_precision")),
        "recall": f(r.get("official_recall")),
        "f1": f(r.get("official_f1")),
        "empty_doc_rate": None,
        "mean_entities_per_doc": None,
        "total_predicted_entities": None,
        "batch_size": None,
        "prompt_hash": r.get("prompt_hash"),
        "protocol_hash": r.get("protocol_hash"),
    }
    rec.update(internal_metrics(run_id, dataset))
    records.append(rec)

# Historical R0-AuxStop.
for r in read_csv(ROOT / "outputs/analysis/r0stop_ablation_runs_20260310T154538Z.csv"):
    if r.get("status") not in {"pass", "completed"}:
        continue
    cond = "r0_auxstop_historical"
    dataset = r["dataset"].lower()
    run_id = r["run_id"]
    rec = {
        "condition": cond,
        "condition_label": COND_LABELS[cond],
        "dataset": dataset,
        "model": r["model"].lower(),
        "seed": int(r["seed"]),
        "run_id": run_id,
        "precision": f(r.get("official_precision")),
        "recall": f(r.get("official_recall")),
        "f1": f(r.get("official_f1")),
        "empty_doc_rate": f(r.get("empty_doc_rate")),
        "mean_entities_per_doc": f(r.get("mean_entities_per_doc")),
        "total_predicted_entities": f(r.get("total_predicted_entities")),
        "batch_size": 64,
        "prompt_hash": r.get("prompt_hash"),
        "protocol_hash": r.get("protocol_hash"),
    }
    rec.update(internal_metrics(run_id, dataset))
    records.append(rec)

# Matched stop/truncation rows, one file per run; deduplicate by run_id.
seen = set()
for path in sorted((ROOT / "outputs/analysis").glob("matched_stop_ablation_internal_rows_*.csv")):
    for r in read_csv(path):
        run_id = r.get("run_id", "")
        if not run_id or run_id in seen:
            continue
        seen.add(run_id)
        cond = "r0_matched_stop_truncation"
        dataset = r["dataset"].lower()
        seed = seed_from_run_id(run_id)
        if seed is None:
            continue
        model = norm_model(r.get("model", run_id))
        if model not in MODEL_LABELS:
            # Some early one-row CSVs stored only a selected-model path without
            # the compact model alias. The canonical 18-run grid is recovered
            # explicitly below from run directories, so ambiguous rows can be
            # safely skipped here.
            continue
        rec = {
            "condition": cond,
            "condition_label": COND_LABELS[cond],
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "run_id": run_id,
            "precision": f(r.get("official_precision")),
            "recall": f(r.get("official_recall")),
            "f1": f(r.get("official_f1")),
            "empty_doc_rate": f(r.get("empty_doc_rate")),
            "mean_entities_per_doc": f(r.get("mean_entities_per_doc")),
            "total_predicted_entities": f(r.get("total_predicted_entities")),
            "batch_size": 64,
            "prompt_hash": r.get("prompt_hash"),
            "protocol_hash": r.get("protocol_hash"),
        }
        rec.update(internal_metrics(run_id, dataset))
        records.append(rec)

# Some matched-stop rows are easier to recover directly from the frozen run
# directories than from one-row analysis CSVs. Add the canonical 18-run grid
# explicitly; the later deduplication step preserves one row per block.
for dataset in ["distemist", "medprocner", "symptemist"]:
    for model in ["llama3b", "qwen3b"]:
        for seed in [0, 1, 2]:
            run_id = f"train_{dataset}_opt1_r0_{model}_seed{seed}_infer_matchedstop"
            metrics = official_metrics(run_id, dataset)
            if metrics["f1"] is None:
                continue
            cond = "r0_matched_stop_truncation"
            rec = {
                "condition": cond,
                "condition_label": COND_LABELS[cond],
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "run_id": run_id,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "empty_doc_rate": None,
                "mean_entities_per_doc": None,
                "total_predicted_entities": None,
                "batch_size": 64,
                "prompt_hash": None,
                "protocol_hash": None,
            }
            rec.update(internal_metrics(run_id, dataset))
            records.append(rec)

# Execution controls.
control_files = {
    "r0_matched_batching": ROOT / "outputs/analysis/matched_controls/matched_batching_final.csv",
    "r0_online_stop_only": ROOT / "outputs/analysis/matched_controls/online_stop_only_final.csv",
    "r0_offline_truncate": ROOT / "outputs/analysis/matched_controls/offline_truncate_final.csv",
}
for cond, path in control_files.items():
    for r in read_csv(path):
        if r.get("status") not in {"completed", "pass"}:
            continue
        dataset = r["dataset"].lower()
        run_id = r["run_id"]
        rec = {
            "condition": cond,
            "condition_label": COND_LABELS[cond],
            "dataset": dataset,
            "model": r["model"].lower(),
            "seed": int(r["seed"]),
            "run_id": run_id,
            "precision": f(r.get("official_precision")),
            "recall": f(r.get("official_recall")),
            "f1": f(r.get("official_f1")),
            "empty_doc_rate": f(r.get("empty_doc_rate")),
            "mean_entities_per_doc": f(r.get("mean_entities_per_doc")),
            "total_predicted_entities": f(r.get("total_predicted_entities")),
            "batch_size": int(float(r.get("batch_size") or 0)),
            "prompt_hash": r.get("prompt_hash"),
            "protocol_hash": r.get("protocol_hash"),
        }
        rec.update(internal_metrics(run_id, dataset))
        records.append(rec)

for rec in records:
    empty = empty_doc_metrics(rec["run_id"])
    for key, value in empty.items():
        if rec.get(key) is None and value is not None:
            rec[key] = value

# Deduplicate records by condition/dataset/model/seed, preferring rows with F1.
by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
for r in records:
    key = (r["condition"], r["dataset"], r["model"], int(r["seed"]))
    if key not in by_key or by_key[key].get("f1") is None:
        by_key[key] = r
records = sorted(by_key.values(), key=lambda r: (r["condition"], r["dataset"], r["model"], r["seed"]))

# Write seed-level metrics.
seed_path = OUT / "condition_seed_metrics.csv"
fields = [
    "condition", "condition_label", "dataset", "model", "seed", "run_id",
    "precision", "recall", "f1", "empty_doc_rate", "mean_entities_per_doc", "total_predicted_entities",
    "tp", "fp", "fn", "span_text_consistency_rate", "batch_size", "prompt_hash", "protocol_hash",
]
with seed_path.open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in records:
        w.writerow({k: r.get(k) for k in fields})


def summarise(vals: list[float]) -> dict[str, float | int | None]:
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "se": None, "min": None, "max": None}
    sd = stdev(vals) if len(vals) > 1 else 0.0
    return {"n": len(vals), "mean": mean(vals), "sd": sd, "se": sd / math.sqrt(len(vals)) if vals else None, "min": min(vals), "max": max(vals)}

# Block-level summaries.
block_rows = []
for (cond, dataset, model), group in sorted(defaultdict(list, {k: [] for k in []}).items()):
    pass
groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
for r in records:
    groups[(r["condition"], r["dataset"], r["model"])].append(r)
for (cond, dataset, model), group in sorted(groups.items()):
    s = summarise([r["f1"] for r in group if r.get("f1") is not None])
    block_rows.append({
        "condition": cond,
        "condition_label": COND_LABELS[cond],
        "dataset": dataset,
        "model": model,
        "n": s["n"],
        "f1_mean": s["mean"],
        "f1_sd": s["sd"],
        "f1_se": s["se"],
        "f1_min": s["min"],
        "f1_max": s["max"],
    })
with (OUT / "condition_block_uncertainty.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(block_rows[0].keys()))
    w.writeheader(); w.writerows(block_rows)

# Grand summaries for diagnostics.
grand_rows = []
for cond in COND_LABELS:
    group = [r for r in records if r["condition"] == cond]
    if not group:
        continue
    row = {"condition": cond, "condition_label": COND_LABELS[cond], "n": len(group)}
    for metric in ["precision", "recall", "f1", "empty_doc_rate", "mean_entities_per_doc", "total_predicted_entities", "tp", "fp", "fn"]:
        s = summarise([r[metric] for r in group if r.get(metric) is not None])
        row[f"{metric}_mean"] = s["mean"]
        row[f"{metric}_sd"] = s["sd"]
    grand_rows.append(row)
with (OUT / "condition_grand_diagnostics.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(grand_rows[0].keys()))
    w.writeheader(); w.writerows(grand_rows)

# Paired contrasts.
record_index = {(r["condition"], r["dataset"], r["model"], int(r["seed"])): r for r in records}
contrasts = [
    ("Matched batching - R0-normal", "r0_matched_batching", "r0_normal"),
    ("Online stop only - matched batching", "r0_online_stop_only", "r0_matched_batching"),
    ("Offline truncate - matched batching", "r0_offline_truncate", "r0_matched_batching"),
    ("Matched stop/truncation - historical AuxStop", "r0_matched_stop_truncation", "r0_auxstop_historical"),
]
paired_rows = []
for label, a, b in contrasts:
    vals = []
    for dataset in sorted({r["dataset"] for r in records}):
        for model in sorted({r["model"] for r in records}):
            for seed in [0, 1, 2]:
                ra = record_index.get((a, dataset, model, seed))
                rb = record_index.get((b, dataset, model, seed))
                if ra and rb and ra.get("f1") is not None and rb.get("f1") is not None:
                    vals.append(float(ra["f1"]) - float(rb["f1"]))
    s = summarise(vals)
    paired_rows.append({
        "contrast": label,
        "n_pairs": s["n"],
        "mean_delta_f1": s["mean"],
        "sd_delta_f1": s["sd"],
        "se_delta_f1": s["se"],
        "min_delta_f1": s["min"],
        "max_delta_f1": s["max"],
        "positive_pairs": sum(1 for v in vals if v > 0),
        "negative_pairs": sum(1 for v in vals if v < 0),
        "zero_pairs": sum(1 for v in vals if abs(v) < 1e-12),
    })
with (OUT / "paired_contrasts.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()))
    w.writeheader(); w.writerows(paired_rows)

# LaTeX helpers.
def fmt(x: Any, nd=4) -> str:
    if x is None or x == "":
        return "--"
    return f"{float(x):.{nd}f}"

def fmt3(x: Any) -> str:
    if x is None or x == "":
        return "--"
    return f"{float(x):.3f}"

# Main compact uncertainty table.
tex = [r"\begin{table}[t]", r"\centering", r"\caption{Paired uncertainty summaries for the central inference-protocol contrasts. Deltas are computed over matched dataset--model--seed blocks.}", r"\label{tab:paired-protocol-contrasts}", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrr}", r"\toprule", r"Contrast & Pairs & Mean $\Delta$F1 & SD & Range \\", r"\midrule"]
for r in paired_rows:
    tex.append(f"{r['contrast']} & {r['n_pairs']} & {fmt(r['mean_delta_f1'])} & {fmt(r['sd_delta_f1'])} & {fmt(r['min_delta_f1'])} to {fmt(r['max_delta_f1'])} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
(TABLES / "paired_protocol_contrasts.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

# Supplement diagnostic grand table.
sel = ["r0_normal", "r0_auxstop_historical", "r0_matched_stop_truncation", "r0_matched_batching", "r0_online_stop_only", "r0_offline_truncate"]
tex = [r"\begin{table}[t]", r"\centering", r"\caption{Grand-mean diagnostic summary for the R0 mechanism and execution controls. Values are means over dataset--model--seed runs.}", r"\label{tab:diagnostic-grand-summary}", r"\scriptsize", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Condition & P & R & F1 & Empty-doc rate & Entities/doc & Pred. entities \\", r"\midrule"]
bycond = {r["condition"]: r for r in grand_rows}
for cond in sel:
    r = bycond[cond]
    tex.append(f"{COND_LABELS[cond]} & {fmt(r['precision_mean'])} & {fmt(r['recall_mean'])} & {fmt(r['f1_mean'])} & {fmt(r['empty_doc_rate_mean'])} & {fmt3(r['mean_entities_per_doc_mean'])} & {fmt3(r['total_predicted_entities_mean'])} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
(TABLES / "diagnostic_grand_summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

# Supplement seed uncertainty table: block means and SD for mechanism controls only.
mechanism_conditions = ["r0_normal", "r0_auxstop_historical", "r0_matched_batching", "r0_online_stop_only", "r0_offline_truncate"]
tex = [r"\begin{table}[t]", r"\centering", r"\caption{Block-level F1 uncertainty for the main mechanism-control conditions. Each cell reports mean (SD) over three seeds.}", r"\label{tab:block-f1-uncertainty}", r"\scriptsize", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llrrrrr}", r"\toprule", r"Dataset & Model & R0-normal & Hist. AuxStop & Matched batching & Online stop only & Offline trunc. \\", r"\midrule"]
block_index = {(r["condition"], r["dataset"], r["model"]): r for r in block_rows}
for dataset in ["distemist", "medprocner", "symptemist"]:
    for model in ["llama3b", "qwen3b"]:
        cells = []
        for cond in mechanism_conditions:
            r = block_index.get((cond, dataset, model))
            cells.append("--" if not r else f"{fmt3(r['f1_mean'])} ({fmt3(r['f1_sd'])})")
        tex.append(f"{DATASET_LABELS[dataset]} & {MODEL_LABELS[model]} & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
(TABLES / "block_f1_uncertainty.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

print(f"Wrote {seed_path}")
print(f"Wrote {OUT / 'paired_contrasts.csv'}")
print(f"Wrote {TABLES / 'paired_protocol_contrasts.tex'}")
print(f"Wrote {TABLES / 'diagnostic_grand_summary.tex'}")
print(f"Wrote {TABLES / 'block_f1_uncertainty.tex'}")
