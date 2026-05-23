#!/usr/bin/env python3
"""Build document-level stratification diagnostics from retained predictions.

This script compares R0-normal and R0 matched-batching predictions for the
same dataset/model/seed blocks. It reads frozen JSONL artefacts only; it does
not run model inference or scoring.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/analysis/central_metrics"
TABLES = ROOT / "paper_new/tables"
OUT.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

SEED_METRICS = OUT / "condition_seed_metrics.csv"
DATASET_LABELS = {"distemist": "DisTEMIST", "medprocner": "MedProcNER", "symptemist": "SympTEMIST"}
MODEL_LABELS = {"llama3b": "Llama-3B", "qwen3b": "Qwen2.5-3B"}


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["doc_id"])] = row
    return out


def gold_entities(row: dict[str, Any]) -> set[tuple[int, int, str]]:
    ents = set()
    for ent in row.get("entities", []):
        label = ent.get("type") or ent.get("label")
        if ent.get("start") is not None and ent.get("end") is not None and label:
            ents.add((int(ent["start"]), int(ent["end"]), str(label)))
    return ents


def pred_entities(row: dict[str, Any]) -> set[tuple[int, int, str]]:
    raw = row.get("raw_output", "")
    try:
        obj = json.loads(raw)
    except Exception:
        return set()
    ents = set()
    for ent in obj.get("entities", []):
        label = ent.get("type") or ent.get("label")
        if ent.get("start") is not None and ent.get("end") is not None and label:
            ents.add((int(ent["start"]), int(ent["end"]), str(label)))
    return ents


def metrics(gold: set[tuple[int, int, str]], pred: set[tuple[int, int, str]]) -> dict[str, float | int]:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "pred_entities": len(pred), "empty": int(len(pred) == 0)}


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(rankdata(xs), rankdata(ys))


def quantile_edges(values: list[float]) -> tuple[float, float]:
    vals = sorted(values)
    def q(p: float) -> float:
        idx = p * (len(vals) - 1)
        lo = math.floor(idx); hi = math.ceil(idx)
        if lo == hi:
            return vals[lo]
        return vals[lo] * (hi - idx) + vals[hi] * (idx - lo)
    return q(0.25), q(0.75)


def fmt(x: float | None, nd: int = 3) -> str:
    if x is None:
        return "--"
    return f"{x:.{nd}f}"


# Map retained run IDs for the two conditions.
runs: dict[tuple[str, str, int], dict[str, str]] = defaultdict(dict)
with SEED_METRICS.open(encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        cond = row["condition"]
        if cond not in {"r0_normal", "r0_matched_batching"}:
            continue
        key = (row["dataset"], row["model"], int(row["seed"]))
        runs[key][cond] = row["run_id"]

rows: list[dict[str, Any]] = []
for (dataset, model, seed), pair in sorted(runs.items()):
    if "r0_normal" not in pair or "r0_matched_batching" not in pair:
        continue
    gold = read_jsonl(ROOT / "data/processed" / dataset / "test.jsonl")
    r0 = read_jsonl(ROOT / "outputs/runs" / pair["r0_normal"] / "predictions" / f"{dataset}.jsonl")
    matched = read_jsonl(ROOT / "outputs/runs" / pair["r0_matched_batching"] / "predictions" / f"{dataset}.jsonl")
    for doc_id, grow in gold.items():
        gold_set = gold_entities(grow)
        r0m = metrics(gold_set, pred_entities(r0.get(doc_id, {})))
        mm = metrics(gold_set, pred_entities(matched.get(doc_id, {})))
        rows.append({
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "doc_id": doc_id,
            "text_chars": len(grow.get("text", "")),
            "text_words": len(grow.get("text", "").split()),
            "gold_entities": len(gold_set),
            "r0_empty": r0m["empty"],
            "matched_empty": mm["empty"],
            "r0_pred_entities": r0m["pred_entities"],
            "matched_pred_entities": mm["pred_entities"],
            "r0_recall": r0m["recall"],
            "matched_recall": mm["recall"],
            "delta_recall": mm["recall"] - r0m["recall"],
            "r0_f1": r0m["f1"],
            "matched_f1": mm["f1"],
            "delta_f1": mm["f1"] - r0m["f1"],
        })

fields = list(rows[0].keys())
with (OUT / "document_stratification_rows.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(rows)

# Compact diagnostic correlations.
corr_rows = []
for feature, label in [("text_chars", "Text length"), ("gold_entities", "Gold mentions")]:
    xs = [float(r[feature]) for r in rows]
    for metric, mlabel in [("delta_recall", "Delta recall"), ("delta_f1", "Delta F1")]:
        ys = [float(r[metric]) for r in rows]
        corr_rows.append({"feature": label, "metric": mlabel, "n": len(rows), "spearman_rho": spearman(xs, ys)})
with (OUT / "document_stratification_correlations.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["feature", "metric", "n", "spearman_rho"])
    w.writeheader(); w.writerows(corr_rows)

# Extreme quartile summaries for readable supplement table.
text_q1, text_q3 = quantile_edges([float(r["text_chars"]) for r in rows])
ent_q1, ent_q3 = quantile_edges([float(r["gold_entities"]) for r in rows])
strata = [
    ("Text length", "shortest quartile", lambda r: r["text_chars"] <= text_q1),
    ("Text length", "longest quartile", lambda r: r["text_chars"] >= text_q3),
    ("Gold mentions", "sparsest quartile", lambda r: r["gold_entities"] <= ent_q1),
    ("Gold mentions", "densest quartile", lambda r: r["gold_entities"] >= ent_q3),
]
summary_rows = []
for feature, stratum, pred in strata:
    subset = [r for r in rows if pred(r)]
    summary_rows.append({
        "feature": feature,
        "stratum": stratum,
        "n_doc_blocks": len(subset),
        "r0_empty_rate": mean([float(r["r0_empty"]) for r in subset]),
        "matched_empty_rate": mean([float(r["matched_empty"]) for r in subset]),
        "mean_delta_recall": mean([float(r["delta_recall"]) for r in subset]),
        "mean_delta_f1": mean([float(r["delta_f1"]) for r in subset]),
    })
with (OUT / "document_stratification_summary.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
    w.writeheader(); w.writerows(summary_rows)

tex = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Document-level stratification of the matched-batching effect. Rows are document--dataset--model--seed blocks comparing \texttt{R0-normal} with \texttt{R0 matched-batching}.}",
    r"\label{tab:document-stratification}",
    r"\scriptsize",
    r"\begin{tabular}{llrrrr}",
    r"\toprule",
    r"Feature & Stratum & Doc-blocks & R0 empty & Matched empty & Mean $\Delta$F1 \\",
    r"\midrule",
]
for r in summary_rows:
    tex.append(f"{r['feature']} & {r['stratum']} & {r['n_doc_blocks']} & {fmt(r['r0_empty_rate'])} & {fmt(r['matched_empty_rate'])} & {fmt(r['mean_delta_f1'])} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(TABLES / "document_stratification_summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

tex = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Rank correlations between document characteristics and the matched-batching improvement.}",
    r"\label{tab:document-stratification-correlations}",
    r"\scriptsize",
    r"\begin{tabular}{llrr}",
    r"\toprule",
    r"Feature & Outcome & Doc-blocks & Spearman $\rho$ \\",
    r"\midrule",
]
for r in corr_rows:
    tex.append(f"{r['feature']} & {r['metric']} & {r['n']} & {fmt(r['spearman_rho'])} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(TABLES / "document_stratification_correlations.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

print(f"Wrote {OUT / 'document_stratification_rows.csv'}")
print(f"Wrote {OUT / 'document_stratification_summary.csv'}")
print(f"Wrote {OUT / 'document_stratification_correlations.csv'}")
print(f"Wrote {TABLES / 'document_stratification_summary.tex'}")
print(f"Wrote {TABLES / 'document_stratification_correlations.tex'}")
