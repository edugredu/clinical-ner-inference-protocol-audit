#!/usr/bin/env python3
"""Analyze padding-side and sort-order ablation results.

Reads metrics/summary.json from pad_{cond}_{dataset}_{model}_seed{s} runs
and the R0-normal baseline from condition_seed_metrics.csv.

Conditions:
  right_sorted   — default R0-normal (right-pad, sorted by length)
  left_sorted    — left-pad, sorted
  left_unsorted  — left-pad, unsorted
  right_unsorted — right-pad, unsorted

Produces:
  - outputs/analysis/padding_ablations.csv
  - paper_new/tables/padding_ablation_results.tex
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "outputs/runs"
BASELINE_CSV = ROOT / "outputs/analysis/central_metrics/condition_seed_metrics.csv"
OUT_CSV = ROOT / "outputs/analysis/padding_ablations.csv"
OUT_TEX = ROOT / "paper_new/tables/padding_ablation_results.tex"

CONDITIONS = ["right_sorted", "left_sorted", "left_unsorted", "right_unsorted"]
COND_LABELS = {
    "right_sorted":   r"Right-pad, sorted (R0-normal default)",
    "left_sorted":    r"Left-pad, sorted",
    "left_unsorted":  r"Left-pad, unsorted",
    "right_unsorted": r"Right-pad, unsorted",
}
DATASETS = ["distemist", "medprocner", "symptemist"]
MODELS = ["llama3b", "qwen3b"]
DATASET_LABELS = {
    "distemist": "DisTEMIST",
    "medprocner": "MedProcNER",
    "symptemist": "SympTEMIST",
}
MODEL_LABELS = {"llama3b": "Llama-3.2-3B", "qwen3b": "Qwen2.5-3B"}


def load_f1(run_dir: Path, dataset: str) -> float | None:
    summary = run_dir / "metrics" / "summary.json"
    if not summary.exists():
        return None
    data = json.loads(summary.read_text())
    return data.get("datasets", {}).get(dataset, {}).get("strict_micro", {}).get("f1")


def load_baseline() -> dict[tuple, float]:
    """Load R0-normal F1 from existing condition_seed_metrics.csv."""
    if not BASELINE_CSV.exists():
        return {}
    baseline: dict[tuple, list[float]] = defaultdict(list)
    with BASELINE_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["condition"] == "r0_normal":
                baseline[(row["dataset"], row["model"])].append(float(row["f1"]))
    return {k: sum(v) / len(v) for k, v in baseline.items()}


# Same outlier exclusion as batch-size sweep (varadero hardware anomaly)
EXCLUDED = {("medprocner", "qwen3b", 1)}


def main() -> None:
    rows: list[dict] = []

    for run_dir in sorted(RUNS_ROOT.glob("pad_*")):
        m = re.match(r"pad_(left_sorted|left_unsorted|right_sorted|right_unsorted)_(\w+)_(llama3b|qwen3b)_seed(\d+)$",
                     run_dir.name)
        if not m:
            continue
        cond, dataset, model, seed = m[1], m[2], m[3], int(m[4])
        if (dataset, model, seed) in EXCLUDED:
            continue
        f1 = load_f1(run_dir, dataset)
        if f1 is None:
            print(f"[warn] missing metrics: {run_dir.name}", file=sys.stderr)
            continue
        rows.append({"condition": cond, "dataset": dataset, "model": model,
                     "seed": seed, "f1": f1, "run_id": run_dir.name})

    if not rows:
        print("No padding ablation results found. Run eval_ablations.sbatch first.", file=sys.stderr)
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["condition", "dataset", "model", "seed", "f1", "run_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {OUT_CSV}")

    # Mean F1 per (condition, dataset, model) across seeds
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["dataset"], r["model"])].append(r["f1"])
    means: dict[tuple, float] = {k: sum(v) / len(v) for k, v in grouped.items()}

    baseline = load_baseline()
    _write_tex(means, baseline)
    _print_summary(means, baseline)


def _write_tex(means: dict[tuple, float], baseline: dict[tuple, float]) -> None:
    # Compact two-row layout: 3 blocks per row, resized to fit.
    # Sort order has no effect, so only padding side is reported.
    blocks_row1 = [("distemist", "llama3b"), ("distemist", "qwen3b"),
                   ("medprocner", "llama3b"), ("medprocner", "qwen3b")]
    blocks_row2 = [("symptemist", "llama3b"), ("symptemist", "qwen3b")]

    abbrev = {
        ("distemist",  "llama3b"): "DisTEM/Llama",
        ("distemist",  "qwen3b"):  "DisTEM/Qwen",
        ("medprocner", "llama3b"): "MedProc/Llama",
        ("medprocner", "qwen3b"):  "MedProc/Qwen",
        ("symptemist", "llama3b"): "SympTEM/Llama",
        ("symptemist", "qwen3b"):  "SympTEM/Qwen",
    }

    def block_cells(blocks: list, right_cond: str = "right_sorted",
                    left_cond: str = "left_sorted") -> tuple[str, str]:
        right_row, left_row = "", ""
        for ds, mdl in blocks:
            right_f1 = means.get((right_cond, ds, mdl))
            left_f1  = means.get((left_cond, ds, mdl))
            if right_f1 is None:
                right_row += " & — & —"
            else:
                right_row += f" & {right_f1:.4f} & —"
            if left_f1 is None or right_f1 is None:
                left_row += " & — & —"
            else:
                d = left_f1 - right_f1
                left_row += f" & {left_f1:.4f} & {d:+.4f}"
        return right_row, left_row

    def header_line(blocks: list, extra_cols: int = 0) -> tuple[str, str]:
        h1 = "Padding side"
        h2 = ""
        for ds, mdl in blocks:
            h1 += f" & \\multicolumn{{2}}{{c}}{{{abbrev[(ds,mdl)]}}}"
            h2 += " & F1 & $\\Delta$"
        for _ in range(extra_cols):
            h1 += " & &"
            h2 += " & &"
        return h1, h2

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Padding-side ablation at batch size 64 (varadero node; "
        r"MedProcNER/Qwen-3B uses 2 seeds, seed=1 excluded). "
        r"Sort order has no effect (left-sorted $=$ left-unsorted exactly), "
        r"so only padding side is shown. $\Delta$ = left minus right. "
        r"Left-padding fully recovers batch-one F1.}",
        r"\label{tab:padding-ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
    ]

    h1, h2 = header_line(blocks_row1)
    lines += [h1 + r" \\", h2 + r" \\", r"\midrule"]
    right_row1, left_row1 = block_cells(blocks_row1)
    lines.append(r"\textit{Right (R0-normal default)}" + right_row1 + r" \\")
    lines.append(r"Left" + left_row1 + r" \\")
    lines.append(r"\midrule")

    h1b, h2b = header_line(blocks_row2)
    h1b += r" & \multicolumn{2}{c}{Grand mean}"
    h2b += r" & F1 & $\Delta$"
    lines += [h1b + r" \\", h2b + r" \\", r"\midrule"]

    # Grand means
    right_vals = [means[(c, ds, mdl)] for c in ["right_sorted"]
                  for ds in DATASETS for mdl in MODELS if (c, ds, mdl) in means]
    left_vals  = [means[(c, ds, mdl)] for c in ["left_sorted"]
                  for ds in DATASETS for mdl in MODELS if (c, ds, mdl) in means]
    right_grand = sum(right_vals) / len(right_vals)
    left_grand  = sum(left_vals) / len(left_vals)

    right_row2, left_row2 = block_cells(blocks_row2)
    lines.append(r"\textit{Right (R0-normal default)}" + right_row2
                 + f" & {right_grand:.4f} & —" + r" \\")
    lines.append(r"Left" + left_row2
                 + f" & {left_grand:.4f} & {left_grand-right_grand:+.4f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote LaTeX table → {OUT_TEX}")


def _print_summary(means: dict[tuple, float], baseline: dict[tuple, float]) -> None:
    print("\n=== Padding ablation summary (mean F1, averaged over all blocks) ===")
    for cond in CONDITIONS:
        vals = [means[(cond, ds, mdl)] for ds in DATASETS for mdl in MODELS
                if (cond, ds, mdl) in means]
        base_vals = [means.get(("right_sorted", ds, mdl)) or baseline.get((ds, mdl))
                     for ds in DATASETS for mdl in MODELS]
        base_vals = [v for v in base_vals if v is not None]
        if not vals:
            continue
        grand_mean = sum(vals) / len(vals)
        if cond != "right_sorted" and base_vals:
            base_mean = sum(base_vals) / len(base_vals)
            delta = grand_mean - base_mean
            print(f"  {cond:25s}  F1={grand_mean:.4f}  Δ={delta:+.4f}")
        else:
            print(f"  {cond:25s}  F1={grand_mean:.4f}  (baseline)")


if __name__ == "__main__":
    main()
