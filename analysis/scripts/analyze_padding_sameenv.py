#!/usr/bin/env python3
"""Analyze same-environment padding ablation.

Reads metrics from padse_*_*_seed*  runs (executed on A100 / .venv_sys —
identical to primary R0-normal baseline) and produces the corresponding
LaTeX table.

Outputs:
  - outputs/analysis/padding_sameenv.csv
  - paper_new/tables/padding_ablation_sameenv.tex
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
OUT_CSV = ROOT / "outputs/analysis/padding_sameenv.csv"
OUT_TEX = ROOT / "paper_new/tables/padding_ablation_sameenv.tex"

EXCLUDED = {("medprocner", "qwen3b", 1)}

DATASETS = ["distemist", "medprocner", "symptemist"]
MODELS = ["llama3b", "qwen3b"]
DATASET_LABELS = {"distemist": "DisTEM", "medprocner": "MedProc", "symptemist": "SympTEM"}
MODEL_LABELS = {"llama3b": "Llama", "qwen3b": "Qwen"}


def load_f1(run_dir: Path, dataset: str) -> float | None:
    summary = run_dir / "metrics" / "summary.json"
    if not summary.exists():
        return None
    data = json.loads(summary.read_text())
    return data.get("datasets", {}).get(dataset, {}).get("strict_micro", {}).get("f1")


def main() -> None:
    rows: list[dict] = []
    for run_dir in sorted(RUNS_ROOT.glob("padse_*")):
        m = re.match(r"padse_(rightpad|leftpad)_(\w+)_(llama3b|qwen3b)_seed(\d+)$", run_dir.name)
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
        print("No padse_* runs found.", file=sys.stderr)
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["condition", "dataset", "model", "seed", "f1", "run_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {OUT_CSV}")

    # Aggregate per (condition, dataset, model)
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["dataset"], r["model"])].append(r["f1"])
    means: dict[tuple, float] = {k: sum(v) / len(v) for k, v in grouped.items()}

    # Grand means
    right_vals = [means[("rightpad", ds, mdl)] for ds in DATASETS for mdl in MODELS
                  if ("rightpad", ds, mdl) in means]
    left_vals  = [means[("leftpad", ds, mdl)]  for ds in DATASETS for mdl in MODELS
                  if ("leftpad", ds, mdl) in means]
    right_grand = sum(right_vals) / len(right_vals)
    left_grand  = sum(left_vals)  / len(left_vals)

    print("\n=== Same-environment padding ablation (A100, .venv_sys, 17 blocks) ===")
    print(f"  Right-pad bs=64: grand mean F1 = {right_grand:.4f}")
    print(f"  Left-pad  bs=64: grand mean F1 = {left_grand:.4f}")
    print(f"  Δ (left − right) = {left_grand - right_grand:+.4f}")

    print("\n  Per-block:")
    for ds in DATASETS:
        for mdl in MODELS:
            r = means.get(("rightpad", ds, mdl))
            l = means.get(("leftpad", ds, mdl))
            if r is None or l is None:
                continue
            print(f"    {DATASET_LABELS[ds]}/{MODEL_LABELS[mdl]:6s}: right={r:.4f}  left={l:.4f}  Δ={l-r:+.4f}")

    _write_tex(means, right_grand, left_grand)


def _write_tex(means: dict[tuple, float], right_grand: float, left_grand: float) -> None:
    blocks_row1 = [("distemist", "llama3b"), ("distemist", "qwen3b"),
                   ("medprocner", "llama3b"), ("medprocner", "qwen3b")]
    blocks_row2 = [("symptemist", "llama3b"), ("symptemist", "qwen3b")]

    abbrev = {(ds, mdl): f"{DATASET_LABELS[ds]}/{MODEL_LABELS[mdl]}"
              for ds in DATASETS for mdl in MODELS}

    def block_cells(blocks):
        right_row, left_row = "", ""
        for ds, mdl in blocks:
            r = means.get(("rightpad", ds, mdl))
            l = means.get(("leftpad", ds, mdl))
            if r is None:
                right_row += " & — & —"
            else:
                right_row += f" & {r:.4f} & —"
            if l is None or r is None:
                left_row += " & — & —"
            else:
                left_row += f" & {l:.4f} & {l-r:+.4f}"
        return right_row, left_row

    def header_line(blocks, extra=False):
        h1 = "Padding side"; h2 = ""
        for ds, mdl in blocks:
            h1 += f" & \\multicolumn{{2}}{{c}}{{{abbrev[(ds,mdl)]}}}"
            h2 += " & F1 & $\\Delta$"
        if extra:
            h1 += r" & \multicolumn{2}{c}{Grand mean}"
            h2 += " & F1 & $\\Delta$"
        return h1, h2

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Same-environment padding-side ablation at batch size 64, Required~\#2 of "
        r"the third-round review. Executed on the \textbf{primary A100 hardware} "
        r"(NVIDIA A100-SXM4-40GB) with the \textbf{primary software stack} "
        r"(.venv\_sys, PyTorch 2.7.1+cu126, transformers 4.56.1)---identical to the "
        r"\texttt{R0-normal} baseline. 17 blocks, MedProcNER/Qwen-3B/seed=1 excluded "
        r"per the criterion in Table~\ref{tab:outlier-sensitivity}. Sort order has no effect "
        r"and is omitted (length-sorted batches throughout). $\Delta$ = left $-$ right. "
        r"The same-environment result confirms the varadero observation: switching to "
        r"left-padding at batch size 64 reaches a level comparable to batch-one execution.}",
        r"\label{tab:padding-ablation-sameenv}",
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

    h1b, h2b = header_line(blocks_row2, extra=True)
    lines += [h1b + r" \\", h2b + r" \\", r"\midrule"]
    right_row2, left_row2 = block_cells(blocks_row2)
    lines.append(r"\textit{Right (R0-normal default)}" + right_row2
                 + f" & {right_grand:.4f} & —" + r" \\")
    lines.append(r"Left" + left_row2
                 + f" & {left_grand:.4f} & {left_grand-right_grand:+.4f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"\nWrote LaTeX table → {OUT_TEX}")


if __name__ == "__main__":
    main()
