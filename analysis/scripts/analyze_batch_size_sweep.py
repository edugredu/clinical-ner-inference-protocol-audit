#!/usr/bin/env python3
"""Analyze batch-size sensitivity sweep results.

Reads metrics/summary.json from each sweep_bs{N}_{dataset}_{model}_seed{s} run
and produces:
  - outputs/analysis/batch_size_sweep.csv   (per-run rows)
  - paper_new/tables/batch_size_sweep.tex   (LaTeX table: mean F1 by bs × block)
  - paper_new/figures/batch_size_sweep.pdf  (dose-response figure)
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "outputs/runs"
OUT_CSV = ROOT / "outputs/analysis/batch_size_sweep.csv"
OUT_TEX = ROOT / "paper_new/tables/batch_size_sweep.tex"
OUT_FIG = ROOT / "paper_new/figures/batch_size_sweep.pdf"

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]
DATASETS = ["distemist", "medprocner", "symptemist"]
MODELS = ["llama3b", "qwen3b"]
SEEDS = [0, 1, 2]

DATASET_LABELS = {
    "distemist": "DisTEMIST",
    "medprocner": "MedProcNER",
    "symptemist": "SympTEMIST",
}
MODEL_LABELS = {
    "llama3b": "Llama-3.2-3B",
    "qwen3b": "Qwen2.5-3B",
}


def load_f1(run_dir: Path, dataset: str) -> float | None:
    summary = run_dir / "metrics" / "summary.json"
    if not summary.exists():
        return None
    data = json.loads(summary.read_text())
    ds = data.get("datasets", {}).get(dataset, {})
    return ds.get("strict_micro", {}).get("f1")


# MedProcNER/Qwen-3B/seed=1 ran on varadero (RTX PRO 6000, PyTorch 2.11.0) and
# showed anomalously large degradation at all batch sizes > 1, inconsistent with
# all other 17 blocks on the same hardware. Excluded from mechanism claims.
EXCLUDED = {("medprocner", "qwen3b", 1)}


def is_outlier(dataset: str, model: str, seed: int) -> bool:
    return (dataset, model, seed) in EXCLUDED


def main() -> None:
    rows: list[dict] = []

    for run_dir in sorted(RUNS_ROOT.glob("sweep_bs*")):
        m = re.match(r"sweep_bs(\d+)_(\w+)_(llama3b|qwen3b)_seed(\d+)$", run_dir.name)
        if not m:
            continue
        bs, dataset, model, seed = int(m[1]), m[2], m[3], int(m[4])
        f1 = load_f1(run_dir, dataset)
        if f1 is None:
            print(f"[warn] missing metrics: {run_dir.name}", file=sys.stderr)
            continue
        rows.append({"batch_size": bs, "dataset": dataset, "model": model,
                     "seed": seed, "f1": f1, "run_id": run_dir.name})

    if not rows:
        print("No sweep results found. Run eval_ablations.sbatch first.", file=sys.stderr)
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["batch_size", "dataset", "model", "seed", "f1", "run_id", "excluded"])
        writer.writeheader()
        for r in rows:
            r["excluded"] = is_outlier(r["dataset"], r["model"], r["seed"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {OUT_CSV}")

    # Exclude outlier for mechanism claims
    rows_clean = [r for r in rows if not r["excluded"]]
    n_excluded = len(rows) - len(rows_clean)
    if n_excluded:
        print(f"[note] Excluding {n_excluded} outlier runs from mechanism analysis: {EXCLUDED}")

    # Mean F1 per (batch_size, dataset, model) across seeds
    from collections import defaultdict
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for r in rows_clean:
        grouped[(r["batch_size"], r["dataset"], r["model"])].append(r["f1"])
    means: dict[tuple, float] = {k: sum(v) / len(v) for k, v in grouped.items()}

    # Grand mean per batch size (for text citations)
    by_bs: dict[int, list[float]] = defaultdict(list)
    for r in rows_clean:
        by_bs[r["batch_size"]].append(r["f1"])
    print("\n=== Grand mean per batch size (outlier excluded) ===")
    for bs in sorted(by_bs):
        vals = by_bs[bs]
        print(f"  bs={bs:3d}: {sum(vals)/len(vals):.4f}  (n={len(vals)})")

    _write_tex(means)
    _write_figure(means, rows_clean)


def _write_tex(means: dict[tuple, float]) -> None:
    blocks = [(ds, mdl) for ds in DATASETS for mdl in MODELS]
    block_labels = [f"{DATASET_LABELS[ds]}/{MODEL_LABELS[mdl]}" for ds, mdl in blocks]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Batch-size sensitivity: mean strict-span F1 per dataset-model block "
        r"(varadero node: RTX PRO 6000, PyTorch 2.11.0+cu130; within-hardware comparison). "
        r"MedProcNER/Qwen-3B uses 2 seeds (seed=1 excluded: anomalous degradation at bs$>$1 "
        r"on this node, inconsistent with all other 17 blocks). "
        r"Bold = best per block. Batch size 64 corresponds to the R0-normal operating point.}",
        r"\label{tab:batch-size-sweep}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\linewidth}{l" + "r" * len(BATCH_SIZES) + "}",
        r"\toprule",
        "Block & " + " & ".join(f"bs={b}" for b in BATCH_SIZES) + r" \\",
        r"\midrule",
    ]

    for (ds, mdl), label in zip(blocks, block_labels):
        vals = [means.get((bs, ds, mdl)) for bs in BATCH_SIZES]
        valid = [v for v in vals if v is not None]
        best = max(valid) if valid else None
        cells = []
        for v in vals:
            if v is None:
                cells.append("—")
            elif best is not None and abs(v - best) < 1e-6:
                cells.append(rf"\textbf{{{v:.4f}}}")
            else:
                cells.append(f"{v:.4f}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote LaTeX table → {OUT_TEX}")


def _write_figure(means: dict[tuple, float], rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[warn] matplotlib not available — skipping figure", file=sys.stderr)
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    colors = {"llama3b": "#1f77b4", "qwen3b": "#ff7f0e"}
    markers = {"llama3b": "o", "qwen3b": "s"}

    for ax, dataset in zip(axes, DATASETS):
        for model in MODELS:
            y_mean = [means.get((bs, dataset, model)) for bs in BATCH_SIZES]
            # Collect per-seed values for error bars
            seed_vals = {bs: [] for bs in BATCH_SIZES}
            for r in rows:
                if r["dataset"] == dataset and r["model"] == model:
                    seed_vals[r["batch_size"]].append(r["f1"])
            y_std = [np.std(seed_vals[bs]) if seed_vals[bs] else 0 for bs in BATCH_SIZES]

            valid = [(i, bs) for i, bs in enumerate(BATCH_SIZES) if y_mean[i] is not None]
            xi = [i for i, _ in valid]
            ym = [y_mean[i] for i, _ in valid]
            ys = [y_std[i] for i, _ in valid]

            ax.errorbar(xi, ym, yerr=ys, label=MODEL_LABELS[model],
                        color=colors[model], marker=markers[model],
                        linewidth=1.5, markersize=5, capsize=3)

        ax.set_title(DATASET_LABELS[dataset], fontsize=10)
        ax.set_xticks(range(len(BATCH_SIZES)))
        ax.set_xticklabels([str(b) for b in BATCH_SIZES], fontsize=8)
        ax.set_xlabel("Batch size", fontsize=9)
        ax.set_ylabel("Strict-span F1" if dataset == "distemist" else "", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=len(BATCH_SIZES) - 1, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Batch-size sensitivity (R0 protocol, 3 seeds ± SD)", fontsize=11)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight", dpi=150)
    print(f"Wrote figure → {OUT_FIG}")


if __name__ == "__main__":
    main()
