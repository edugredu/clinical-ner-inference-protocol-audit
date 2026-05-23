#!/usr/bin/env python3
"""Analyze TF32 ablation results.

Compares notf32_{dataset}_{model}_seed{s} (TF32 disabled, batch=64) against
the R0-normal baseline (TF32 enabled, batch=64) from condition_seed_metrics.csv.

Produces:
  - outputs/analysis/tf32_ablation.csv
  - Console summary with paired mean delta and bootstrap CI
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "outputs/runs"
BASELINE_CSV = ROOT / "outputs/analysis/central_metrics/condition_seed_metrics.csv"
OUT_CSV = ROOT / "outputs/analysis/tf32_ablation.csv"

DATASETS = ["distemist", "medprocner", "symptemist"]
MODELS = ["llama3b", "qwen3b"]
SEEDS = [0, 1, 2]
N_BOOTSTRAP = 10_000
RNG_SEED = 42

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
    """Load R0-normal per-block F1: key = (dataset, model, seed)."""
    if not BASELINE_CSV.exists():
        return {}
    result = {}
    with BASELINE_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["condition"] == "r0_normal":
                result[(row["dataset"], row["model"], row["seed"])] = float(row["f1"])
    return result


def bootstrap_ci(deltas: list[float], n: int = N_BOOTSTRAP, seed: int = RNG_SEED
                 ) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(deltas)
    boot = sorted(sum(rng.choices(deltas, k=k)) / k for _ in range(n))
    lo = boot[int(0.025 * n)]
    hi = boot[int(0.975 * n)]
    return lo, hi


EXCLUDED = {("medprocner", "qwen3b", 1)}


def main() -> None:
    baseline = load_baseline()
    rows: list[dict] = []

    for run_dir in sorted(RUNS_ROOT.glob("notf32_*")):
        m = re.match(r"notf32_(\w+)_(llama3b|qwen3b)_seed(\d+)$", run_dir.name)
        if not m:
            continue
        dataset, model, seed = m[1], m[2], int(m[3])
        if (dataset, model, seed) in EXCLUDED:
            continue
        f1_notf32 = load_f1(run_dir, dataset)
        if f1_notf32 is None:
            print(f"[warn] missing metrics: {run_dir.name}", file=sys.stderr)
            continue
        f1_baseline = baseline.get((dataset, model, str(seed)))
        rows.append({
            "dataset": dataset, "model": model, "seed": seed,
            "f1_notf32": f1_notf32,
            "f1_r0normal": f1_baseline if f1_baseline is not None else "",
            "delta": (f1_notf32 - f1_baseline) if f1_baseline is not None else "",
            "run_id": run_dir.name,
        })

    if not rows:
        print("No TF32 ablation results found. Run eval_ablations.sbatch first.", file=sys.stderr)
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "model", "seed",
                                                  "f1_notf32", "f1_r0normal", "delta", "run_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {OUT_CSV}")

    # Summary
    paired = [(float(r["f1_notf32"]), float(r["f1_r0normal"]))
              for r in rows if r["f1_r0normal"] != ""]
    if not paired:
        print("No baseline matches found — is condition_seed_metrics.csv present?")
        return

    deltas = [notf32 - base for notf32, base in paired]
    mean_d = sum(deltas) / len(deltas)
    lo, hi = bootstrap_ci(deltas)

    print(f"\n=== TF32 ablation: no-TF32 minus R0-normal (batch=64, TF32 on) ===")
    print(f"  N blocks:       {len(deltas)}")
    print(f"  Mean Δ F1:      {mean_d:+.4f}")
    print(f"  95% CI:         [{lo:+.4f}, {hi:+.4f}]")
    print(f"  Positive deltas: {sum(d > 0 for d in deltas)}/{len(deltas)}")

    print(f"\n  Per-block breakdown:")
    print(f"  {'Dataset':<12} {'Model':<14} {'Seed':>4}  {'No-TF32':>8}  {'R0-norm':>8}  {'Delta':>8}")
    for r in rows:
        if r["f1_r0normal"] == "":
            continue
        d = float(r["delta"])
        print(f"  {DATASET_LABELS.get(r['dataset'], r['dataset']):<12} "
              f"{MODEL_LABELS.get(r['model'], r['model']):<14} "
              f"{r['seed']:>4}  {float(r['f1_notf32']):>8.4f}  "
              f"{float(r['f1_r0normal']):>8.4f}  {d:>+8.4f}")

    if abs(mean_d) < 0.002 and lo < 0 < hi:
        conclusion = "TF32 has negligible effect on F1 (CI spans zero)."
    elif hi < 0:
        conclusion = "No-TF32 degrades F1 — TF32 is beneficial."
    elif lo > 0:
        conclusion = "No-TF32 improves F1 — TF32 slightly hurts."
    else:
        conclusion = "Effect is small and uncertain."
    print(f"\n  Conclusion: {conclusion}")


if __name__ == "__main__":
    main()
