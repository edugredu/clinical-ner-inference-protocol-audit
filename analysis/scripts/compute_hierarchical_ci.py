#!/usr/bin/env python3
"""Hierarchical (cluster) bootstrap CI for ALL central inference-protocol contrasts.

Provides cluster-level CIs (resampling 6 dataset-model clusters with all
3 seeds nested within) for every paired contrast reported in the paper:
  - Batch-one execution minus right-padded batch-64
  - Online-stop-only minus batch-one execution
  - Offline-truncate minus batch-one execution
  - Matched-stop/truncation minus historical stop-string baseline
  - Left-padding minus right-padding (post hoc ablation, secondary-node data)

Both seed-level and cluster-level CIs are reported. The cluster-level CI
is the primary uncertainty estimate; the seed-level CI is informative
but understates between-cluster uncertainty.

Outputs:
  - outputs/analysis/hierarchical_ci_all_contrasts.json
  - paper_new/tables/cluster_ci_all_contrasts.tex
  - Console summary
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
METRICS_CSV = ROOT / "outputs/analysis/central_metrics/condition_seed_metrics.csv"
PAD_CSV     = ROOT / "outputs/analysis/padding_ablations.csv"
OUT_JSON    = ROOT / "outputs/analysis/hierarchical_ci_all_contrasts.json"
OUT_TEX     = ROOT / "paper_new/tables/cluster_ci_all_contrasts.tex"

N_BOOTSTRAP = 10_000
RNG_SEED = 42
ALPHA = 0.05


def load_baseline_csv() -> dict[tuple, dict[str, float]]:
    result: dict[tuple, dict[str, float]] = defaultdict(dict)
    with METRICS_CSV.open() as fh:
        for row in csv.DictReader(fh):
            key = (row["dataset"], row["model"], row["seed"])
            result[key][row["condition"]] = float(row["f1"])
    return dict(result)


def load_padding() -> dict[tuple, dict[str, float]]:
    """Padding ablation rows; key=(dataset,model,seed), value={cond: f1}."""
    result: dict[tuple, dict[str, float]] = defaultdict(dict)
    if not PAD_CSV.exists():
        return {}
    with PAD_CSV.open() as fh:
        for row in csv.DictReader(fh):
            key = (row["dataset"], row["model"], row["seed"])
            result[key][row["condition"]] = float(row["f1"])
    return dict(result)


def paired_blocks(data: dict[tuple, dict[str, float]],
                  cond_a: str, cond_b: str) -> list[tuple]:
    """Return list of (key, a_val, b_val) for blocks present in both conditions."""
    out = []
    for key, conds in data.items():
        if cond_a in conds and cond_b in conds:
            out.append((key, conds[cond_a], conds[cond_b]))
    return out


def seed_level_ci(deltas: list[float], rng: random.Random
                  ) -> tuple[float, float, float]:
    n = len(deltas)
    obs_mean = sum(deltas) / n
    boot = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(N_BOOTSTRAP))
    return obs_mean, boot[int(ALPHA / 2 * N_BOOTSTRAP)], boot[int((1 - ALPHA / 2) * N_BOOTSTRAP)]


def cluster_level_ci(blocks: list[tuple], rng: random.Random
                     ) -> tuple[float, float, float, int]:
    """Cluster bootstrap: resample (dataset, model) clusters and draw all seeds within."""
    clusters: dict[tuple, list[tuple]] = defaultdict(list)
    for (key, a, b) in blocks:
        ds, mdl, _ = key
        clusters[(ds, mdl)].append((key, a, b))
    cluster_keys = list(clusters.keys())
    n_clusters = len(cluster_keys)

    all_deltas = [b - a for (_, a, b) in blocks]
    obs_mean = sum(all_deltas) / len(all_deltas)

    boot_means = []
    for _ in range(N_BOOTSTRAP):
        sampled_clusters = rng.choices(cluster_keys, k=n_clusters)
        boot_deltas = []
        for ck in sampled_clusters:
            for (_, a, b) in clusters[ck]:
                boot_deltas.append(b - a)
        if boot_deltas:
            boot_means.append(sum(boot_deltas) / len(boot_deltas))

    boot_means.sort()
    lo = boot_means[int(ALPHA / 2 * N_BOOTSTRAP)]
    hi = boot_means[int((1 - ALPHA / 2) * N_BOOTSTRAP)]
    return obs_mean, lo, hi, n_clusters


def run_contrast(name: str, data: dict[tuple, dict[str, float]],
                 cond_a: str, cond_b: str, rng: random.Random) -> dict | None:
    blocks = paired_blocks(data, cond_a, cond_b)
    if not blocks:
        print(f"[skip] {name}: no paired blocks", file=sys.stderr)
        return None
    deltas = [b - a for (_, a, b) in blocks]
    mean_s, lo_s, hi_s = seed_level_ci(deltas, rng)
    mean_c, lo_c, hi_c, n_clu = cluster_level_ci(blocks, rng)
    return {
        "name": name,
        "n_obs": len(blocks),
        "n_clusters": n_clu,
        "seed_level": {"mean": round(mean_s, 4), "ci": [round(lo_s, 4), round(hi_s, 4)]},
        "cluster_level": {"mean": round(mean_c, 4), "ci": [round(lo_c, 4), round(hi_c, 4)]},
    }


def main() -> None:
    rng = random.Random(RNG_SEED)
    baseline = load_baseline_csv()
    padding  = load_padding()

    contrasts = [
        ("Batch-one $-$ R0-normal",                       baseline, "r0_normal", "r0_matched_batching"),
        ("Online-stop-only $-$ Batch-one",                baseline, "r0_matched_batching", "r0_online_stop_only"),
        ("Offline-truncate $-$ Batch-one",                baseline, "r0_matched_batching", "r0_offline_truncate"),
        ("Matched stop/truncation $-$ Historical AuxStop", baseline, "r0_auxstop_historical", "r0_matched_stop_truncation"),
        ("Left-pad $-$ Right-pad (post hoc, varadero)",   padding,  "right_sorted", "left_sorted"),
    ]

    results = []
    for name, data, a, b in contrasts:
        r = run_contrast(name, data, a, b, rng)
        if r:
            results.append(r)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Wrote → {OUT_JSON}")

    print("\n=== Cluster-level CIs for all central contrasts ===")
    for r in results:
        sl = r["seed_level"]
        cl = r["cluster_level"]
        print(f"\n  {r['name']}:")
        print(f"    n={r['n_obs']} obs across {r['n_clusters']} clusters")
        print(f"    Seed-level:    Δ={sl['mean']:+.4f}  95% CI {sl['ci']}")
        print(f"    Cluster-level: Δ={cl['mean']:+.4f}  95% CI {cl['ci']}")

    _write_tex(results)


def _write_tex(results: list[dict]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cluster-level 95\% confidence intervals (primary uncertainty estimate) for all "
        r"central paired contrasts. Cluster bootstrap resamples the 6 dataset--model clusters and "
        r"draws all seeds within each selected cluster (10{,}000 resamples). Seed-level CIs are "
        r"shown for completeness but understate between-cluster uncertainty given only 6 generalization "
        r"units. Required~\#6 of the third-round review.}",
        r"\label{tab:cluster-ci-all-contrasts}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Contrast & $n$ obs & Mean $\Delta$F1 & Seed-level 95\% CI & Cluster-level 95\% CI \\",
        r"\midrule",
    ]
    for r in results:
        sl_lo, sl_hi = r["seed_level"]["ci"]
        cl_lo, cl_hi = r["cluster_level"]["ci"]
        mean = r["cluster_level"]["mean"]
        lines.append(
            f"{r['name']} & {r['n_obs']} & "
            f"{mean:+.4f} & "
            f"[{sl_lo:+.4f},\\;{sl_hi:+.4f}] & "
            f"[{cl_lo:+.4f},\\;{cl_hi:+.4f}] \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote LaTeX table → {OUT_TEX}")


if __name__ == "__main__":
    main()
