#!/usr/bin/env python3
"""Compute 95% paired bootstrap CIs and Wilcoxon signed-rank tests for
the central inference-protocol contrasts.

Unit of observation: dataset x model x seed block (18 paired observations).
Contrasts tested:
  - R0 batch-one execution minus R0-normal (F1)
  - Online stop only minus R0 batch-one execution (F1)
  - Offline truncate minus R0 batch-one execution (F1)
  - R0-normal vs R0 batch-one execution (empty-doc rate, McNemar-style bootstrap)

Outputs:
  - outputs/analysis/ci_paired_tests.csv
  - paper_new/tables/paired_protocol_contrasts.tex  (updated with CI columns)
"""

from __future__ import annotations
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS_CSV = ROOT / "outputs/analysis/central_metrics/condition_seed_metrics.csv"
OUT_CSV = ROOT / "outputs/analysis/ci_paired_tests.csv"
OUT_TEX = ROOT / "paper_new/tables/paired_protocol_contrasts.tex"

N_BOOTSTRAP = 10_000
SEED = 42
ALPHA = 0.05


def load_paired(rows: list[dict], cond_a: str, cond_b: str, metric: str) -> list[tuple]:
    """Return list of (a_val, b_val) matched on dataset/model/seed."""
    a_map = {(r["dataset"], r["model"], r["seed"]): float(r[metric])
             for r in rows if r["condition"] == cond_a}
    b_map = {(r["dataset"], r["model"], r["seed"]): float(r[metric])
             for r in rows if r["condition"] == cond_b}
    keys = sorted(set(a_map) & set(b_map))
    return [(a_map[k], b_map[k]) for k in keys]


def paired_bootstrap_ci(pairs: list[tuple], n_boot: int = N_BOOTSTRAP, rng: random.Random = None
                        ) -> tuple[float, float, float]:
    """Return (mean_delta, ci_lower, ci_upper) for b - a."""
    if rng is None:
        rng = random.Random(SEED)
    deltas = [b - a for a, b in pairs]
    obs_mean = sum(deltas) / len(deltas)
    boot_means = []
    n = len(deltas)
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo = boot_means[int(ALPHA / 2 * n_boot)]
    hi = boot_means[int((1 - ALPHA / 2) * n_boot)]
    return obs_mean, lo, hi


def wilcoxon_signed_rank(deltas: list[float]) -> tuple[float, float]:
    """Simple Wilcoxon signed-rank test. Returns (W+, approx_p) using normal approximation."""
    nonzero = [(abs(d), 1 if d > 0 else -1) for d in deltas if d != 0]
    if not nonzero:
        return 0.0, 1.0
    nonzero.sort(key=lambda x: x[0])
    n = len(nonzero)
    w_plus = sum((i + 1) * s for i, (_, s) in enumerate(nonzero) if s > 0)
    # Normal approximation
    mu = n * (n + 1) / 4
    sigma = (n * (n + 1) * (2 * n + 1) / 24) ** 0.5
    z = (w_plus - mu) / sigma if sigma > 0 else 0.0
    # Two-sided p from standard normal CDF approximation
    p = 2 * _norm_cdf(-abs(z))
    return w_plus, p


def _norm_cdf(z: float) -> float:
    """Approximation of standard normal CDF."""
    import math
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.4f}, {hi:+.4f}]"


def main() -> None:
    rng = random.Random(SEED)
    rows = list(csv.DictReader(open(METRICS_CSV)))

    contrasts_f1 = [
        ("Batch-one execution $-$ R0-normal",
         "r0_normal", "r0_matched_batching", "f1"),
        ("Online stop only $-$ batch-one execution",
         "r0_matched_batching", "r0_online_stop_only", "f1"),
        ("Offline truncate $-$ batch-one execution",
         "r0_matched_batching", "r0_offline_truncate", "f1"),
        ("Matched stop/truncation $-$ historical AuxStop",
         "r0_auxstop_historical", "r0_matched_stop_truncation", "f1"),
    ]

    results = []
    for label, cond_a, cond_b, metric in contrasts_f1:
        pairs = load_paired(rows, cond_a, cond_b, metric)
        if not pairs:
            print(f"WARNING: no paired data for {cond_a} vs {cond_b}")
            continue
        deltas = [b - a for a, b in pairs]
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(pairs, rng=rng)
        sd = (sum((d - mean_d) ** 2 for d in deltas) / (len(deltas) - 1)) ** 0.5
        w, p = wilcoxon_signed_rank(deltas)
        n_pos = sum(1 for d in deltas if d > 0)
        n_neg = sum(1 for d in deltas if d < 0)
        results.append({
            "contrast": label.replace("$-$", "-").replace("\\", ""),
            "n_pairs": len(pairs),
            "mean_delta": mean_d,
            "sd": sd,
            "ci_95_lo": ci_lo,
            "ci_95_hi": ci_hi,
            "W_plus": w,
            "p_wilcoxon": p,
            "n_positive": n_pos,
            "n_negative": n_neg,
        })
        print(f"{label}: mean={mean_d:+.4f} 95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}] "
              f"SD={sd:.4f} W+={w:.0f} p={p:.4f} (+{n_pos}/-{n_neg})")

    # Empty-doc rate contrast (C2): bootstrap over 18 block-level paired rates
    print("\n--- Empty-doc rate contrast ---")
    empty_pairs = load_paired(rows, "r0_normal", "r0_matched_batching", "empty_doc_rate")
    mean_empty, ci_lo_e, ci_hi_e = paired_bootstrap_ci(empty_pairs, rng=rng)
    deltas_e = [b - a for a, b in empty_pairs]
    sd_e = (sum((d - mean_empty) ** 2 for d in deltas_e) / (len(deltas_e) - 1)) ** 0.5
    w_e, p_e = wilcoxon_signed_rank(deltas_e)
    print(f"Empty-doc rate (batch-one - normal): mean={mean_empty:+.4f} "
          f"95%CI=[{ci_lo_e:+.4f},{ci_hi_e:+.4f}] SD={sd_e:.4f} W+={w_e:.0f} p={p_e:.4f}")
    results.append({
        "contrast": "Empty-doc rate: batch-one - R0-normal",
        "n_pairs": len(empty_pairs),
        "mean_delta": mean_empty,
        "sd": sd_e,
        "ci_95_lo": ci_lo_e,
        "ci_95_hi": ci_hi_e,
        "W_plus": w_e,
        "p_wilcoxon": p_e,
        "n_positive": sum(1 for d in deltas_e if d > 0),
        "n_negative": sum(1 for d in deltas_e if d < 0),
    })

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote {OUT_CSV}")

    # Write updated paired_protocol_contrasts.tex with CI column
    f1_rows = [r for r in results if "Empty" not in r["contrast"]]
    tex = r"""\begin{table}[t]
\centering
\caption{Paired uncertainty summaries for the central inference-protocol contrasts.
Deltas are computed over matched dataset--model--seed blocks (18 pairs per contrast).
95\% CIs are from paired bootstrap (10,000 resamples). $p$ values are from the
Wilcoxon signed-rank test. +/- counts are blocks where the second condition
outperforms / underperforms the first.}
\label{tab:paired-protocol-contrasts}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Contrast & Pairs & Mean $\Delta$F1 & SD & 95\% CI & $W^+$ & $p$ \\
\midrule
"""
    for r in f1_rows:
        label = r["contrast"].replace(" - ", " $-$ ")
        p_str = "$<$0.001" if r["p_wilcoxon"] < 0.001 else f"{r['p_wilcoxon']:.3f}"
        tex += (f"{label} & {r['n_pairs']} & "
                f"{r['mean_delta']:+.4f} & {r['sd']:.4f} & "
                f"[{r['ci_95_lo']:+.4f},\\;{r['ci_95_hi']:+.4f}] & "
                f"{r['W_plus']:.0f} & "
                f"{p_str} \\\\\n")
    tex += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open(OUT_TEX, "w") as f:
        f.write(tex)
    print(f"Wrote {OUT_TEX}")


if __name__ == "__main__":
    main()
