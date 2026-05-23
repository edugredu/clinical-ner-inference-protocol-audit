#!/usr/bin/env python3
"""Build the main inference-protocol control figure for paper_new."""
from __future__ import annotations

from pathlib import Path
import csv

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "outputs/analysis/matched_controls/stop_mechanism_control_comparison_20260429T091814Z.csv"
OUT = Path(__file__).resolve().parents[1] / "figures/inference_protocol_grand_means.pdf"

FIELDS = [
    ("R0-normal", "r0_normal"),
    ("Historical\nR0-AuxStop", "r0_auxstop_historical"),
    ("R0 matched\nstop/trunc.", "r0_matched_stop_truncation"),
    ("R0 batch-one\nexecution", "r0_matched_batching"),
    ("R0 online\nstop only", "r0_online_stop_only"),
    ("R0 offline\ntruncate", "r0_offline_truncate"),
]

with CSV.open(newline="") as fh:
    rows = list(csv.DictReader(fh))

means = []
for label, field in FIELDS:
    vals = [float(row[field]) for row in rows]
    means.append((label, sum(vals) / len(vals)))

fig, ax = plt.subplots(figsize=(7.2, 3.4))
labels = [x[0] for x in means]
values = [x[1] for x in means]
colours = ["#d8dee9", "#88c0d0", "#5e81ac", "#81a1c1", "#8fbcbb", "#d08770"]

bars = ax.bar(range(len(values)), values, color=colours, edgecolor="#2e3440", linewidth=0.6)
ax.set_ylabel("Mean strict F1")
ax.set_ylim(0.58, 0.72)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8)
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print(OUT)
