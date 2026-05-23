# Raw Run Artifacts

This compact GitHub repository does not track the raw per-run prediction archive because it is large.

When reproducing scorer-level traces, restore the external artifact archive into this directory so paths have the form:

```text
outputs/runs/<run_id>/predictions/<dataset>.jsonl
outputs/runs/<run_id>/metrics/summary.json
outputs/runs/<run_id>/metadata.infer.json
outputs/runs/<run_id>/config_snapshot.yaml
```

The aggregate values used by the manuscript tables are included under `frozen_results/` and `outputs/analysis/`.
