# Development Stop-Control Aggregation

- generated_utc: `2026-05-15T07:47:23.748208+00:00`
- seed rows: 108
- missing official metrics: 0

## Outputs
- seed_metrics_csv: `outputs/analysis/dev_controls/dev_stop_control_seed_metrics_20260515T074723Z.csv`
- block_summary_csv: `outputs/analysis/dev_controls/dev_stop_control_block_summary_20260515T074723Z.csv`
- seed_contrasts_csv: `outputs/analysis/dev_controls/dev_stop_control_seed_contrasts_20260515T074723Z.csv`
- block_contrasts_csv: `outputs/analysis/dev_controls/dev_stop_control_block_contrasts_20260515T074723Z.csv`
- cluster_intervals_csv: `outputs/analysis/dev_controls/dev_stop_control_cluster_intervals_20260515T074723Z.csv`
- grand_summary_csv: `outputs/analysis/dev_controls/dev_stop_control_grand_summary_20260515T074723Z.csv`
- summary_md: `outputs/analysis/dev_controls/dev_stop_control_aggregation_20260515T074723Z.md`
- latex_table: `paper_new/tables/dev_stop_separation_controls.tex`

## Cluster Intervals

| Contrast | Mean delta | 95% cluster interval | N clusters |
|---|---:|---:|---:|
| Batch-one $-$ R0-normal | +0.0895 | [+0.0445, +0.1293] | 6 |
| Online stop $-$ batch-one | +0.0000 | [+0.0000, +0.0001] | 6 |
| Offline truncation $-$ batch-one | -0.0896 | [-0.1308, -0.0444] | 6 |
| Matched stop/truncation $-$ batch-one | -0.0000 | [-0.0001, +0.0001] | 6 |
| Left-pad bs=64 $-$ R0-normal | +0.0891 | [+0.0435, +0.1302] | 6 |
| Left-pad bs=64 $-$ batch-one | -0.0004 | [-0.0015, +0.0006] | 6 |
