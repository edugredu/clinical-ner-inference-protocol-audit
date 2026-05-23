# generation diagnostic decision

- generated_utc: `2026-05-16T05:36:10.623425+00:00`
- source_csv: `outputs/analysis/diagnostic/generation_padding_diagnostic_20260515T185441Z.csv`
- pre-registration: `docs/preregistration_diagnostic.md`

## Outcome: **D_A**

Observable generation-level differences accompany the task-level effect. The diagnostic is observational only; no causal claim is made about the low-level mechanism.

## Pre-registered thresholds

| Quantity | Threshold | |rightpad64 - batchone| | meets? |
|---|---:|---:|:---:|
| mean_final_position_attn_mask | 0.10 | 0.9681 | yes |
| mean_first_token_top1_probability | 0.05 | 0.4701 | yes |
| empty_output_rate | 0.05 | 0.0638 | yes |

- D_A holds when at least 2 of 3 quantities meet the threshold.
- Passed checks: ['mask', 'top1_prob', 'empty_rate']

## Condition summaries

| Condition | n | prompt len | padded len | final mask | first-tok=### | top-1 prob | empty rate | malformed rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Batch-one (no padding) | 94 | 545.3 | 545.3 | 1.00 | 1.00 | 1.000 | 0.00 | 0.00 |
| Right-pad, batch size 64 | 94 | 545.3 | 779.5 | 0.03 | 1.00 | 0.530 | 0.06 | 0.00 |
| Left-pad, batch size 64 | 94 | 545.3 | 779.5 | 1.00 | 1.00 | 1.000 | 0.00 | 0.00 |
