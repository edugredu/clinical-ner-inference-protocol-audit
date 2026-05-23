# Development Stop-Control QA

- generated_utc: `2026-05-15T07:36:46.082926+00:00`
- design_csv: `outputs/analysis/dev_controls/dev_stop_control_design_20260514T105043Z.csv`
- qa_csv: `outputs/analysis/dev_controls/dev_stop_control_qa_20260515T_checked.csv`

## Completion

- rows: 108
- status counts: {'pass': 108}

## Rows by Condition

- `batchone`: 18/18 pass
- `leftpad64`: 18/18 pass
- `matched_stop_trunc`: 18/18 pass
- `offline_truncate`: 18/18 pass
- `online_stop`: 18/18 pass
- `r0normal`: 18/18 pass

## Block Mean F1

| Condition | Dataset | Model | Mean F1 | N |
|---|---|---|---:|---:|
| batchone | distemist | llama3b | 0.7211 | 3 |
| batchone | distemist | qwen3b | 0.7204 | 3 |
| batchone | medprocner | llama3b | 0.7115 | 3 |
| batchone | medprocner | qwen3b | 0.7144 | 3 |
| batchone | symptemist | llama3b | 0.6736 | 3 |
| batchone | symptemist | qwen3b | 0.6607 | 3 |
| leftpad64 | distemist | llama3b | 0.7195 | 3 |
| leftpad64 | distemist | qwen3b | 0.7202 | 3 |
| leftpad64 | medprocner | llama3b | 0.7127 | 3 |
| leftpad64 | medprocner | qwen3b | 0.7144 | 3 |
| leftpad64 | symptemist | llama3b | 0.6743 | 3 |
| leftpad64 | symptemist | qwen3b | 0.6581 | 3 |
| matched_stop_trunc | distemist | llama3b | 0.7209 | 3 |
| matched_stop_trunc | distemist | qwen3b | 0.7204 | 3 |
| matched_stop_trunc | medprocner | llama3b | 0.7115 | 3 |
| matched_stop_trunc | medprocner | qwen3b | 0.7144 | 3 |
| matched_stop_trunc | symptemist | llama3b | 0.6736 | 3 |
| matched_stop_trunc | symptemist | qwen3b | 0.6610 | 3 |
| offline_truncate | distemist | llama3b | 0.5966 | 3 |
| offline_truncate | distemist | qwen3b | 0.6899 | 3 |
| offline_truncate | medprocner | llama3b | 0.5644 | 3 |
| offline_truncate | medprocner | qwen3b | 0.6138 | 3 |
| offline_truncate | symptemist | llama3b | 0.5409 | 3 |
| offline_truncate | symptemist | qwen3b | 0.6586 | 3 |
| online_stop | distemist | llama3b | 0.7211 | 3 |
| online_stop | distemist | qwen3b | 0.7204 | 3 |
| online_stop | medprocner | llama3b | 0.7115 | 3 |
| online_stop | medprocner | qwen3b | 0.7144 | 3 |
| online_stop | symptemist | llama3b | 0.6736 | 3 |
| online_stop | symptemist | qwen3b | 0.6610 | 3 |
| r0normal | distemist | llama3b | 0.5969 | 3 |
| r0normal | distemist | qwen3b | 0.6899 | 3 |
| r0normal | medprocner | llama3b | 0.5644 | 3 |
| r0normal | medprocner | qwen3b | 0.6138 | 3 |
| r0normal | symptemist | llama3b | 0.5412 | 3 |
| r0normal | symptemist | qwen3b | 0.6584 | 3 |
