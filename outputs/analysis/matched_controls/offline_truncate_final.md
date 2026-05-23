# Risk Control Summary: offline_truncate

- manifest: `outputs/analysis/matched_controls/manifests/offline_truncate.tsv`
- generated_utc: `2026-04-29T07:28:50.710542+00:00`
- combined_csv: `outputs/analysis/matched_controls/offline_truncate_final.csv`

## Completion
- rows: 18
- completed_or_skipped_existing: 18
- failed: 0
- skipped_preflight: 0
- missing_status: 0

## Block-level F1 summary
| Dataset | Model | Mean F1 | Std | N |
|---|---|---:|---:|---:|
| distemist | llama3b | 0.5648 | 0.0355 | 3 |
| distemist | qwen3b | 0.6851 | 0.0203 | 3 |
| medprocner | llama3b | 0.6147 | 0.0534 | 3 |
| medprocner | qwen3b | 0.7164 | 0.0083 | 3 |
| symptemist | llama3b | 0.5727 | 0.0069 | 3 |
| symptemist | qwen3b | 0.6351 | 0.0060 | 3 |

