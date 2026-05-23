# Stop Mechanism Control Comparison

- generated_utc: `2026-04-29T09:18:14.265577+00:00`
- csv: `outputs/analysis/matched_controls/stop_mechanism_control_comparison_20260429T091814Z.csv`

## Grand Means
| Scope | R0-normal | Historical R0-AuxStop | R0-matched-stop/trunc | R0 matched-batching | R0 online-stop-only | R0 offline-truncate | AuxStop - R0 | Matched stop/trunc - R0 | Matched batching - R0 | Online stop only - matched batching | Offline trunc - matched batching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| grand mean | 0.6316 | 0.6983 | 0.6993 | 0.6990 | 0.6989 | 0.6314 | 0.0668 | 0.0678 | 0.0675 | -0.0001 | -0.0676 |

## Block Means
| Dataset | Model | R0-normal | Hist R0-AuxStop | R0 matched stop/trunc | Matched batching | Online stop only | Offline trunc | Online - batching | Offline - batching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distemist | llama3b | 0.5627 | 0.7071 | 0.7058 | 0.7062 | 0.7058 | 0.5648 | -0.0004 | -0.1414 |
| distemist | qwen3b | 0.6838 | 0.7077 | 0.7099 | 0.7103 | 0.7103 | 0.6851 | -0.0000 | -0.0252 |
| medprocner | llama3b | 0.6147 | 0.7419 | 0.7414 | 0.7414 | 0.7414 | 0.6147 | 0.0000 | -0.1267 |
| medprocner | qwen3b | 0.7180 | 0.7346 | 0.7386 | 0.7373 | 0.7373 | 0.7164 | 0.0000 | -0.0209 |
| symptemist | llama3b | 0.5752 | 0.6597 | 0.6598 | 0.6611 | 0.6611 | 0.5727 | 0.0000 | -0.0885 |
| symptemist | qwen3b | 0.6351 | 0.6389 | 0.6405 | 0.6378 | 0.6378 | 0.6351 | 0.0000 | -0.0027 |

## Immediate Reading
- `R0 matched-batching` reproduces almost the same aggregate F1 as `R0-matched-stop/truncation`, while changing only the effective batch size relative to the canonical R0 inference path.
- `R0 online-stop-only` is effectively identical to `R0 matched-batching` at aggregate level, so online stopping alone does not add a visible F1 gain once the single-example batching condition is matched.
- `R0 offline-truncate` is much lower than the matched-batching and online-stop-only controls, so post-generation parser-facing truncation alone does not reproduce the gain.
- These controls shift the mechanism interpretation: the new risk-reduction evidence points more strongly to the inference execution condition associated with matched/single-example batching than to delimiter stopping or parser-side truncation alone.
