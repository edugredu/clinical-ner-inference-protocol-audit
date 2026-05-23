# Pre-registration: low-level generation diagnostic

This document is the pre-registered protocol for the low-level generation diagnostic. It is committed and tagged on the public repository **before any diagnostic instrumentation is executed**. The conditions, prompts, captured quantities, and reporting plan in this file are not revised after the diagnostic outputs are seen.

## Background and motivation

A prior reviewer comment required: *"Add a concise diagnostic table showing attention-mask, position-ID, pad-token/EOS, first-token, and batch-composition behavior for the central examples, or remove any wording that implies the implementation-level cause is known."* This pre-registration follows the first branch.

The diagnostic is intentionally **observational, not interventional**. It records whether observable generation-level differences accompany the task-level effect. It is not designed to causally identify a low-level mechanism, and the manuscript wording reflects this scope. The pre-registration prevents post hoc reframing as a mechanism experiment.

## Hypothesis

Under HuggingFace Transformers with right-padded batch-size-64 generation, generation-level quantities at the final prompt position (attention mask, position IDs, first-generated-token logits) differ measurably from the same quantities under batch-one execution and left-padded batch-size-64 execution for the same prompt and the same trained checkpoint. The diagnostic does not test whether these differences cause the task-level effect; it tests whether they accompany it.

## Block, prompts, and conditions

- **Block**: DisTEMIST × Llama-3.2-3B-Instruct × seed 0. This is the block with the strongest HF task-level effect in the existing manuscript, chosen to maximise the diagnostic's signal-to-noise ratio.
- **Prompts**: 50 documents from the **dev split**, selected deterministically by sha-256 of `doc_id`, sorted ascending, top 50. Of these 50, the first 25 are processed through the same chunking pipeline as the main inference (`chunk_max_chars=1800`, `chunk_overlap_chars=200`); only the first chunk of each is instrumented. The remaining 25 are short documents that fit in a single chunk natively. Total: 50 instrumented prompts.
- **Conditions**:
  1. `hf_r0normal`: HF, right-pad, batch size 64. Prompts are placed in batches of 64 alongside 63 other dev-split prompts to faithfully reproduce the cross-item padding present in primary results. The 63 companion prompts are deterministically selected from the dev split, not from the 50 instrumented prompts.
  2. `hf_batchone`: HF, batch size 1, no companion prompts.
  3. `hf_leftpad64`: HF, left-pad, batch size 64. Same companion-prompt selection as `hf_r0normal`.

All three conditions use the same R0 LoRA adapter, the same prompt, identical `model.generate` kwargs (`do_sample=False`, `temperature=0.0`, `max_new_tokens=960`, greedy), and identical TF32 settings (enabled, matching the primary HF results).

## Quantities captured per prompt and condition

Per prompt and condition, the diagnostic records and stores under `outputs/analysis/diagnostic/raw/<timestamp>/`:

1. The exact `input_ids` tensor passed to `model.generate`.
2. The exact `attention_mask` tensor passed to `model.generate`.
3. The position IDs as inferred at the final prompt position (computed from the attention mask if not explicitly passed).
4. The pad token ID used.
5. The first generated token ID.
6. The top-10 token IDs at the first generation step and their associated logits (raw, pre-softmax) and softmax probabilities.
7. The final-prompt-position activations are **not** captured (out of scope; would push the diagnostic into mechanism territory).
8. The full generated sequence (token IDs) and the decoded string.
9. Generation length in tokens.
10. Whether the parser accepted the output (parsed_ok flag), and whether the aligned entity list is empty.

Each instrumented inference call is captured via `model.generate(..., output_scores=True, return_dict_in_generate=True)`. Only the first-step scores are retained; subsequent step scores are discarded to keep storage bounded.

## Pre-specified primary analyses

For each of the 50 prompts × 3 conditions = 150 cells, the following per-condition summary statistics are reported in a single main-text table (rows are conditions, columns are summary statistics):

- Mean prompt length in tokens.
- Mean final-position attention-mask value (0 or 1) — useful for verifying that right-padded batches produce final-position mask = 0 for short prompts while batch-one produces mask = 1.
- Mean inferred position-ID at the final prompt position.
- Fraction of prompts whose first generated token equals the pad/EOS token.
- Fraction of prompts whose first generated token equals the expected start-of-output token (the bracket-ID prefix's first token).
- Mean first-token top-1 probability (a confidence proxy).
- Mean first-token top-1/top-2 logit gap (sharpness proxy).
- Mean generated length in tokens.
- Empty-output rate (parser-accepted but zero aligned entities).
- Malformed-output rate (parser-rejected).

Per-prompt raw data are stored as JSONL alongside the summary CSV for any reader who wishes to reanalyse.

## Pre-specified decision rules

- **D_A (observable differences present)**: declared when at least two of the three following hold across the 50 prompts: (i) the mean final-position attention-mask value differs by at least 0.10 between `hf_r0normal` and `hf_batchone`; (ii) the mean first-token top-1 probability differs by at least 0.05 between the same two conditions; (iii) the empty-output rate differs by at least 0.05 between the same two conditions. Manuscript framing: observable generation-level differences accompany the task-level effect; the diagnostic does not establish causation.
- **D_B (no observable differences)**: declared when fewer than two of the three thresholds in D_A hold. Manuscript framing: even at the diagnostic level, the conditions are indistinguishable on these observed quantities; the task-level effect is not accompanied by visible generation-level signatures, which sharpens the open question for future mechanism work.

The numerical thresholds in D_A are committed as part of this pre-registration. They are not revised after results are seen.

## What this pre-registration does **not** cover

- No causal claim. The diagnostic is observational.
- No interventional manipulation of attention masks, position IDs, pad tokens, or kernels.
- No extension to other blocks. If further blocks are instrumented later, they are labelled sensitivity and reported in supplement.
- No claim that the diagnostic explains the effect.

## Reproducibility metadata

Stored alongside raw artefacts:

- Commit hash and pre-registration tag.
- transformers version, torch version, CUDA version.
- GPU model from `nvidia-smi -L`.
- TF32 setting.
- Exact CLI used to launch the diagnostic.

## Pre-registration commit and tag

This document is committed and tagged with the annotated git tag `prereg-generation-diagnostic-v1` on the public repository. The Methods section references this tag and the commit hash. After the tag is pushed, this file is frozen.
