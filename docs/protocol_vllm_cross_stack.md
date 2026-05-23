# Pre-registration: vLLM cross-stack replication

This document is the pre-registered protocol for the vLLM cross-stack replication. It must be committed and tagged on the public repository **before any vLLM inference for these conditions is executed**. After this document is committed, neither the conditions, datasets, models, seeds, splits, primary contrasts, nor decision rules in this file are revised. Sensitivity analyses may be added afterwards and labelled as such.

The cover letter and Methods section will state the pre-registration commit hash and date so reviewers can verify the lock.

## Background and motivation

Prior reviewer feedback repeatedly flagged that the manuscript's evidence base for the inference-protocol confound was limited to a single generation stack (HuggingFace Transformers), and called for external validation across "model families, serving stacks, languages, clinical domains, or output formats" as one of the two acceptable resolutions. This pre-registration covers one of those axes: an alternative serving stack.

The cross-stack replication tests whether the task-level degradation observed under HuggingFace Transformers batched generation also appears under vLLM 0.10.1, the most widely used decoder-only serving stack at the time of writing. The pre-registration is required because the conditions, decision rules, and analysis plan are all decided **before** the vLLM results are seen.

## Hypothesis

The HuggingFace Transformers task-level degradation observed under right-padded batch-size-64 generation, relative to batch-one or left-padded batch-size-64 generation, is either:

- **H_A (reproduces)**: also present in vLLM 0.10.1 under realistic concurrent server-side batching, indicating the confound generalises across at least two production serving stacks within the tested clinical NER pipeline; or
- **H_B (does not reproduce)**: not present in vLLM 0.10.1 under realistic concurrent server-side batching, indicating the confound is specific to HuggingFace Transformers batched generation in this pipeline.

Both outcomes are publishable. H_B sharpens the contribution by localising the confound precisely to the HuggingFace batched-generation pathway; H_A broadens the contribution across stacks. The pre-registration prevents post hoc reframing in either direction.

## Stacks under comparison

- **HF reference stack** (already in the manuscript): HuggingFace Transformers as configured by `scripts/run_inference.py --backend transformers`, with `torch_dtype=auto`, greedy decoding, no sampling, TF32 enabled (as in primary results), right-padding with EOS pad token under `R0-normal`, left-padding under `leftpad64`, requested batch size 64 under both, batch size 1 under `batchone`.
- **vLLM stack** (new): vLLM 0.10.1 as an OpenAI-compatible server (`vllm serve`), with PagedAttention, default scheduler, greedy decoding (`temperature=0.0`), `max_num_seqs` set to 64 (matches the HF requested batch size), `enforce_eager=False`, `gpu_memory_utilization=0.85`, served on the same physical GPU type as the HF primary runs (A100 40GB).

## Conditions (vLLM)

Three conditions, all using frozen R0 checkpoints from `selectedModels/by_run/`, identical prompts, identical parser, identical aligner, identical official scorer:

1. `vllm_concurrent`: client concurrency `INFER_VLLM_CLIENT_CONCURRENCY=64`. Server is allowed to batch concurrently scheduled requests up to `max_num_seqs=64`. This is the natural vLLM analogue of HF right-pad batch-64.
2. `vllm_serial`: client concurrency `INFER_VLLM_CLIENT_CONCURRENCY=1`. The server processes one request at a time. This is the natural vLLM analogue of HF batch-one.
3. `vllm_concurrent_low`: client concurrency `INFER_VLLM_CLIENT_CONCURRENCY=8`. A mid-point condition to detect any monotonic concurrency effect.

Note on stack semantics: vLLM does not right-pad prompts the way HuggingFace Transformers does; PagedAttention attends only over the real prompt tokens. The contrast under vLLM is therefore not "right-pad vs left-pad" but "concurrent batched scheduling vs serial scheduling". This asymmetry is intentional and is what the experiment tests. The manuscript will state it explicitly.

## Datasets, models, seeds, splits, checkpoints

- Datasets: DisTEMIST, SympTEMIST, MedProcNER.
- Models: Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct.
- Seeds: 0, 1, 2.
- Splits: both `dev` and `test`. The dev split is the primary inferential anchor (consistent with the revision reframing). The test split is reported for continuity with the HF primary tables.
- Checkpoints: frozen R0 LoRA adapters from the existing `selectedModels/by_run/<train_run_id>` directories, loaded into vLLM via `--enable-lora` and `--lora-modules`. **No retraining and no hyperparameter changes.**

Total runs: 2 splits × 6 dataset–model blocks × 3 seeds × 3 vLLM conditions = **108 vLLM runs**.

## Output contract and post-processing

Identical to the HF runs already in the manuscript:

- Output format `opt1_bracket_id_rationales` (R0 contract).
- `decoding=d0` (greedy).
- `max_new_tokens=960`.
- `chunk_max_chars=1800`, `chunk_overlap_chars=200`.
- `postprocess_mode=strict_parse` (no boundary repair, no fuzzy alignment).
- Official scorer invocation identical to the existing dev-control runs.

## Generation parameters

- `temperature=0.0`, `top_p=1.0` (vLLM default for greedy).
- `max_tokens=960`.
- No stop strings (matches `r0normal` HF condition).
- No JSON-schema constrained decoding.

## Parity check (mandatory before any condition is run at scale)

Before launching any condition above, a single-document parity check is run:

- One document is chosen deterministically (DisTEMIST, doc id sorted lexicographically; first doc).
- The same prompt is sent to (a) HF `batchone` and (b) `vllm_serial` for one block (DisTEMIST × Llama × seed 0).
- The first 32 generated tokens are recorded for both.
- **Decision rule**: if the first 32 tokens differ, the divergence sources are inspected (BOS handling, system prompt application, tokenizer eos/bos tokens). The protocol either pins both stacks to the same effective configuration and re-runs the parity check, or, if the divergence cannot be eliminated, the manuscript reports the residual configuration difference explicitly and the parity-failed configuration is the one analysed (with the disclaimer documented). The parity check outcome is recorded in `outputs/analysis/vllm/parity_check_<timestamp>.md` regardless.

## Pre-specified primary analyses

All analyses pre-specified here treat the **six dataset–model clusters as the unit of generalisation** (consistent with the manuscript's existing stance). Seed-level statistics are descriptive only.

1. **Primary contrast 1 (cross-stack reproduction)**: paired cluster bootstrap, 10 000 resamples with replacement at the dataset–model cluster level, of strict-F1 deltas `vllm_concurrent − vllm_serial` on the **dev split**. Reported: mean delta, 95 percent percentile cluster interval, six block deltas with seed standard deviations.
2. **Primary contrast 2 (alignment with HF batch effect)**: paired cluster bootstrap of `HF r0normal − HF batchone` (already computed) versus `vllm_concurrent − vllm_serial`. The directional question is whether the vLLM concurrent-vs-serial delta is in the same direction and of comparable magnitude as the HF right-pad-vs-batch-one delta.
3. **Sensitivity 1 (concurrency monotonicity)**: report `vllm_concurrent_low − vllm_serial` cluster mean and interval. Used to assess whether any effect scales with concurrency.
4. **Test-split mirror**: identical analyses on the test split, reported in supplement only, labelled as motivating context consistent with the manuscript's prior framing.

## Pre-specified decision rules

The manuscript wording follows these rules mechanically:

- **Outcome H_A (cross-stack reproduction confirmed)**: declared when the primary contrast 1 cluster mean delta is at least +0.02 strict-F1 and the 95 percent cluster interval excludes zero on the dev split. Manuscript framing: the confound generalises across HuggingFace Transformers and vLLM 0.10.1 within the tested pipeline.
- **Outcome H_B (cross-stack reproduction not confirmed)**: declared when the primary contrast 1 cluster mean delta is below +0.02 strict-F1 or the 95 percent cluster interval includes zero on the dev split. Manuscript framing: the confound localises specifically to HuggingFace Transformers batched generation; vLLM does not exhibit the same task-level degradation under realistic concurrent serving, which precisely scopes the contribution.
- **Inconclusive zone**: if H_A and H_B both partly hold (for example, direction is positive but interval includes zero), the manuscript reports the result as directional but not confirmed under the pre-registered decision rule, and treats both narratives explicitly in Discussion.

In all three cases, the cluster interval and the six block deltas are reported with seed SDs. No re-specification of the decision rule is permitted after results are seen.

## Sensitivity and robustness checks (pre-specified)

- 17-cell sensitivity (exclude MedProcNER × Qwen × seed 1, consistent with the manuscript's existing outlier criterion). Reported once, labelled sensitivity, in the supplement.
- vLLM throughput (tokens/second; wall-clock per dataset) reported as a secondary observation. No claim is anchored on it.
- `vllm_concurrent_low` as the monotonicity check (defined above).

## What this pre-registration does **not** cover

- No retraining, no LoRA hyperparameter changes, no prompt edits.
- No additional vLLM concurrency levels beyond `{1, 8, 64}`.
- No additional datasets, models, seeds, or splits.
- No exploration of alternative scheduling policies, attention backends, or quantisation in vLLM.
- No mechanism instrumentation. The low-level diagnostic is a separate experiment, pre-registered in `docs/protocol_generation_diagnostic.md`.

## Reproducibility metadata to record per run

Stored in `metadata.infer.json` (already produced by `run_inference.py`) plus a supplementary CSV row in `outputs/analysis/vllm/vllm_manifest_<timestamp>.csv`:

- dataset, model, seed, split, condition
- vLLM version (`pip show vllm`)
- vLLM server CLI used to launch
- `max_num_seqs`, `gpu_memory_utilization`, `enforce_eager`
- client concurrency (`INFER_VLLM_CLIENT_CONCURRENCY`)
- LoRA adapter path
- prompt hash
- generate kwargs hash
- partition, node name, GPU model from `nvidia-smi -L`
- CUDA driver version, CUDA runtime version, transformers version (server-side)
- official metric path

## Pre-registration commit and tag

This document is committed and tagged with the annotated git tag `prereg-vllm-cross-stack-v1` on the public repository. The Methods section references this tag and the commit hash. After the tag is pushed, this file is **frozen**; any further edits live in `docs/preregistration_vllm_addendum.md` and are dated, labelled, and explicitly post hoc.
