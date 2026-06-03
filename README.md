# Silent Inference Confounds in Spanish Clinical NER: Right-Padded Batched Generation Shifts Strict-Span Scores

Code and frozen results supporting the paper:

> **Silent Inference Confounds in Spanish Clinical NER: Right-Padded Batched Generation Shifts Strict-Span Scores**  
> Eduardo Grande — University of Alicante  
> *Journal of Biomedical Informatics (under review)*

## What this repo contains

This repository provides the code, SLURM submission scripts, analysis scripts, pre-specified protocols, and sanitized frozen aggregate results needed to inspect the paper's findings. The compact GitHub snapshot includes the aggregate CSV/JSON artifacts used by the paper tables. Raw per-document predictions are not tracked in Git because they contain dataset text; restore a licensed external archive under `outputs/runs/` only when reproducing scorer-level traces.

## Key finding

Decoding Spanish clinical NER with a decoder-only model at batch size 64 uses **right-padding** by default, which silently degrades strict-span F1 by ~0.07 relative to batch-size-1 decoding. Switching to **left-padding** at batch size 64 recovers the performance without the throughput cost. The effect is reproduced on both test and development splits and confirmed on the primary A100 hardware stack.

## Repository structure

```
src/contextaugmner/     Core library: output contract, parser, alignment, chunking
scripts/
  run_inference.py      Inference driver (flags: --padding-side, --no-tf32, etc.)
  run_eval_bundle.py    Strict-span scorer producing metrics/summary.json
analysis/scripts/       Scripts that reproduce every table and figure in the paper
slurm/                  SLURM array job templates for all reported experiments
docs/                   Locked-before-run protocol files for vLLM and diagnostic controls
configs/
  experiments/          Base training configuration
  sweeps/               Per-dataset-model training sweep configs
env/
  requirements_venv_sys.txt           Primary environment (A100, PyTorch 2.7.1+cu126)
  requirements_venv_sys_varadero.txt  Post-hoc ablation environment (PyTorch 2.11.0+cu130)
frozen_results/         Frozen aggregate CSVs and JSON used to produce the paper tables
outputs/analysis/       Sanitized compatibility copy of paper-referenced aggregate artifacts
outputs/runs/           Restore the external raw prediction archive here; not tracked in Git
```

## Reproducing the central contrast

```bash
# Install the library
pip install -e .

# Reproduce the central contrast (R0-normal vs R0 batch-one)
# Requires: licensed dataset JSONL files under data/processed/,
# a trained adapter or merged checkpoint, and a CUDA GPU.
python scripts/run_inference.py \
  --config configs/experiments/phase1_public.yaml \
  --dataset distemist \
  --regime r0 \
  --variant-root data/variants/distemist/opt1_bracket_id_rationales/r0 \
  --split dev \
  --model <path/to/r0_adapter_or_merged_checkpoint> \
  --backend transformers \
  --decoding d0 \
  --output_format opt1_bracket_id_rationales \
  --prompt-version v1 \
  --max-new-tokens 960 \
  --batch-size 64 \
  --padding-side right \
  --outputs-root outputs/runs \
  --run-id my_rightpad64

python scripts/run_inference.py \
  --config configs/experiments/phase1_public.yaml \
  --dataset distemist \
  --regime r0 \
  --variant-root data/variants/distemist/opt1_bracket_id_rationales/r0 \
  --split dev \
  --model <path/to/r0_adapter_or_merged_checkpoint> \
  --backend transformers \
  --decoding d0 \
  --output_format opt1_bracket_id_rationales \
  --prompt-version v1 \
  --max-new-tokens 960 \
  --batch-size 1 \
  --outputs-root outputs/runs \
  --run-id my_batchone

# Score the outputs
python scripts/run_eval_bundle.py \
  --config configs/experiments/phase1_public.yaml \
  --run-dir outputs/runs/my_rightpad64 \
  --split dev
```

## Reproducing the analysis tables

The aggregate files used by the paper tables are available in both `frozen_results/` and the paper-referenced compatibility layout under `outputs/analysis/`. The checked-in CSV/JSON files can be inspected directly without rerunning inference. The `outputs/analysis/` copy is sanitized: raw generated text, entity surface strings, source document identifiers, and local absolute paths were redacted. Scripts that rebuild tables from per-run predictions or scorer metadata require the external raw prediction archive restored under `outputs/runs/`.

After restoring the raw run archive, representative table-generation commands are:

```bash
python analysis/scripts/analyze_batch_size_sweep.py
python analysis/scripts/analyze_padding_ablations.py
python analysis/scripts/compute_hierarchical_ci.py
python analysis/scripts/analyze_devset_replication.py
# etc.
```

## Datasets

MedProcNER, SympTEMIST, and DisTEMIST are publicly released Spanish clinical NER benchmarks distributed by their respective shared-task organizers. They are not included in this repository; download them from the original shared-task pages and follow each dataset's license terms.

## Model weights

Trained LoRA adapter weights (Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct, 3 seeds × 3 datasets × 2 regimes) are publicly deposited at:

https://huggingface.co/collections/edugredu/contextaugmner-paper-lora-adapters

They remain subject to the upstream base-model license terms (Llama 3.2 community license; Qwen 2.5 research licence terms).

## Hardware and environments

All matched-control and development-split experiments ran on NVIDIA A100-SXM4-40GB (PyTorch 2.7.1+cu126, transformers 4.56.1). Post-hoc batch-size, padding, and TF32 ablations ran on NVIDIA RTX PRO 6000 Blackwell (PyTorch 2.11.0+cu130, transformers 4.56.1). See `env/` for full package lists.

## Citation

To be added upon acceptance.
