#!/usr/bin/env bash
# Same-environment padding ablation.
# Forces postiguet1 partition to use .venv_sys (PyTorch 2.7.1+cu126),
# the same software stack as the primary R0-normal baseline.
# 36 runs: 6 blocks × 2 conditions (right-pad, left-pad) × 3 seeds.
# Submit: sbatch --array=0-35%2 slurm/padding_sameenv.sbatch
#SBATCH --job-name=ctxaug_pad_se
#SBATCH --partition=postiguet1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_out/%x-%A_%a.out
#SBATCH --error=slurm_out/%x-%A_%a.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_DIR}"

# Force same environment as primary baseline
ENV_PATH="${REPO_DIR}/.venv_sys"
# Force HF cache to the user-home location where Llama-3.2-3B-Instruct is already cached
# (postiguet1's scratch dir does not have the gated Llama base model)
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_HUB_OFFLINE=1
source "${REPO_DIR}/slurm/common_env.sh"

TASK_ID="${SLURM_ARRAY_TASK_ID}"

# Layout: task_id = seed*12 + block_idx*2 + cond_idx
#   seeds: 0, 1, 2 (×12 = 36 tasks)
#   blocks (6): same as sweep
#   conditions (2): right-pad, left-pad

DATASETS=( distemist  distemist  medprocner  medprocner  symptemist  symptemist )
MODELS=(   llama3b    qwen3b     llama3b     qwen3b      llama3b     qwen3b     )
PAD_SIDES=( right left )
COND_NAMES=( rightpad leftpad )

model_run_id() {
  local ds="$1" mdl="$2" s="$3"
  if   [[ "$ds" == "distemist"  && "$mdl" == "llama3b" ]]; then echo "train_distemist_opt1_r0_llama3b_seed${s}"
  elif [[ "$ds" == "distemist"  && "$mdl" == "qwen3b"  ]]; then echo "train_distemist_opt1_r0_qwen3b_seed${s}"
  elif [[ "$ds" == "medprocner" && "$mdl" == "llama3b" ]]; then echo "train_medprocner_opt1_r0_llama3b_seed${s}"
  elif [[ "$ds" == "medprocner" && "$mdl" == "qwen3b"  && "$s" == "0" ]]; then echo "train_medprocner_opt1_r0_seed0"
  elif [[ "$ds" == "medprocner" && "$mdl" == "qwen3b"  ]]; then echo "train_medprocner_opt1_r0_qwen3b_seed${s}"
  elif [[ "$ds" == "symptemist" && "$mdl" == "llama3b" ]]; then echo "train_symptemist_opt1_r0_llama3b_seed${s}"
  elif [[ "$ds" == "symptemist" && "$mdl" == "qwen3b"  ]]; then echo "train_symptemist_opt1_r0_qwen3b_seed${s}"
  fi
}

SEED=$(( TASK_ID / 12 ))
REST=$(( TASK_ID % 12 ))
BLOCK_IDX=$(( REST / 2 ))
COND_IDX=$(( REST % 2 ))

DATASET="${DATASETS[$BLOCK_IDX]}"
MODEL_KEY="${MODELS[$BLOCK_IDX]}"
PAD_SIDE="${PAD_SIDES[$COND_IDX]}"
COND_NAME="${COND_NAMES[$COND_IDX]}"

TRAIN_RUN_ID="$(model_run_id "$DATASET" "$MODEL_KEY" "$SEED")"
MODEL_PATH="${REPO_DIR}/selectedModels/by_run/${TRAIN_RUN_ID}"
RUN_ID="padse_${COND_NAME}_${DATASET}_${MODEL_KEY}_seed${SEED}"

echo "=== Task ${TASK_ID}: same-env pad=${PAD_SIDE} dataset=${DATASET} model=${MODEL_KEY} seed=${SEED} ==="

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${REPO_DIR}/outputs/runs/${RUN_ID}"

python "${REPO_DIR}/scripts/run_inference.py" \
  --config  "configs/experiments/phase1_public.yaml" \
  --dataset "${DATASET}" \
  --regime  opt1_r0 \
  --model   "${MODEL_PATH}" \
  --variant-root "${REPO_DIR}/data/variants/${DATASET}/opt1_bracket_id_rationales/r0" \
  --output_format  opt1_bracket_id_rationales \
  --backend        transformers \
  --decoding       d0 \
  --postprocess-mode strict_parse \
  --batch-size     64 \
  --padding-side   "${PAD_SIDE}" \
  --max-new-tokens 960 \
  --chunk-max-chars 1800 \
  --chunk-overlap-chars 200 \
  --run-id         "${RUN_ID}" \
  --outputs-root   "${REPO_DIR}/outputs/runs" \
  --split test

echo "[done] run_id=${RUN_ID} pad=${PAD_SIDE} (postiguet1, .venv_sys)"
