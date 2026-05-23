#!/usr/bin/env bash
# Padding/sorting ablations: 4 conditions × 6 blocks × 3 seeds = 72 array tasks.
# All conditions use batch_size=64 (R0-normal default). Varies padding side and sorting.
# Submit: sbatch --array=0-71 slurm/padding_ablations.sbatch
# Quick single-seed: sbatch --array=0-23 slurm/padding_ablations.sbatch
#SBATCH --job-name=ctxaug_pad_abl
#SBATCH --partition=dgx,postiguet1,varadero
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_out/%x-%A_%a.out
#SBATCH --error=slurm_out/%x-%A_%a.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_DIR}"

if [[ -z "${ENV_PATH:-}" ]]; then
  case "${SLURM_JOB_PARTITION:-}" in
    varadero*) ENV_PATH="${REPO_DIR}/.venv_sys_varadero" ;;
    *)         ENV_PATH="${REPO_DIR}/.venv_sys" ;;
  esac
fi
source "${REPO_DIR}/slurm/common_env.sh"

# ── Task index decomposition ──────────────────────────────────────────────────
# Layout: task_id = seed * 24 + block_idx * 4 + cond_idx
#   seeds: 0, 1, 2
#   blocks (6): same as sweep
#   conditions (4): left+sorted, left+unsorted, right+sorted, right+unsorted

TASK_ID="${SLURM_ARRAY_TASK_ID}"

DATASETS=( distemist  distemist  medprocner  medprocner  symptemist  symptemist )
MODELS=(   llama3b    qwen3b     llama3b     qwen3b      llama3b     qwen3b     )

# Condition arrays
PAD_SIDES=( left left right right )
SORT_FLAGS=( --group-by-prompt-len --no-group-by-prompt-len --group-by-prompt-len --no-group-by-prompt-len )
COND_NAMES=( left_sorted left_unsorted right_sorted right_unsorted )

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

SEED=$(( TASK_ID / 24 ))
REST=$(( TASK_ID % 24 ))
BLOCK_IDX=$(( REST / 4 ))
COND_IDX=$(( REST % 4 ))

DATASET="${DATASETS[$BLOCK_IDX]}"
MODEL_KEY="${MODELS[$BLOCK_IDX]}"
PAD_SIDE="${PAD_SIDES[$COND_IDX]}"
SORT_FLAG="${SORT_FLAGS[$COND_IDX]}"
COND_NAME="${COND_NAMES[$COND_IDX]}"

TRAIN_RUN_ID="$(model_run_id "$DATASET" "$MODEL_KEY" "$SEED")"
MODEL_PATH="${REPO_DIR}/selectedModels/by_run/${TRAIN_RUN_ID}"
RUN_ID="pad_${COND_NAME}_${DATASET}_${MODEL_KEY}_seed${SEED}"

echo "=== Task ${TASK_ID}: cond=${COND_NAME} dataset=${DATASET} model=${MODEL_KEY} seed=${SEED} ==="
echo "    model_path=${MODEL_PATH}  run_id=${RUN_ID}"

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
  ${SORT_FLAG} \
  --max-new-tokens 960 \
  --chunk-max-chars 1800 \
  --chunk-overlap-chars 200 \
  --run-id         "${RUN_ID}" \
  --outputs-root   "${REPO_DIR}/outputs/runs" \
  --save-raw-output \
  --split test

echo "[done] run_id=${RUN_ID} cond=${COND_NAME}"
