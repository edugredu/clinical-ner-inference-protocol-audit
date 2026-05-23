#!/usr/bin/env bash
# Batch-size sensitivity sweep: 7 sizes × 6 blocks × 3 seeds = 126 array tasks.
# Submit: sbatch --array=0-125 slurm/batch_size_sweep.sbatch
# Quick single-seed run: sbatch --array=0-41 slurm/batch_size_sweep.sbatch
#   (tasks 0-41 cover all 6 blocks × 7 sizes for seed 0 only)
#SBATCH --job-name=ctxaug_bs_sweep
#SBATCH --partition=dgx,postiguet1,varadero
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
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
# Layout: task_id = seed * 42 + block_idx * 7 + bs_idx
#   seeds: 0, 1, 2
#   blocks (6): distemist/llama3b, distemist/qwen3b,
#               medprocner/llama3b, medprocner/qwen3b,
#               symptemist/llama3b, symptemist/qwen3b
#   batch sizes (7): 1 2 4 8 16 32 64

TASK_ID="${SLURM_ARRAY_TASK_ID}"
BATCH_SIZES=(1 2 4 8 16 32 64)

DATASETS=( distemist  distemist  medprocner  medprocner  symptemist  symptemist )
MODELS=(   llama3b    qwen3b     llama3b     qwen3b      llama3b     qwen3b     )

# Model run_id lookup (handles medprocner/qwen3b seed0 naming anomaly)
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

SEED=$(( TASK_ID / 42 ))
REST=$(( TASK_ID % 42 ))
BLOCK_IDX=$(( REST / 7 ))
BS_IDX=$(( REST % 7 ))

BATCH_SIZE="${BATCH_SIZES[$BS_IDX]}"
DATASET="${DATASETS[$BLOCK_IDX]}"
MODEL_KEY="${MODELS[$BLOCK_IDX]}"
TRAIN_RUN_ID="$(model_run_id "$DATASET" "$MODEL_KEY" "$SEED")"
MODEL_PATH="${REPO_DIR}/selectedModels/by_run/${TRAIN_RUN_ID}"
RUN_ID="sweep_bs${BATCH_SIZE}_${DATASET}_${MODEL_KEY}_seed${SEED}"

echo "=== Task ${TASK_ID}: bs=${BATCH_SIZE} dataset=${DATASET} model=${MODEL_KEY} seed=${SEED} ==="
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
  --batch-size     "${BATCH_SIZE}" \
  --max-new-tokens 960 \
  --chunk-max-chars 1800 \
  --chunk-overlap-chars 200 \
  --run-id         "${RUN_ID}" \
  --outputs-root   "${REPO_DIR}/outputs/runs" \
  --save-raw-output \
  --split test

echo "[done] run_id=${RUN_ID} batch_size=${BATCH_SIZE}"
