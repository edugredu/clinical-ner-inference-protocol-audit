#!/usr/bin/env bash
# Dev-set replication of central protocol contrasts.
# Replicates R0-normal vs batch-one vs left-pad-bs64 on the dev split
# to address concerns about test-set probing in the post hoc audit.
# 54 runs: 6 blocks × 3 conditions × 3 seeds.
# Submit: sbatch --array=0-53%6 slurm/devset_replication.sbatch
#SBATCH --job-name=ctxaug_dev_repl
#SBATCH --partition=varadero,postiguet1,dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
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
# Force HF cache to user-home location where gated Llama-3.2-3B-Instruct is cached
export HF_HOME="${HOME}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_HUB_OFFLINE=1
source "${REPO_DIR}/slurm/common_env.sh"

TASK_ID="${SLURM_ARRAY_TASK_ID}"

# Layout: task_id = seed*18 + block_idx*3 + cond_idx
#   seeds: 0, 1, 2 (×18 = 54 tasks)
#   blocks (6): same as sweep
#   conditions (3): r0normal, batchone, leftpad64

DATASETS=( distemist  distemist  medprocner  medprocner  symptemist  symptemist )
MODELS=(   llama3b    qwen3b     llama3b     qwen3b      llama3b     qwen3b     )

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

SEED=$(( TASK_ID / 18 ))
REST=$(( TASK_ID % 18 ))
BLOCK_IDX=$(( REST / 3 ))
COND_IDX=$(( REST % 3 ))

DATASET="${DATASETS[$BLOCK_IDX]}"
MODEL_KEY="${MODELS[$BLOCK_IDX]}"
TRAIN_RUN_ID="$(model_run_id "$DATASET" "$MODEL_KEY" "$SEED")"
MODEL_PATH="${REPO_DIR}/selectedModels/by_run/${TRAIN_RUN_ID}"

case "${COND_IDX}" in
  0)
    COND_NAME="r0normal"
    BATCH=64
    PAD_FLAG=""
    ;;
  1)
    COND_NAME="batchone"
    BATCH=1
    PAD_FLAG=""
    ;;
  2)
    COND_NAME="leftpad64"
    BATCH=64
    PAD_FLAG="--padding-side left"
    ;;
esac

RUN_ID="dev_${COND_NAME}_${DATASET}_${MODEL_KEY}_seed${SEED}"

echo "=== Task ${TASK_ID}: dev-set ${COND_NAME} dataset=${DATASET} model=${MODEL_KEY} seed=${SEED} ==="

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
  --batch-size     "${BATCH}" \
  ${PAD_FLAG} \
  --max-new-tokens 960 \
  --chunk-max-chars 1800 \
  --chunk-overlap-chars 200 \
  --run-id         "${RUN_ID}" \
  --outputs-root   "${REPO_DIR}/outputs/runs" \
  --split dev

echo "[done] run_id=${RUN_ID} cond=${COND_NAME}"
