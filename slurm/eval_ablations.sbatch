#!/usr/bin/env bash
# Batch evaluation for all ablation runs (sweep_*, pad_*, notf32_*).
# CPU-only: reads predictions and computes strict-span F1.
# Submit: sbatch slurm/eval_ablations.sbatch
# Results appear in each run's metrics/ directory.
#SBATCH --job-name=ctxaug_eval_abl
#SBATCH --partition=dgx,postiguet1,varadero
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_out/%x-%j.out
#SBATCH --error=slurm_out/%x-%j.err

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

OUTPUTS_ROOT="${REPO_DIR}/outputs/runs"
CONFIG="${REPO_DIR}/configs/experiments/phase1_public.yaml"

OK=0
FAIL=0

for run_dir in "${OUTPUTS_ROOT}"/sweep_* "${OUTPUTS_ROOT}"/pad_* "${OUTPUTS_ROOT}"/notf32_*; do
  [[ -d "${run_dir}" ]] || continue

  # Skip if metrics already computed
  if [[ -f "${run_dir}/metrics/summary.json" ]]; then
    echo "[skip] $(basename "${run_dir}") — already has metrics"
    continue
  fi

  echo "[eval] $(basename "${run_dir}")"
  if python "${REPO_DIR}/scripts/run_eval_bundle.py" \
       --config  "${CONFIG}" \
       --run-dir "${run_dir}" \
       --split   test \
       --schema  strict 2>&1; then
    OK=$(( OK + 1 ))
  else
    echo "[FAIL] $(basename "${run_dir}")" >&2
    FAIL=$(( FAIL + 1 ))
  fi
done

echo "============================================"
echo "Evaluation complete: OK=${OK}  FAIL=${FAIL}"
echo "============================================"
