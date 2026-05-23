#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [[ -f "${REPO_DIR}/.env" ]]; then
  echo "[SLURM] Loading environment overrides from ${REPO_DIR}/.env"
  # Keep externally provided env vars (e.g., sbatch --export or VAR=... sbatch)
  # and only use .env as defaults for unset vars.
  declare -A _preexisting_env=()
  while IFS= read -r _line; do
    [[ -z "${_line}" || "${_line}" =~ ^[[:space:]]*# ]] && continue
    if [[ "${_line}" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)= ]]; then
      _key="${BASH_REMATCH[1]}"
      if [[ -n "${!_key+x}" ]]; then
        _preexisting_env["${_key}"]="${!_key}"
      fi
    fi
  done < "${REPO_DIR}/.env"

  set -a
  # shellcheck source=/dev/null
  source "${REPO_DIR}/.env"
  set +a

  for _key in "${!_preexisting_env[@]}"; do
    export "${_key}=${_preexisting_env[${_key}]}"
  done

  unset _preexisting_env _key _line
fi

# Apply defaults after loading .env, so .env values are honored unless
# explicitly overridden by pre-existing environment variables.
ENV_PATH="${ENV_PATH:-${REPO_DIR}/.venv}"
INSTALL_XGRAMMAR="${INSTALL_XGRAMMAR:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_AUTO_BOOTSTRAP="${ENV_AUTO_BOOTSTRAP:-1}"

_check_env_needs_bootstrap() {
  if [[ ! -d "${ENV_PATH}" ]]; then
    echo "[SLURM] Environment not found at ${ENV_PATH}. Bootstrapping with setup_env.sh"
    return 0
  elif [[ ! -x "${ENV_PATH}/bin/python" ]]; then
    echo "[SLURM] Environment at ${ENV_PATH} is invalid (missing executable python). Rebuilding."
    return 0
  elif [[ ! -f "${ENV_PATH}/bin/activate" ]]; then
    echo "[SLURM] Environment at ${ENV_PATH} is incomplete (missing activate script). Rebuilding."
    return 0
  elif [[ ! -x "${ENV_PATH}/bin/pip" ]]; then
    echo "[SLURM] Environment at ${ENV_PATH} is incomplete (missing pip). Rebuilding."
    return 0
  elif ! "${ENV_PATH}/bin/pip" --version >/dev/null 2>&1; then
    # Some environments may have a stale console-script wrapper at bin/pip
    # while `python -m pip` remains healthy. Avoid destructive rebuilds in that case.
    if ! "${ENV_PATH}/bin/python" -m pip --version >/dev/null 2>&1; then
      echo "[SLURM] Environment at ${ENV_PATH} is broken (pip cannot start). Rebuilding."
      return 0
    fi
  elif ! "${ENV_PATH}/bin/python" --version >/dev/null 2>&1; then
    echo "[SLURM] Environment at ${ENV_PATH} is broken (python cannot start). Rebuilding."
    return 0
  elif ! "${ENV_PATH}/bin/python" - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)
PY
  then
    echo "[SLURM] Environment at ${ENV_PATH} is not isolated (sys.prefix == sys.base_prefix). Rebuilding."
    return 0
  fi
  return 1
}

# Prevent parallel jobs from rebuilding the same ENV_PATH concurrently.
_env_lock_file="${ENV_PATH}.bootstrap.lock"
_have_flock=0
if command -v flock >/dev/null 2>&1; then
  _have_flock=1
  exec 9>"${_env_lock_file}"
  flock 9
fi

if _check_env_needs_bootstrap; then
  if [[ "${ENV_AUTO_BOOTSTRAP}" != "1" ]]; then
    echo "[SLURM][ERROR] Environment at ${ENV_PATH} needs bootstrap, but ENV_AUTO_BOOTSTRAP=${ENV_AUTO_BOOTSTRAP}." >&2
    echo "[SLURM][ERROR] Run explicit bootstrap once (on target compute node), then rerun job." >&2
    exit 1
  fi
  INSTALL_XGRAMMAR="${INSTALL_XGRAMMAR}" PYTHON_BIN="${PYTHON_BIN}" "${REPO_DIR}/setup_env.sh" "${ENV_PATH}"
fi

if [[ "${_have_flock}" == "1" ]]; then
  flock -u 9
  exec 9>&-
fi

if [[ ! -f "${ENV_PATH}/bin/activate" ]]; then
  echo "[SLURM][ERROR] Environment bootstrap did not produce ${ENV_PATH}/bin/activate" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${ENV_PATH}/bin/activate"

export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

# Default caches to node-local/shared scratch when available.
# Respect any value already provided from .env / sbatch --export / shell.
_scratch_user_root="/scratch/${USER:-$(id -un)}"
if [[ -d "${_scratch_user_root}" && -w "${_scratch_user_root}" ]]; then
  export HF_HOME="${HF_HOME:-${_scratch_user_root}/hf_cache}"
  export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${_scratch_user_root}/triton-cache}"
  export TORCH_HOME="${TORCH_HOME:-${_scratch_user_root}/torch_cache}"
  mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TRITON_CACHE_DIR}" "${TORCH_HOME}"
  echo "[SLURM] Cache root set to ${_scratch_user_root}"
else
  echo "[SLURM][WARN] /scratch user dir not available or not writable (${_scratch_user_root}); keeping current cache env vars."
fi

python --version
python -m pip --version
