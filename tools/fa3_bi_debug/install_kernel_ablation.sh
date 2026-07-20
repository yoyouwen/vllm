#!/usr/bin/env bash
set -euo pipefail

VLLM_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON="${VLLM_DIR}/.venv/bin/python"
FA_DIR=${FA_DIR:-/workspace/flash-attention}
FA_BRANCH=debug-issue-47069-fa3-kernel-ablation
FA_REMOTE=https://github.com/yoyouwen/flash-attention.git
UV_BIN=${UV_BIN:-/root/.local/bin/uv}

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing ${PYTHON}; create the vLLM virtual environment first." >&2
  exit 1
fi
if [[ ! -x "${UV_BIN}" ]]; then
  echo "Missing ${UV_BIN}; install uv or set UV_BIN." >&2
  exit 1
fi

if [[ ! -d "${FA_DIR}/.git" ]]; then
  git clone --recurse-submodules \
    --branch "${FA_BRANCH}" \
    "${FA_REMOTE}" \
    "${FA_DIR}"
else
  if ! git -C "${FA_DIR}" remote get-url issue-debug >/dev/null 2>&1; then
    git -C "${FA_DIR}" remote add issue-debug "${FA_REMOTE}"
  fi
  git -C "${FA_DIR}" fetch issue-debug "${FA_BRANCH}"
  git -C "${FA_DIR}" checkout -B "${FA_BRANCH}" \
    "issue-debug/${FA_BRANCH}"
  git -C "${FA_DIR}" submodule update --init --recursive
fi

VLLM_FLASH_ATTN_BUILD_FA3_ONLY=1 \
VLLM_FLASH_ATTN_ISSUE_47069_QWEN_ONLY=1 \
MAX_JOBS=${MAX_JOBS:-8} \
NVCC_THREADS=${NVCC_THREADS:-2} \
"${UV_BIN}" pip install \
  --python "${PYTHON}" \
  --no-build-isolation \
  --no-deps \
  --editable "${FA_DIR}"

# The editable build also exposes flash-attention's top-level `flash_attn`
# package. FA3-only builds omit flash_attn_2_cuda, while vLLM still imports
# flash_attn.ops.triton.rotary. Remove the temporary editable package after
# locating and copying the debug extension so the original package wins again.
cleanup_editable() {
  "${UV_BIN}" pip uninstall \
    --python "${PYTHON}" \
    vllm-flash-attn >/dev/null 2>&1 || true
}
trap cleanup_editable EXIT

DEBUG_SO=$("${PYTHON}" -c \
  'import vllm_flash_attn._vllm_fa3_C as m; print(m.__file__)')
VLLM_FA_DIR=$("${PYTHON}" -c \
  'import pathlib, vllm.vllm_flash_attn as m; print(pathlib.Path(m.__file__).parent)')
DEST_SO="${VLLM_FA_DIR}/$(basename "${DEBUG_SO}")"

if [[ -f "${DEST_SO}" && ! -f "${DEST_SO}.precompiled" ]]; then
  cp "${DEST_SO}" "${DEST_SO}.precompiled"
fi
cp "${DEBUG_SO}" "${DEST_SO}"

cleanup_editable
trap - EXIT

echo "Installed debug FA3 extension: ${DEST_SO}"
echo "FlashAttention source commit: $(git -C "${FA_DIR}" rev-parse HEAD)"
