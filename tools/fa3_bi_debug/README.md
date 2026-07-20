# FA3 batch-invariance ablation

This branch starts at vLLM `v0.19.0` and adds one experimental variable:

```bash
VLLM_FA3_BI_DISABLE_AOT=1
```

It disables FA3 AOT scheduler metadata only when `VLLM_BATCH_INVARIANT=1`.
The default is `0`, so the baseline remains identical to vLLM `v0.19.0`.

## RunPod setup

Use an H100 pod with at least 80 GB of disk. In a persistent volume:

```bash
git clone <your-vllm-fork-url> vllm
cd vllm
git checkout debug/issue-47069-fa3-batch-invariance

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install httpx

curl -L \
  https://gist.githubusercontent.com/Yunzez/17d3a7994f0458fb8e186d96433a735b/raw/2b88aefa244a8a0d77de138f2f293f623ba83367/repro_minimal.py \
  -o /workspace/repro_minimal.py
```

Confirm the environment before each cell:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
.venv/bin/python -m vllm.collect_env
git rev-parse HEAD
```

## Cell A: v0.19.0 baseline

Start the server:

```bash
VLLM_BATCH_INVARIANT=1 \
VLLM_FA3_BI_DISABLE_AOT=0 \
.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --port 8000 \
  --enable-prefix-caching \
  --attention-backend FLASH_ATTN \
  --attention-config '{"flash_attn_version": 3}'
```

From a second shell:

```bash
.venv/bin/python /workspace/repro_minimal.py --runs 20 \
  | tee /workspace/fa3-bi-cell-a.log
```

Stop the server before starting the next cell.

## Cell B: disable FA3 AOT metadata

Start the same server with only one variable changed:

```bash
VLLM_BATCH_INVARIANT=1 \
VLLM_FA3_BI_DISABLE_AOT=1 \
.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --port 8000 \
  --enable-prefix-caching \
  --attention-backend FLASH_ATTN \
  --attention-config '{"flash_attn_version": 3}'
```

Then run:

```bash
.venv/bin/python /workspace/repro_minimal.py --runs 20 \
  | tee /workspace/fa3-bi-cell-b.log
```

Run each cell three times. A useful result has 60 replays per cell.

## Interpretation

- A diverges and B is clean: investigate FA3 AOT scheduler metadata.
- A and B both diverge: move to FA3 kernel configuration ablations, starting
  with `use_one_mma_wg` and paged-KV TMA.
- Neither diverges: verify FA3 was selected, then increase to 100 replays.

Keep the server logs and both cell logs. Record the image name, driver, CUDA,
PyTorch, vLLM commit, and FlashAttention version with the result.

## Cell C: force the two-MMA-WG FA3 path

If Cell B still diverges, stop the server and build the pinned FA3 ablation:

```bash
cd /workspace/vllm
tools/fa3_bi_debug/install_kernel_ablation.sh \
  | tee /workspace/fa3-kernel-build.log
```

Then start the server with AOT enabled and the two-MMA-WG override:

```bash
FLASHATTN_DEBUG_FORCE_TWO_MMA_WG=1 \
VLLM_BATCH_INVARIANT=1 \
VLLM_FA3_BI_DISABLE_AOT=0 \
HF_HUB_OFFLINE=1 \
.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model /workspace/models/Qwen2.5-0.5B-Instruct \
  --served-model-name Qwen/Qwen2.5-0.5B-Instruct \
  --port 8000 \
  --enable-prefix-caching \
  --attention-backend FLASH_ATTN \
  --attention-config '{"flash_attn_version": 3}'
```

Run the same replay from another terminal:

```bash
.venv/bin/python /workspace/repro_minimal.py --runs 20 \
  | tee /workspace/fa3-bi-cell-c-run1.log
```

- B diverges and C is clean: the batch-wide one/two-MMA-WG selection is the
  leading root cause.
- B and C both diverge: instrument the persistent tile scheduler next.
