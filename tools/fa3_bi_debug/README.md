# FA3 batch-invariance ablation

This branch starts at vLLM `v0.19.0` and adds experimental controls for
isolating Hopper FA3 batch-invariance failures.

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

## Confirmed root cause

The H100 experiments isolated two FA3 kernel-specialization decisions that
both depend on the batch-wide `max_seqlen_q`:

1. `use_one_mma_wg` selects one or two MMA warp groups.
2. The single-token decode fast path changes causal attention to non-causal.

The second decision also changes the BF16 hdim64 paged-KV tile from the
causal configuration to the non-causal configuration. Although causal and
non-causal attention are mathematically equivalent for a one-token query,
the different reduction tiling changes BF16 output bits. A concurrent prefill
raises `max_seqlen_q`, switches both specializations for existing decode
requests, and can change their final argmax.

The direct probe demonstrated that the same target Q/K/V and block table were
stable within each shape but differed when only `max_seqlen_q` changed:

```text
alone_exact:    hash=69de3a15f4b2fe60
alone_wide_max: hash=55bbf6751ec3a03d, changed=194/896, max_diff=0.0009765625
```

Changing only batch size or `max_seqlen_k` had no effect. Forcing non-causal
attention restored the first hash, confirming the causal-specialization
switch. Disabling AOT scheduler metadata or the persistent scheduler did not
remove the full-model failure.

Run the direct matrix with both specialization decisions fixed:

```bash
FLASHATTN_DEBUG_FORCE_TWO_MMA_WG=1 \
FLASHATTN_DEBUG_KEEP_CAUSAL_DECODE=1 \
VLLM_BATCH_INVARIANT=1 \
.venv/bin/python tools/fa3_bi_debug/probe_paged_batch_invariance.py \
  --iterations 20
```

All normal causal cases should have one identical hash and zero changed
elements. In the full concurrent replay, the combined fix produced three
clean 50-run trials with the upstream persistent scheduler restored.
