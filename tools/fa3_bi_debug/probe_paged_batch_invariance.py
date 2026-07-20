# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib

import torch

from vllm.vllm_flash_attn import flash_attn_varlen_func


def tensor_hash(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint16).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    block_size = 16
    num_q_heads = 14
    num_kv_heads = 2
    head_size = 64
    target_q_len = 1
    neighbor_q_len = 129
    target_kv_len = 1024
    neighbor_kv_len = 1536
    blocks_per_row = neighbor_kv_len // block_size
    num_blocks = blocks_per_row * 2

    target_q = torch.randn(
        target_q_len, num_q_heads, head_size, device=device, dtype=dtype
    )
    neighbor_q = torch.randn(
        neighbor_q_len, num_q_heads, head_size, device=device, dtype=dtype
    )
    batched_q = torch.cat((target_q, neighbor_q), dim=0)
    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    value_cache = torch.randn_like(key_cache)

    target_blocks = torch.arange(blocks_per_row, device=device, dtype=torch.int32)
    neighbor_blocks = torch.arange(
        blocks_per_row, num_blocks, device=device, dtype=torch.int32
    )
    block_tables_batched = torch.stack((target_blocks, neighbor_blocks))
    block_tables_alone = target_blocks.unsqueeze(0).contiguous()
    cu_q_alone = torch.tensor([0, target_q_len], device=device, dtype=torch.int32)
    cu_q_batched = torch.tensor(
        [0, target_q_len, target_q_len + neighbor_q_len],
        device=device,
        dtype=torch.int32,
    )
    kv_lens_alone = torch.tensor([target_kv_len], device=device, dtype=torch.int32)
    kv_lens_batched = torch.tensor(
        [target_kv_len, neighbor_kv_len], device=device, dtype=torch.int32
    )
    out_alone = torch.empty_like(target_q)
    out_batched = torch.empty_like(batched_q)

    def run_alone() -> torch.Tensor:
        flash_attn_varlen_func(
            q=batched_q[:target_q_len],
            k=key_cache,
            v=value_cache,
            out=out_alone,
            cu_seqlens_q=cu_q_alone,
            seqused_k=kv_lens_alone,
            max_seqlen_q=target_q_len,
            max_seqlen_k=target_kv_len,
            softmax_scale=head_size**-0.5,
            causal=True,
            block_table=block_tables_alone,
            fa_version=3,
        )
        return out_alone

    def run_batched() -> torch.Tensor:
        flash_attn_varlen_func(
            q=batched_q,
            k=key_cache,
            v=value_cache,
            out=out_batched,
            cu_seqlens_q=cu_q_batched,
            seqused_k=kv_lens_batched,
            max_seqlen_q=neighbor_q_len,
            max_seqlen_k=neighbor_kv_len,
            softmax_scale=head_size**-0.5,
            causal=True,
            block_table=block_tables_batched,
            fa_version=3,
        )
        return out_batched[:target_q_len]

    for _ in range(5):
        run_alone()
        run_batched()
    torch.cuda.synchronize()

    alone_hashes: set[str] = set()
    batched_hashes: set[str] = set()
    cross_equal = 0
    max_abs_diff = 0.0
    max_changed_elements = 0
    for _ in range(args.iterations):
        alone = run_alone().clone()
        batched = run_batched().clone()
        torch.cuda.synchronize()
        alone_hashes.add(tensor_hash(alone))
        batched_hashes.add(tensor_hash(batched))
        cross_equal += int(torch.equal(alone, batched))
        diff = alone.float() - batched.float()
        max_abs_diff = max(max_abs_diff, diff.abs().max().item())
        max_changed_elements = max(
            max_changed_elements, torch.count_nonzero(diff).item()
        )

    print("FA3 paged batch-invariance probe")
    print(f"iterations: {args.iterations}")
    print(f"alone unique hashes: {len(alone_hashes)} {sorted(alone_hashes)}")
    print(f"batched unique hashes: {len(batched_hashes)} {sorted(batched_hashes)}")
    print(f"alone == batched: {cross_equal}/{args.iterations}")
    print(f"max abs diff: {max_abs_diff}")
    print(f"max changed elements: {max_changed_elements}/{target_q.numel()}")


if __name__ == "__main__":
    main()
