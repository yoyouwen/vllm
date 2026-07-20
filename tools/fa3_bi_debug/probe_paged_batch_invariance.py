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
    case_specs = [
        ("alone_exact", 0, target_kv_len, target_q_len, target_kv_len, True),
        ("alone_wide_max", 0, target_kv_len, neighbor_q_len, neighbor_kv_len, True),
        (
            "alone_wide_max_noncausal",
            0,
            target_kv_len,
            neighbor_q_len,
            neighbor_kv_len,
            False,
        ),
        ("batch_short", 1, target_kv_len, target_q_len, target_kv_len, True),
        (
            "batch_long_q",
            neighbor_q_len,
            target_kv_len,
            neighbor_q_len,
            target_kv_len,
            True,
        ),
        (
            "batch_long_q_noncausal",
            neighbor_q_len,
            target_kv_len,
            neighbor_q_len,
            target_kv_len,
            False,
        ),
        ("batch_long_k", 1, neighbor_kv_len, target_q_len, neighbor_kv_len, True),
        (
            "batch_long_both",
            neighbor_q_len,
            neighbor_kv_len,
            neighbor_q_len,
            neighbor_kv_len,
            True,
        ),
    ]
    cases: dict[str, tuple[torch.Tensor, ...]] = {}
    for name, neighbor_tokens, neighbor_kv, max_q, max_k, causal in case_specs:
        if neighbor_tokens == 0:
            query = batched_q[:target_q_len]
            cu_q = torch.tensor([0, target_q_len], device=device, dtype=torch.int32)
            kv_lens = torch.tensor(
                [target_kv_len], device=device, dtype=torch.int32
            )
            block_tables = block_tables_alone
        else:
            query = batched_q[: target_q_len + neighbor_tokens]
            cu_q = torch.tensor(
                [0, target_q_len, target_q_len + neighbor_tokens],
                device=device,
                dtype=torch.int32,
            )
            kv_lens = torch.tensor(
                [target_kv_len, neighbor_kv], device=device, dtype=torch.int32
            )
            block_tables = block_tables_batched
        output = torch.empty_like(query)
        cases[name] = (
            query,
            cu_q,
            kv_lens,
            block_tables,
            output,
            torch.tensor(max_q),
            torch.tensor(max_k),
            torch.tensor(causal),
        )

    def run_case(name: str) -> torch.Tensor:
        query, cu_q, kv_lens, block_tables, output, max_q, max_k, causal = cases[
            name
        ]
        flash_attn_varlen_func(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_q,
            seqused_k=kv_lens,
            max_seqlen_q=int(max_q),
            max_seqlen_k=int(max_k),
            softmax_scale=head_size**-0.5,
            causal=bool(causal),
            block_table=block_tables,
            fa_version=3,
        )
        return output[:target_q_len]

    for _ in range(5):
        for name, *_ in case_specs:
            run_case(name)
    torch.cuda.synchronize()

    hashes: dict[str, set[str]] = {name: set() for name, *_ in case_specs}
    equal_to_reference = {name: 0 for name, *_ in case_specs}
    max_abs_diff = {name: 0.0 for name, *_ in case_specs}
    max_changed_elements = {name: 0 for name, *_ in case_specs}
    for _ in range(args.iterations):
        outputs = {name: run_case(name).clone() for name, *_ in case_specs}
        torch.cuda.synchronize()
        reference = outputs["alone_exact"]
        for name, output in outputs.items():
            hashes[name].add(tensor_hash(output))
            equal_to_reference[name] += int(torch.equal(reference, output))
            diff = reference.float() - output.float()
            max_abs_diff[name] = max(max_abs_diff[name], diff.abs().max().item())
            max_changed_elements[name] = max(
                max_changed_elements[name], torch.count_nonzero(diff).item()
            )

    print("FA3 paged batch-invariance metadata matrix")
    print(f"iterations: {args.iterations}")
    for name, *_ in case_specs:
        print(
            f"{name}: unique={len(hashes[name])} "
            f"hashes={sorted(hashes[name])} "
            f"equal_ref={equal_to_reference[name]}/{args.iterations} "
            f"max_abs_diff={max_abs_diff[name]} "
            f"changed={max_changed_elements[name]}/{target_q.numel()}"
        )


if __name__ == "__main__":
    main()
