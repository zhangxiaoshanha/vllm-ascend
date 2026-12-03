# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare indexer postprocessing on an NPU.

Run: python benchmarks/prepare_indexer_indices.py
Use --dsv41-fixed-prefill to benchmark the 43,000-token A3 case in eager mode.
Times exclude compilation and input allocation.
"""

import argparse
import json
import os
import statistics
from functools import partial

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def reference_indices(selected, positions, compress_ratio):
    visible = ((positions + 1) // compress_ratio).unsqueeze(-1)
    valid = (selected >= 0) & (selected < visible)
    sentinel = torch.iinfo(torch.int32).max
    selected = torch.where(valid, selected, sentinel).sort(dim=-1).values
    return torch.where(selected == sentinel, -1, selected)


def graph_latency_us(fn, value):
    for _ in range(3):
        fn(value)
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    fn(value)
    end.record()
    end.synchronize()
    estimate_ms = max(start.elapsed_time(end), 0.001)
    # Capture at most about 10 ms of work and measure about 50 ms per sample.
    batch = min(32, max(1, int(10 / estimate_ms)))
    repeats = min(20, max(1, int(50 / (batch * estimate_ms))))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        for _ in range(batch):
            output = fn(value)
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (batch * repeats))
    # Keep the captured outputs alive until timing completes.
    del output
    return statistics.median(samples)


def eager_latency_us(fn, value):
    for _ in range(3):
        fn(value)
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn(value)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return statistics.median(samples)


def benchmark(stage, value, reference, fused, *, measure=graph_latency_us, **shape):
    expected, actual = reference(value), fused(value)
    if isinstance(expected, torch.Tensor):
        expected, actual = (expected,), (actual,)
    for output, ref in zip(actual, expected):
        torch.testing.assert_close(output, ref, rtol=0, atol=0)
    original_us = measure(reference, value)
    fused_us = measure(fused, value)
    print(
        json.dumps(
            {
                "stage": stage,
                **shape,
                "reference_us": original_us,
                "triton_us": fused_us,
                "speedup": original_us / fused_us,
            }
        ),
        flush=True,
    )


def previous_a3_handoff(value, *, positions, compress_ratio, output, lengths):
    result = prepare_indexer_indices(value, positions, compress_ratio, indices_output=output, lengths_output=lengths)
    # The old attention handoff called copy_ on two views of this buffer.
    output[:].copy_(result)
    return output


def benchmark_dsv41_fixed_prefill(topk_values):
    prompt_tokens = 43_000
    chunk_size = 8192
    compress_ratio = 2
    for begin in range(0, prompt_tokens, chunk_size):
        end = min(begin + chunk_size, prompt_tokens)
        positions = torch.arange(begin, end, dtype=torch.int64, device="npu")
        for topk in topk_values:
            selected = torch.randint(
                -1, end // compress_ratio + 1, (end - begin, topk), dtype=torch.int32, device="npu"
            )
            baseline_output = torch.empty_like(selected)
            candidate_output = torch.empty_like(selected)
            lengths = torch.empty((end - begin, 1), dtype=torch.int32, device="npu")

            baseline = partial(
                previous_a3_handoff,
                positions=positions,
                compress_ratio=compress_ratio,
                output=baseline_output,
                lengths=lengths,
            )
            candidate = partial(
                prepare_indexer_indices,
                positions=positions,
                compress_ratio=compress_ratio,
                indices_output=candidate_output,
            )
            expected = reference_indices(selected.cpu(), positions.cpu(), compress_ratio)
            torch.testing.assert_close(candidate(selected).cpu(), expected, rtol=0, atol=0)
            benchmark(
                "dsv41_a3_c2_handoff",
                selected,
                baseline,
                candidate,
                measure=eager_latency_us,
                prompt_tokens=prompt_tokens,
                output_tokens=380,
                local_rank=torch.npu.current_device(),
                context_start=begin,
                context_end=end,
                tokens=end - begin,
                topk=topk,
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 256, 4096])
    parser.add_argument("--topk", type=int, nargs="+")
    parser.add_argument(
        "--dsv41-fixed-prefill", action="store_true", help="Run the A3 C2 handoff on 43k prefill chunks."
    )
    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    init_device_properties_triton()
    torch.manual_seed(41 + local_rank)
    if args.dsv41_fixed_prefill:
        benchmark_dsv41_fixed_prefill(args.topk or [512])
        return
    for tokens in args.tokens:
        for topk in args.topk or [128, 2048]:
            selected = torch.randint(-1, 4096, (tokens, topk), dtype=torch.int32, device="npu")
            positions = torch.full((tokens,), 4095, dtype=torch.int64, device="npu")
            benchmark(
                "indices",
                selected,
                partial(reference_indices, positions=positions, compress_ratio=2),
                partial(prepare_indexer_indices, positions=positions, compress_ratio=2),
                tokens=tokens,
                topk=topk,
            )


if __name__ == "__main__":
    main()
