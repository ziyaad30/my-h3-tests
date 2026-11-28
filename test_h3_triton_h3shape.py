"""H3-shaped correctness and microbenchmark test for fused attention.

Uses the H3 attention geometry (56 heads x 128 channels) and the same
FP32 streamed online-softmax reference as ComfyUI-H3/h3_transformer_ops.py.

The sequence lengths below are synthetic coverage cases, including tails that
are not multiples of the Triton 16-row / 64-key tiles. They are not asserted
to be production token counts for a particular H3 generation.
"""

from __future__ import annotations

import gc
import math

import torch
import triton

from h3_triton_attention import triton_attention


DEVICE = "cuda"
HEADS = 56
HEAD_DIM = 128
QUERY_CHUNK = 16
KEY_CHUNK = 128

# Include odd tails and several increasing workloads without assuming a
# particular production H3 sequence length.
SEQUENCE_LENGTHS = (127, 128, 129, 257, 513)

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

# Numerical tolerance for comparing two FP32 online-softmax implementations.
ATOL = 2.0e-5
RTOL = 1.0e-4


@torch.no_grad()
def pytorch_streamed_attention(q, k, v):
    """Mirror the PyTorch reference path in h3_transformer_ops.streamed_attention."""
    tokens, heads, dim = q.shape
    scale = 1.0 / math.sqrt(dim)

    q = q.permute(1, 0, 2).contiguous().float()
    k = k.permute(1, 0, 2).contiguous().float()
    v = v.permute(1, 0, 2).contiguous().float()

    output = torch.empty_like(q)

    for q_start in range(0, tokens, QUERY_CHUNK):
        q_end = min(q_start + QUERY_CHUNK, tokens)
        q_part = q[:, q_start:q_end]
        query_count = q_end - q_start

        running_max = torch.full(
            (heads, query_count, 1),
            -float("inf"),
            device=q.device,
            dtype=torch.float32,
        )
        running_sum = torch.zeros_like(running_max)
        running_output = torch.zeros(
            (heads, query_count, dim),
            device=q.device,
            dtype=torch.float32,
        )

        for k_start in range(0, tokens, KEY_CHUNK):
            k_end = min(k_start + KEY_CHUNK, tokens)
            k_part = k[:, k_start:k_end]
            v_part = v[:, k_start:k_end]

            scores = torch.matmul(q_part, k_part.transpose(-1, -2)) * scale
            chunk_max = scores.amax(dim=-1, keepdim=True)
            new_max = torch.maximum(running_max, chunk_max)
            old_scale = torch.exp(running_max - new_max)
            probabilities = torch.exp(scores - new_max)

            running_sum = (
                running_sum * old_scale
                + probabilities.sum(dim=-1, keepdim=True)
            )
            running_output = (
                running_output * old_scale
                + torch.matmul(probabilities, v_part)
            )
            running_max = new_max

        output[:, q_start:q_end] = (
            running_output
            / running_sum.clamp_min(torch.finfo(torch.float32).tiny)
        )

    return output.permute(1, 0, 2).contiguous()


@torch.no_grad()
def run_triton(q, k, v):
    return triton_attention(
        q,
        k,
        v,
        query_chunk=QUERY_CHUNK,
        key_chunk=KEY_CHUNK,
    )


def benchmark_ms(fn, warmup=WARMUP_RUNS, repetitions=BENCHMARK_RUNS):
    for _ in range(warmup):
        result = fn()
        del result

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(repetitions):
        result = fn()
        del result
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repetitions


def peak_additional_mib(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated()
    del result
    gc.collect()
    torch.cuda.synchronize()
    return (peak - baseline) / (1024 ** 2)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    capability = torch.cuda.get_device_capability(0)
    if capability != (7, 5):
        raise RuntimeError(
            f"This experiment is gated to GTX 1650 / sm75; detected {capability}."
        )
    if not triton.__version__.split("+")[0].startswith("3.2."):
        raise RuntimeError(
            f"Expected Triton 3.2.x for this experiment; detected {triton.__version__}."
        )

    print("=" * 88)
    print("H3-SHAPED TRITON ATTENTION TEST")
    print("=" * 88)
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:    {torch.__version__}")
    print(f"Triton:     {triton.__version__}")
    print(f"Capability: {capability}")
    print(f"Shape:      [tokens, {HEADS}, {HEAD_DIM}]")
    print(f"Tiles:      query={QUERY_CHUNK}, key API={KEY_CHUNK}")
    print(f"Sequence lengths: {SEQUENCE_LENGTHS}")
    print("Note: lengths are synthetic test cases, not claimed production lengths.")
    print()

    rows = []
    for tokens in SEQUENCE_LENGTHS:
        print("-" * 88)
        print(f"Testing {tokens} tokens x {HEADS} heads x {HEAD_DIM} channels")

        # Deterministic inputs for each sequence length.
        torch.manual_seed(2026 + tokens)
        q = torch.randn(tokens, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.float32)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        # Compile/initialize before collecting measurements.
        triton_output = run_triton(q, k, v)
        torch.cuda.synchronize()

        reference_output = pytorch_streamed_attention(q, k, v)
        max_error = (reference_output - triton_output).abs().max().item()
        mean_error = (reference_output - triton_output).abs().mean().item()
        matches = torch.allclose(
            reference_output,
            triton_output,
            atol=ATOL,
            rtol=RTOL,
        )
        print(f"Maximum absolute error: {max_error:.9g}")
        print(f"Mean absolute error:    {mean_error:.9g}")
        print(f"Within tolerance:       {matches}")

        if not matches:
            raise AssertionError(
                f"Numerical comparison failed for sequence length {tokens}."
            )

        del reference_output, triton_output
        gc.collect()
        torch.cuda.synchronize()

        pytorch_ms = benchmark_ms(lambda: pytorch_streamed_attention(q, k, v))
        triton_ms = benchmark_ms(lambda: run_triton(q, k, v))
        pytorch_mib = peak_additional_mib(lambda: pytorch_streamed_attention(q, k, v))
        triton_mib = peak_additional_mib(lambda: run_triton(q, k, v))

        speedup = pytorch_ms / triton_ms
        print(f"PyTorch latency:       {pytorch_ms:.4f} ms")
        print(f"Triton latency:        {triton_ms:.4f} ms")
        print(f"Relative speedup:      {speedup:.3f}x")
        print(f"PyTorch extra VRAM:    {pytorch_mib:.2f} MiB")
        print(f"Triton extra VRAM:     {triton_mib:.2f} MiB")

        rows.append(
            (tokens, pytorch_ms, triton_ms, speedup,
             pytorch_mib, triton_mib, max_error)
        )

        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print()
    print("=" * 104)
    print("H3-SHAPED TEST SUMMARY")
    print("=" * 104)
    print(
        f"{'Tokens':>8} {'PyTorch ms':>12} {'Triton ms':>12} "
        f"{'Speedup':>10} {'PT MiB':>10} {'TR MiB':>10} {'Max error':>14}"
    )
    for tokens, pt_ms, tr_ms, speedup, pt_mem, tr_mem, error in rows:
        print(
            f"{tokens:8d} {pt_ms:12.4f} {tr_ms:12.4f} "
            f"{speedup:9.3f}x {pt_mem:10.2f} {tr_mem:10.2f} {error:14.3e}"
        )
    print("=" * 104)
    print("H3-SHAPED TEST PASSED")


if __name__ == "__main__":
    main()
