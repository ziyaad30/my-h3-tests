
import gc
import math
import time

import torch
import triton

from h3_triton_attention import triton_attention


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda"
HEADS = 2
HEAD_DIM = 128

QUERY_CHUNK = 16
KEY_CHUNK = 128

WARMUP_RUNS = 5
BENCHMARK_RUNS = 20

SEQUENCE_LENGTHS = [128, 256, 512, 1024, 2048]


# ============================================================
# PyTorch streamed online-softmax reference
# ============================================================

@torch.no_grad()
def pytorch_reference(q, k, v,
                      query_chunk=QUERY_CHUNK,
                      key_chunk=KEY_CHUNK):

    tokens, heads, dim = q.shape

    q = q.float().permute(1, 0, 2).contiguous()
    k = k.float().permute(1, 0, 2).contiguous()
    v = v.float().permute(1, 0, 2).contiguous()

    scale = 1.0 / math.sqrt(dim)

    output = torch.empty_like(q)

    for query_start in range(0, tokens, query_chunk):
        query_end = min(query_start + query_chunk, tokens)

        q_chunk = q[:, query_start:query_end, :]
        query_length = query_end - query_start

        running_max = torch.full(
            (heads, query_length, 1),
            float("-inf"),
            device=q.device,
            dtype=torch.float32,
        )

        running_sum = torch.zeros_like(running_max)

        running_output = torch.zeros(
            (heads, query_length, dim),
            device=q.device,
            dtype=torch.float32,
        )

        for key_start in range(0, tokens, key_chunk):
            key_end = min(key_start + key_chunk, tokens)

            k_chunk = k[:, key_start:key_end, :]
            v_chunk = v[:, key_start:key_end, :]

            scores = torch.matmul(
                q_chunk,
                k_chunk.transpose(-2, -1),
            ) * scale

            chunk_max = scores.max(
                dim=-1,
                keepdim=True,
            ).values

            new_max = torch.maximum(
                running_max,
                chunk_max,
            )

            old_scale = torch.exp(running_max - new_max)
            new_scores = torch.exp(scores - new_max)

            running_sum = (
                running_sum * old_scale
                + new_scores.sum(dim=-1, keepdim=True)
            )

            running_output = (
                running_output * old_scale
                + torch.matmul(new_scores, v_chunk)
            )

            running_max = new_max

        output[:, query_start:query_end, :] = (
            running_output / running_sum
        )

    return output.permute(1, 0, 2).contiguous()


# ============================================================
# Triton wrapper
# ============================================================

@torch.no_grad()
def run_triton(q, k, v):
    return triton_attention(
        q,
        k,
        v,
        query_chunk=QUERY_CHUNK,
        key_chunk=KEY_CHUNK,
    )


# ============================================================
# Benchmark timing
# ============================================================

def benchmark_function(fn,
                       warmup=WARMUP_RUNS,
                       repetitions=BENCHMARK_RUNS):

    for _ in range(warmup):
        result = fn()
        del result

    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    for _ in range(repetitions):
        result = fn()
        del result

    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event) / repetitions


# ============================================================
# Peak additional allocated VRAM
# ============================================================

def measure_peak_memory(fn):

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    baseline = torch.cuda.memory_allocated()

    torch.cuda.reset_peak_memory_stats()

    result = fn()

    torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated()
    additional_memory = peak - baseline

    del result

    gc.collect()
    torch.cuda.synchronize()

    return additional_memory / (1024 ** 2)


# ============================================================
# Main benchmark
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("=" * 65)
    print("H3 TRITON ATTENTION BENCHMARK")
    print("=" * 65)

    print(f"GPU:       {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:   {torch.__version__}")
    print(f"Triton:    {triton.__version__}")
    print(f"Device:    {torch.cuda.get_device_capability(0)}")
    print(f"Heads:     {HEADS}")
    print(f"Head dim:  {HEAD_DIM}")
    print(f"Q chunk:   {QUERY_CHUNK}")
    print(f"K chunk:   {KEY_CHUNK}")
    print()

    results = []

    for tokens in SEQUENCE_LENGTHS:

        print("=" * 65)
        print(f"SEQUENCE LENGTH: {tokens}")
        print("=" * 65)

        torch.manual_seed(42)

        q = torch.randn(
            tokens,
            HEADS,
            HEAD_DIM,
            device=DEVICE,
            dtype=torch.float32,
        )

        k = torch.randn_like(q)
        v = torch.randn_like(q)

        def run_pytorch():
            return pytorch_reference(q, k, v)

        def run_triton_call():
            return run_triton(q, k, v)

        # Compile and initialize Triton before measurements.
        print("Warming up Triton / compiling if necessary...")

        warmup_output = run_triton_call()
        del warmup_output

        torch.cuda.synchronize()

        # ----------------------------------------------------
        # Correctness
        # ----------------------------------------------------

        print("Checking numerical correctness...")

        pytorch_output = run_pytorch()
        triton_output = run_triton_call()

        max_error = (
            pytorch_output - triton_output
        ).abs().max().item()

        mean_error = (
            pytorch_output - triton_output
        ).abs().mean().item()

        print(f"Maximum absolute error: {max_error:.9g}")
        print(f"Mean absolute error:    {mean_error:.9g}")

        del pytorch_output
        del triton_output

        gc.collect()
        torch.cuda.synchronize()

        # ----------------------------------------------------
        # Timing
        # ----------------------------------------------------

        print()
        print("Benchmarking PyTorch...")

        pytorch_ms = benchmark_function(run_pytorch)

        print("Benchmarking Triton...")

        triton_ms = benchmark_function(run_triton_call)

        # ----------------------------------------------------
        # Memory
        # ----------------------------------------------------

        print("Measuring PyTorch peak allocated VRAM...")

        pytorch_memory = measure_peak_memory(run_pytorch)

        print("Measuring Triton peak allocated VRAM...")

        triton_memory = measure_peak_memory(run_triton_call)

        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        speedup = pytorch_ms / triton_ms

        print()
        print("-" * 65)
        print(f"PyTorch latency:       {pytorch_ms:.4f} ms")
        print(f"Triton latency:        {triton_ms:.4f} ms")
        print(f"Speedup:               {speedup:.3f}x")
        print()
        print(f"PyTorch extra VRAM:    {pytorch_memory:.2f} MB")
        print(f"Triton extra VRAM:     {triton_memory:.2f} MB")
        print("-" * 65)

        results.append({
            "tokens": tokens,
            "max_error": max_error,
            "mean_error": mean_error,
            "pytorch_ms": pytorch_ms,
            "triton_ms": triton_ms,
            "speedup": speedup,
            "pytorch_memory": pytorch_memory,
            "triton_memory": triton_memory,
        })

        del q, k, v

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # ========================================================
    # Final summary
    # ========================================================

    print()
    print("=" * 90)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 90)

    print(
        f"{'Tokens':>8} "
        f"{'PyTorch ms':>12} "
        f"{'Triton ms':>12} "
        f"{'Speedup':>10} "
        f"{'PT VRAM':>12} "
        f"{'TR VRAM':>12} "
        f"{'Max error':>14}"
    )

    for result in results:
        print(
            f"{result['tokens']:>8} "
            f"{result['pytorch_ms']:>12.4f} "
            f"{result['triton_ms']:>12.4f} "
            f"{result['speedup']:>9.3f}x "
            f"{result['pytorch_memory']:>11.2f} "
            f"{result['triton_memory']:>11.2f} "
            f"{result['max_error']:>14.3e}"
        )

    print("=" * 90)
    print("BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
