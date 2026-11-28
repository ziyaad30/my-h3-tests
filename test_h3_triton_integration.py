"""Exercise the real ComfyUI-H3 streamed_attention integration switch.

Run from the repository root:
    python test_h3_triton_integration.py

The test imports ComfyUI-H3/h3_transformer_ops.py without executing the
ComfyUI node-registration package __init__.py. It then calls the actual
streamed_attention() function twice: first with its normal PyTorch path,
then with H3_TRITON_ATTENTION=1.

The tensors use H3 attention geometry (56 heads x 128 channels). Sequence
lengths are synthetic boundary/scale tests, not claimed production lengths.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import math
import os
import sys
import types
from pathlib import Path

import torch
import triton


HEADS = 56
HEAD_DIM = 128
QUERY_CHUNK = 16
KEY_CHUNK = 128
SEQUENCE_LENGTHS = (127, 128, 129, 257, 513)

WARMUP_RUNS = 3
BENCHMARK_RUNS = 10
ATOL = 2.0e-5
RTOL = 1.0e-4
PACKAGE_NAME = "_h3_triton_integration_test"


def load_transformer_ops(h3_source: Path):
    """Load the real module with a lightweight synthetic package namespace."""
    h3_source = h3_source.resolve()
    ops_path = h3_source / "h3_transformer_ops.py"
    if not ops_path.is_file():
        raise FileNotFoundError(
            f"Cannot find {ops_path}. Run this script from the repository "
            "root after pulling the experiment branch, so the ComfyUI-H3 "
            "directory is present."
        )

    # Do not import ComfyUI-H3/__init__.py: that registers every ComfyUI node
    # and can pull in unrelated ComfyUI-only dependencies.
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(h3_source)]
    package.__package__ = PACKAGE_NAME
    sys.modules[PACKAGE_NAME] = package

    module_name = f"{PACKAGE_NAME}.h3_transformer_ops"
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


def call_attention(ops, q, k, v, use_triton: bool):
    previous = os.environ.get("H3_TRITON_ATTENTION")
    try:
        if use_triton:
            os.environ["H3_TRITON_ATTENTION"] = "1"
        else:
            os.environ.pop("H3_TRITON_ATTENTION", None)

        return ops.streamed_attention(
            q,
            k,
            v,
            query_chunk=QUERY_CHUNK,
            key_chunk=KEY_CHUNK,
        )
    finally:
        if previous is None:
            os.environ.pop("H3_TRITON_ATTENTION", None)
        else:
            os.environ["H3_TRITON_ATTENTION"] = previous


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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--h3-source",
        type=Path,
        default=Path(__file__).resolve().parent / "ComfyUI-H3",
        help="Path to the repository's ComfyUI-H3 source directory.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    capability = torch.cuda.get_device_capability(0)
    if capability != (7, 5):
        raise RuntimeError(
            f"This experiment is gated to GTX 1650 / sm75; detected {capability}."
        )
    if not triton.__version__.split("+")[0].startswith("3.2."):
        raise RuntimeError(
            f"Expected Triton 3.2.x; detected {triton.__version__}."
        )

    ops = load_transformer_ops(args.h3_source)

    print("=" * 92)
    print("REAL H3 streamed_attention() INTEGRATION TEST")
    print("=" * 92)
    print(f"GPU:          {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"Triton:       {triton.__version__}")
    print(f"Capability:   {capability}")
    print(f"H3 source:    {args.h3_source.resolve()}")
    print(f"Attention:    {HEADS} heads x {HEAD_DIM} channels")
    print(f"Chunks:       query={QUERY_CHUNK}, key API={KEY_CHUNK}")
    print(f"Lengths:      {SEQUENCE_LENGTHS}")
    print("Test calls the actual transformer_ops.streamed_attention function.")
    print()

    summary = []
    for tokens in SEQUENCE_LENGTHS:
        print("-" * 92)
        print(f"Sequence length: {tokens}")

        torch.manual_seed(8300 + tokens)
        q = torch.randn(
            tokens, HEADS, HEAD_DIM, device="cuda", dtype=torch.float32
        )
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        # First call compiles Triton through the real environment-variable
        # integration branch. The PyTorch path remains the default.
        print("Compiling / warming actual Triton integration path...")
        triton_output = call_attention(ops, q, k, v, use_triton=True)
        torch.cuda.synchronize()

        print("Running actual default PyTorch streamed-attention path...")
        pytorch_output = call_attention(ops, q, k, v, use_triton=False)

        max_error = (pytorch_output - triton_output).abs().max().item()
        mean_error = (pytorch_output - triton_output).abs().mean().item()
        matches = torch.allclose(
            pytorch_output, triton_output, atol=ATOL, rtol=RTOL
        )

        print(f"Maximum absolute error: {max_error:.9g}")
        print(f"Mean absolute error:    {mean_error:.9g}")
        print(f"Within tolerance:       {matches}")

        if not matches:
            raise AssertionError(
                f"Integrated Triton output differs beyond tolerance at {tokens} tokens."
            )

        del pytorch_output, triton_output
        gc.collect()
        torch.cuda.synchronize()

        pytorch_call = lambda: call_attention(ops, q, k, v, use_triton=False)
        triton_call = lambda: call_attention(ops, q, k, v, use_triton=True)

        pytorch_ms = benchmark_ms(pytorch_call)
        triton_ms = benchmark_ms(triton_call)
        pytorch_mib = peak_additional_mib(pytorch_call)
        triton_mib = peak_additional_mib(triton_call)

        speedup = pytorch_ms / triton_ms
        print(f"PyTorch path latency:   {pytorch_ms:.4f} ms")
        print(f"Triton path latency:    {triton_ms:.4f} ms")
        print(f"Relative speedup:       {speedup:.3f}x")
        print(f"PyTorch extra VRAM:     {pytorch_mib:.2f} MiB")
        print(f"Triton extra VRAM:      {triton_mib:.2f} MiB")

        summary.append(
            (tokens, pytorch_ms, triton_ms, speedup,
             pytorch_mib, triton_mib, max_error)
        )

        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print()
    print("=" * 108)
    print("REAL H3 INTEGRATION SUMMARY")
    print("=" * 108)
    print(
        f"{'Tokens':>8} {'PyTorch ms':>12} {'Triton ms':>12} "
        f"{'Speedup':>10} {'PT MiB':>10} {'TR MiB':>10} {'Max error':>14}"
    )
    for tokens, pt_ms, tr_ms, speedup, pt_mem, tr_mem, error in summary:
        print(
            f"{tokens:8d} {pt_ms:12.4f} {tr_ms:12.4f} "
            f"{speedup:9.3f}x {pt_mem:10.2f} {tr_mem:10.2f} {error:14.3e}"
        )
    print("=" * 108)
    print("REAL H3 INTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
