"""Measure H3 block numerical differences and uncontaminated block timings.

Numerical capture and performance measurement are separate passes. Timed runs
do not copy Q/K/V or attention outputs to the CPU. This remains a diagnostic,
not a generation-quality approval.

Default run:
    python test_h3_triton_block.py

The default token counts (915 and 1426) are derived from the registered
H3SamplerResMultistepLatent node defaults: 480x256, 22 frames, 24 FPS,
no keyframes, and text conditioning between 1 and 512 tokens.

Override the counts explicitly when needed:
    python test_h3_triton_block.py --tokens 3 16
"""

from __future__ import annotations

import argparse
import gc
import importlib
import os
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import triton

PACKAGE_NAME = "_h3_triton_block_test"
DEFAULT_CHECKPOINT = (
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q3_K.gguf"
)
HIDDEN_SIZE = 5376
QUERY_CHUNK = 16
KEY_CHUNK = 128


def load_h3_modules(source: Path):
    source = source.resolve()
    required = ("h3_transformer_ops.py", "h3_adaln.py", "h3_stream_linear.py")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing H3 source files in {source}: {', '.join(missing)}")
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(source)]
    package.__package__ = PACKAGE_NAME
    sys.modules[PACKAGE_NAME] = package
    return importlib.import_module(f"{PACKAGE_NAME}.h3_transformer_ops")


def set_attention_mode(enabled: bool):
    if enabled:
        os.environ["H3_TRITON_ATTENTION"] = "1"
    else:
        os.environ.pop("H3_TRITON_ATTENTION", None)


def run_block(
    ops, block, hidden, modulation, indices, positions, inv_freq,
    use_triton, capture=False,
):
    previous_env = os.environ.get("H3_TRITON_ATTENTION")
    original_attention = ops.streamed_attention
    captured = {}

    def capture_attention(q, k, v, *args, **kwargs):
        # These device-to-host copies are intentionally restricted to the
        # numerical-diagnostic pass. They must never be inside timed runs.
        captured["q"] = q.detach().float().cpu().clone()
        captured["k"] = k.detach().float().cpu().clone()
        captured["v"] = v.detach().float().cpu().clone()
        result = original_attention(q, k, v, *args, **kwargs)
        captured["attention_output"] = result.detach().float().cpu().clone()
        return result

    try:
        set_attention_mode(use_triton)
        ops.streamed_attention = capture_attention if capture else original_attention
        torch.cuda.synchronize()
        baseline_vram = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = block(hidden, modulation, indices, positions, inv_freq)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        peak_extra_mib = max(
            0, torch.cuda.max_memory_allocated() - baseline_vram
        ) / (1024.0 ** 2)
        return output.detach().cpu().clone(), elapsed_ms, peak_extra_mib, captured
    finally:
        ops.streamed_attention = original_attention
        if previous_env is None:
            os.environ.pop("H3_TRITON_ATTENTION", None)
        else:
            os.environ["H3_TRITON_ATTENTION"] = previous_env


def tensor_stats(label, value):
    x = value.float()
    print(
        f"{label:<22} shape={tuple(x.shape)} "
        f"rms={x.square().mean().sqrt().item():.7g} "
        f"mean_abs={x.abs().mean().item():.7g} "
        f"max_abs={x.abs().max().item():.7g}"
    )


def compare(label, reference, candidate):
    a = reference.float()
    b = candidate.float()
    diff = (a - b).abs().flatten()
    rms_diff = diff.square().mean().sqrt().item()
    ref_rms = a.square().mean().sqrt().item()
    relative_rms = rms_diff / max(ref_rms, 1.0e-30)
    quantiles = torch.quantile(
        diff, torch.tensor([0.50, 0.90, 0.99, 0.999], dtype=torch.float32)
    )
    print(f"\n{label}")
    print(f"  max absolute error:  {diff.max().item():.9g}")
    print(f"  mean absolute error: {diff.mean().item():.9g}")
    print(f"  RMS difference:     {rms_diff:.9g}")
    print(f"  reference RMS:      {ref_rms:.9g}")
    print(f"  relative RMS error: {relative_rms:.9g}")
    print(
        "  abs error p50/p90/p99/p99.9: "
        + " / ".join(f"{x.item():.6g}" for x in quantiles)
    )
    for atol, rtol in (
        (2.0e-5, 1.0e-4),
        (5.0e-5, 1.0e-4),
        (1.0e-4, 1.0e-4),
        (2.0e-4, 1.0e-4),
    ):
        print(
            f"  allclose atol={atol:.0e}, rtol={rtol:.0e}: "
            f"{torch.allclose(a, b, atol=atol, rtol=rtol)}"
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h3-source", type=Path,
                        default=Path(__file__).resolve().parent / "ComfyUI-H3")
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--block-index", type=int, default=0)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[915, 1426],
        help=(
            "Synthetic packed token counts to test. Defaults are the verified "
            "sequence-length bounds for the registered H3SamplerResMultistepLatent "
            "node defaults (480x256, 22 frames, 24 FPS), with no keyframes and "
            "1..512 text tokens."
        ),
    )
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timed runs per attention mode after one warmup run.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    capability = torch.cuda.get_device_capability(0)
    if capability != (7, 5):
        raise RuntimeError(f"Expected GTX 1650 sm75; got {capability}.")
    if not triton.__version__.split("+")[0].startswith("3.2."):
        raise RuntimeError(f"Expected Triton 3.2.x; got {triton.__version__}.")
    if not args.tokens or any(n < 1 for n in args.tokens):
        raise ValueError("Every --tokens value must be >= 1.")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    ops = load_h3_modules(args.h3_source)
    adaln_module = importlib.import_module(f"{PACKAGE_NAME}.h3_adaln")
    device = torch.device("cuda:0")

    print("=" * 100)
    print("H3 REAL-CHECKPOINT BLOCK — NUMERICAL ERROR PROFILE")
    print("=" * 100)
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:    {torch.__version__}")
    print(f"Triton:     {triton.__version__}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Block:      {args.block_index}")
    print("Synthetic hidden states; real checkpoint projections, norms and RoPE.")
    print("No tolerance is treated as an automatic quality pass.")
    print()

    with ops.GGUF(str(args.checkpoint)) as gguf:
        print(f"GGUF tensors: {gguf.tensor_count}", flush=True)
        inv_freq = ops.read_checkpoint_vector(gguf, "rope.inv_freq")
        adaln = adaln_module.StreamingAdaLN(gguf, row_tile=512)
        block = ops.H3TransformerBlock(
            gguf, block_index=args.block_index, device=str(device),
            row_tile=8, token_tile=2,
            query_chunk=QUERY_CHUNK, key_chunk=KEY_CHUNK,
        )

        for token_count in args.tokens:
            print("\n" + "=" * 88)
            print(f"TESTING {token_count} SYNTHETIC PACKED TOKENS")
            print("=" * 88)
            timesteps = torch.tensor([0.5], dtype=torch.float32)
            timestep_indices = torch.zeros(token_count, dtype=torch.long)
            modality_ids = np.resize(
                np.asarray([adaln_module.VIDEO, adaln_module.TEXT, adaln_module.AUDIO],
                           dtype=np.int64),
                token_count,
            )
            modulation_table, adaln_indices = adaln.project_block(
                args.block_index, timesteps, timestep_indices, modality_ids,
                device=str(device), dtype=torch.float32,
            )

            torch.manual_seed(44100 + args.block_index + token_count)
            hidden = torch.randn(token_count, HIDDEN_SIZE, dtype=torch.float32)
            positions = torch.zeros(token_count, 3, dtype=torch.float32)
            positions[:, 0] = torch.arange(token_count, dtype=torch.float32)

            # Capture numerical diagnostics in separate, untimed passes.
            # Their device-to-host copies must not contaminate performance data.
            print("Capturing PyTorch numerical reference...", flush=True)
            pt_output, _, _, pt = run_block(
                ops, block, hidden, modulation_table, adaln_indices,
                positions, inv_freq, False, capture=True,
            )
            print("Capturing Triton numerical candidate...", flush=True)
            tr_output, _, _, tr = run_block(
                ops, block, hidden, modulation_table, adaln_indices,
                positions, inv_freq, True, capture=True,
            )

            # Warm both paths with capture disabled before measuring.
            print("Warming PyTorch timing path...", flush=True)
            run_block(
                ops, block, hidden, modulation_table, adaln_indices,
                positions, inv_freq, False,
            )
            print("Warming Triton timing path...", flush=True)
            run_block(
                ops, block, hidden, modulation_table, adaln_indices,
                positions, inv_freq, True,
            )
            gc.collect()
            torch.cuda.empty_cache()

            timings = {"pytorch": [], "triton": []}
            peaks = {"pytorch": [], "triton": []}
            for repeat in range(args.repeats):
                # Alternate order to reduce systematic clock/order bias.
                modes = (("pytorch", False), ("triton", True))
                if repeat % 2:
                    modes = tuple(reversed(modes))
                for mode_name, enabled in modes:
                    print(
                        f"Timed run {repeat + 1}/{args.repeats}: {mode_name}",
                        flush=True,
                    )
                    output, elapsed_ms, peak_mib, _ = run_block(
                        ops, block, hidden, modulation_table, adaln_indices,
                        positions, inv_freq, enabled, capture=False,
                    )
                    timings[mode_name].append(elapsed_ms)
                    peaks[mode_name].append(peak_mib)
                    del output

            pt_ms = statistics.median(timings["pytorch"])
            tr_ms = statistics.median(timings["triton"])
            pt_peak = max(peaks["pytorch"])
            tr_peak = max(peaks["triton"])

            for name in ("q", "k", "v"):
                if name not in pt or name not in tr:
                    raise RuntimeError("Failed to capture Q/K/V at streamed_attention.")
                if not torch.equal(pt[name], tr[name]):
                    raise AssertionError(f"{name.upper()} differs between runs.")
            print("\nQ/K/V inputs identical: True")
            for name in ("q", "k", "v"):
                tensor_stats(name.upper(), pt[name])

            compare("Attention output comparison",
                    pt["attention_output"], tr["attention_output"])
            compare("Full transformer block comparison", pt_output, tr_output)

            print(f"\nTimed repetitions per path: {args.repeats} (median latency)")
            print(f"PyTorch full-block latency: {pt_ms:.3f} ms")
            print(f"Triton full-block latency:  {tr_ms:.3f} ms")
            print(f"Full-block speed ratio:    {pt_ms / tr_ms:.3f}x")
            print(f"PyTorch peak additional VRAM: {pt_peak:.2f} MiB")
            print(f"Triton peak additional VRAM:  {tr_peak:.2f} MiB")

            del modulation_table, adaln_indices, hidden, positions
            del pt_output, tr_output, pt, tr
            gc.collect()
            torch.cuda.empty_cache()

        del block, adaln, inv_freq
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
