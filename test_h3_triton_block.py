"""Compare a complete real-checkpoint H3 transformer block with/without Triton attention.

Run from the repository root:
    python test_h3_triton_block.py
or:
    python test_h3_triton_block.py --checkpoint "C:\\path\\to\\model.gguf" --block-index 0

This test uses the real GGUF projection weights and norm vectors for one
transformer block. Hidden states and timestep are synthetic. It executes the
same block twice with identical inputs, changing only H3_TRITON_ATTENTION.
It does not run the sampler or modify any model/workflow files.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import os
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
    r"\minimax_h3_fl2va_pruned-Q2_K.gguf"
)

HIDDEN_SIZE = 5376
HEADS = 56
HEAD_DIM = 128
QUERY_CHUNK = 16
KEY_CHUNK = 128
ATOL = 2.0e-5
RTOL = 1.0e-4


def load_h3_modules(source: Path):
    source = source.resolve()
    required = (
        "h3_transformer_ops.py",
        "h3_adaln.py",
        "h3_stream_linear.py",
    )
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing H3 source files in {source}: {', '.join(missing)}"
        )

    # Load under a private package name so relative imports work without
    # running ComfyUI-H3/__init__.py or registering ComfyUI nodes.
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(source)]
    package.__package__ = PACKAGE_NAME
    sys.modules[PACKAGE_NAME] = package

    ops = importlib.import_module(f"{PACKAGE_NAME}.h3_transformer_ops")
    return ops


def set_attention_mode(enabled: bool):
    if enabled:
        os.environ["H3_TRITON_ATTENTION"] = "1"
    else:
        os.environ.pop("H3_TRITON_ATTENTION", None)


def run_block(block, hidden, modulation, indices, positions, inv_freq, use_triton):
    previous = os.environ.get("H3_TRITON_ATTENTION")
    try:
        set_attention_mode(use_triton)
        start = time.perf_counter()
        output = block(hidden, modulation, indices, positions, inv_freq)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return output, elapsed_ms
    finally:
        if previous is None:
            os.environ.pop("H3_TRITON_ATTENTION", None)
        else:
            os.environ["H3_TRITON_ATTENTION"] = previous


def measure_peak_mib(call):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    gc.collect()
    torch.cuda.synchronize()
    return (peak - baseline) / (1024 ** 2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h3-source", type=Path,
                        default=Path(__file__).resolve().parent / "ComfyUI-H3")
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--block-index", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=3,
                        help="Synthetic packed token count; defaults to one video, text and audio token.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GTX 1650 integration test.")
    capability = torch.cuda.get_device_capability(0)
    if capability != (7, 5):
        raise RuntimeError(f"Expected GTX 1650 sm75; detected capability {capability}.")
    if not triton.__version__.split("+")[0].startswith("3.2."):
        raise RuntimeError(f"Expected Triton 3.2.x; detected {triton.__version__}.")
    if args.tokens < 1:
        raise ValueError("--tokens must be at least 1")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"GGUF checkpoint not found: {args.checkpoint}")

    ops = load_h3_modules(args.h3_source)
    from importlib import import_module
    adaln_module = import_module(f"{PACKAGE_NAME}.h3_adaln")

    device = torch.device("cuda:0")
    print("=" * 96)
    print("REAL H3 TRANSFORMER BLOCK — PYTORCH vs TRITON ATTENTION")
    print("=" * 96)
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:    {torch.__version__}")
    print(f"Triton:     {triton.__version__}")
    print(f"Capability: {capability}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Block:      {args.block_index}")
    print(f"Tokens:     {args.tokens} synthetic packed tokens")
    print("Projection weights, norm vectors and RoPE frequencies are read from the real checkpoint.")
    print("Only the attention implementation is switched between the two runs.")
    print()

    with ops.GGUF(str(args.checkpoint)) as gguf:
        print(f"GGUF tensors: {gguf.tensor_count}", flush=True)

        inv_freq = ops.read_checkpoint_vector(gguf, "rope.inv_freq")
        if inv_freq.numel() != ops.ROTARY_AXIS_DIM:
            raise RuntimeError(
                f"Unexpected rope.inv_freq size {inv_freq.numel()}, "
                f"expected {ops.ROTARY_AXIS_DIM}"
            )

        adaln = adaln_module.StreamingAdaLN(gguf, row_tile=512)
        timesteps = torch.tensor([0.5], dtype=torch.float32)
        timestep_indices = torch.zeros(args.tokens, dtype=torch.long)
        modality_ids = np.resize(
            np.asarray([adaln_module.VIDEO, adaln_module.TEXT, adaln_module.AUDIO],
                       dtype=np.int64),
            args.tokens,
        )
        modulation_table, adaln_indices = adaln.project_block(
            args.block_index,
            timesteps,
            timestep_indices,
            modality_ids,
            device=str(device),
            dtype=torch.float32,
        )

        block = ops.H3TransformerBlock(
            gguf,
            block_index=args.block_index,
            device=str(device),
            row_tile=8,
            token_tile=2,
            query_chunk=QUERY_CHUNK,
            key_chunk=KEY_CHUNK,
        )

        torch.manual_seed(44100 + args.block_index + args.tokens)
        hidden = torch.randn(args.tokens, HIDDEN_SIZE, dtype=torch.float32)
        positions = torch.zeros(args.tokens, 3, dtype=torch.float32)
        positions[:, 0] = torch.arange(args.tokens, dtype=torch.float32)

        print("Running full block with original PyTorch streamed attention...", flush=True)
        pytorch_output, pytorch_ms = run_block(
            block, hidden, modulation_table, adaln_indices, positions,
            inv_freq, use_triton=False,
        )
        if pytorch_output.shape != hidden.shape or not torch.isfinite(pytorch_output).all():
            raise RuntimeError("PyTorch block output has an invalid shape or non-finite values.")

        print("Running full block with opt-in Triton attention...", flush=True)
        triton_output, triton_ms = run_block(
            block, hidden, modulation_table, adaln_indices, positions,
            inv_freq, use_triton=True,
        )
        if triton_output.shape != hidden.shape or not torch.isfinite(triton_output).all():
            raise RuntimeError("Triton block output has an invalid shape or non-finite values.")

        difference = (pytorch_output - triton_output).abs()
        max_error = difference.max().item()
        mean_error = difference.mean().item()
        matches = torch.allclose(
            pytorch_output, triton_output, atol=ATOL, rtol=RTOL
        )

        print()
        print(f"Output shape:           {tuple(triton_output.shape)}")
        print(f"Maximum absolute error: {max_error:.9g}")
        print(f"Mean absolute error:    {mean_error:.9g}")
        print(f"Within tolerance:       {matches}")
        print(f"PyTorch full-block time:{pytorch_ms:10.2f} ms")
        print(f"Triton full-block time: {triton_ms:10.2f} ms")
        print(f"Full-block speed ratio: {pytorch_ms / triton_ms:.3f}x")

        del pytorch_output, triton_output, difference
        gc.collect()
        torch.cuda.empty_cache()

        print()
        print("Measuring full-block peak additional allocated VRAM...", flush=True)
        pytorch_peak = measure_peak_mib(
            lambda: run_block(
                block, hidden, modulation_table, adaln_indices, positions,
                inv_freq, use_triton=False,
            )[0]
        )
        triton_peak = measure_peak_mib(
            lambda: run_block(
                block, hidden, modulation_table, adaln_indices, positions,
                inv_freq, use_triton=True,
            )[0]
        )
        print(f"PyTorch peak additional VRAM: {pytorch_peak:.2f} MiB")
        print(f"Triton peak additional VRAM:  {triton_peak:.2f} MiB")

        if not matches:
            raise AssertionError(
                "Full transformer block output differs beyond configured tolerance."
            )

        print()
        print("REAL H3 TRANSFORMER BLOCK TEST PASSED")

        del block, adaln, modulation_table, adaln_indices
        del hidden, positions, inv_freq
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
