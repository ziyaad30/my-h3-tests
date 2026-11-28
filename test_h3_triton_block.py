"""Diagnose numerical propagation and timing in a real-checkpoint H3 block.

Runs the same checkpoint-backed block with PyTorch and Triton attention.
Captures the exact Q/K/V and attention outputs at the integration boundary,
then reports how the attention difference propagates through the block.

Run from the repository root:
    python test_h3_triton_block.py
    python test_h3_triton_block.py --tokens 16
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


def run_block(ops, block, hidden, modulation, indices, positions, inv_freq, use_triton):
    """Run one block and capture tensors at the actual attention call boundary."""
    previous_env = os.environ.get("H3_TRITON_ATTENTION")
    original_attention = ops.streamed_attention
    captured = {}

    def capture_attention(q, k, v, *args, **kwargs):
        captured["q"] = q.detach().float().cpu().clone()
        captured["k"] = k.detach().float().cpu().clone()
        captured["v"] = v.detach().float().cpu().clone()
        result = original_attention(q, k, v, *args, **kwargs)
        captured["attention_output"] = result.detach().float().cpu().clone()
        return result

    try:
        set_attention_mode(use_triton)
        ops.streamed_attention = capture_attention
        start = time.perf_counter()
        output = block(hidden, modulation, indices, positions, inv_freq)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return output.detach().cpu().clone(), elapsed_ms, captured
    finally:
        ops.streamed_attention = original_attention
        if previous_env is None:
            os.environ.pop("H3_TRITON_ATTENTION", None)
        else:
            os.environ["H3_TRITON_ATTENTION"] = previous_env


def compare(label, a, b):
    diff = (a.float() - b.float()).abs()
    max_error = diff.max().item()
    mean_error = diff.mean().item()
    rms_error = diff.square().mean().sqrt().item()
    ref_rms = a.float().square().mean().sqrt().item()
    relative_rms = rms_error / max(ref_rms, 1.0e-30)
    print(
        f"{label:<27} max={max_error:.9g}  mean={mean_error:.9g}  "
        f"rms_diff={rms_error:.9g}  relative_rms={relative_rms:.9g}"
    )
    return max_error, mean_error, relative_rms


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h3-source", type=Path,
                        default=Path(__file__).resolve().parent / "ComfyUI-H3")
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--block-index", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    capability = torch.cuda.get_device_capability(0)
    if capability != (7, 5):
        raise RuntimeError(f"Expected GTX 1650 sm75; got {capability}.")
    if not triton.__version__.split("+")[0].startswith("3.2."):
        raise RuntimeError(f"Expected Triton 3.2.x; got {triton.__version__}.")
    if args.tokens < 1:
        raise ValueError("--tokens must be >= 1.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    ops = load_h3_modules(args.h3_source)
    adaln_module = importlib.import_module(f"{PACKAGE_NAME}.h3_adaln")
    device = torch.device("cuda:0")

    print("=" * 100)
    print("H3 REAL-CHECKPOINT BLOCK — ATTENTION ERROR PROPAGATION DIAGNOSTIC")
    print("=" * 100)
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:    {torch.__version__}")
    print(f"Triton:     {triton.__version__}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Block:      {args.block_index} | synthetic packed tokens: {args.tokens}")
    print("Q/K/V and attention outputs are captured at the real streamed_attention() call.")
    print("This diagnostic does not alter checkpoint weights or the production workflow.")
    print()

    with ops.GGUF(str(args.checkpoint)) as gguf:
        print(f"GGUF tensors: {gguf.tensor_count}", flush=True)
        inv_freq = ops.read_checkpoint_vector(gguf, "rope.inv_freq")
        if inv_freq.numel() != ops.ROTARY_AXIS_DIM:
            raise RuntimeError(f"Unexpected rope.inv_freq length: {inv_freq.numel()}")

        adaln = adaln_module.StreamingAdaLN(gguf, row_tile=512)
        timesteps = torch.tensor([0.5], dtype=torch.float32)
        timestep_indices = torch.zeros(args.tokens, dtype=torch.long)
        modality_ids = np.resize(
            np.asarray([adaln_module.VIDEO, adaln_module.TEXT, adaln_module.AUDIO],
                       dtype=np.int64),
            args.tokens,
        )
        modulation_table, adaln_indices = adaln.project_block(
            args.block_index, timesteps, timestep_indices, modality_ids,
            device=str(device), dtype=torch.float32,
        )
        block = ops.H3TransformerBlock(
            gguf, block_index=args.block_index, device=str(device),
            row_tile=8, token_tile=2,
            query_chunk=QUERY_CHUNK, key_chunk=KEY_CHUNK,
        )

        torch.manual_seed(44100 + args.block_index + args.tokens)
        hidden = torch.randn(args.tokens, HIDDEN_SIZE, dtype=torch.float32)
        positions = torch.zeros(args.tokens, 3, dtype=torch.float32)
        positions[:, 0] = torch.arange(args.tokens, dtype=torch.float32)

        print("Running PyTorch block...", flush=True)
        pt_output, pt_ms, pt_capture = run_block(
            ops, block, hidden, modulation_table, adaln_indices,
            positions, inv_freq, False,
        )
        print("Running Triton block...", flush=True)
        tr_output, tr_ms, tr_capture = run_block(
            ops, block, hidden, modulation_table, adaln_indices,
            positions, inv_freq, True,
        )

        print("\nAttention boundary checks:")
        for name in ("q", "k", "v"):
            if name not in pt_capture or name not in tr_capture:
                raise RuntimeError("Attention capture failed; expected Q/K/V were not recorded.")
            if not torch.equal(pt_capture[name], tr_capture[name]):
                compare(f"{name.upper()} input mismatch", pt_capture[name], tr_capture[name])
                raise AssertionError(f"{name.upper()} inputs differ between runs.")
        print("Q/K/V inputs identical: True")

        compare("Attention output", pt_capture["attention_output"],
                tr_capture["attention_output"])
        compare("Final block output", pt_output, tr_output)
        print(f"\nPyTorch full-block latency: {pt_ms:.3f} ms")
        print(f"Triton full-block latency:  {tr_ms:.3f} ms")
        print(f"Full-block speed ratio:    {pt_ms / tr_ms:.3f}x")
        print("\nInterpretation:")
        print("- Attention-output error isolates the kernel/integration numerical difference.")
        print("- Final block error shows how the real checkpoint projections and residual path")
        print("  propagate that difference; it is not itself an attention-kernel error.")
        print("- Three tokens are a correctness smoke test, not a meaningful speed benchmark.")
        print("- No pass/fail tolerance is imposed on final block output in this diagnostic.")

        del block, adaln, modulation_table, adaln_indices
        del hidden, positions, inv_freq, pt_output, tr_output
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
