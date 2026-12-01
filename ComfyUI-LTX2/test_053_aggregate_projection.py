#!/usr/bin/env python3
"""Test 053: apply the real LTX-2 V1 aggregate projection to captured Gemma3 states.

The full tensor inventory and numerical diagnostics are written to a log file.
The console prints only a compact PASS/FAIL summary.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


TEST_NUMBER = "053"
WEIGHT_KEY = "text_embedding_projection.aggregate_embed.weight"
EXPECTED_LAYERS = 49
EXPECTED_HIDDEN = 3840
EXPECTED_INPUT = EXPECTED_LAYERS * EXPECTED_HIDDEN


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-wheel", default=None, help="Optional isolated llama_cpp wheel target directory")
    parser.add_argument("--model", required=True, help="Gemma3 GGUF path")
    parser.add_argument("--connector", required=True, help="LTX-2 distilled embeddings connector safetensors")
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy forest.")
    parser.add_argument("--log", default="test_053_aggregate_projection.log")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-chunk", type=int, default=64)
    args = parser.parse_args()

    if args.llama_wheel:
        wheel_path = str(Path(args.llama_wheel).resolve())
        if wheel_path not in sys.path:
            sys.path.insert(0, wheel_path)
    from llama_cpp import Llama
    from llama_cpp import llama_cpp as binding

    log_path = Path(args.log)
    started = time.perf_counter()
    lines: list[str] = []

    def report(message: str) -> None:
        lines.append(message)

    report(f"[LTX-2 TEST {TEST_NUMBER}] Aggregate projection validation")
    report(f"MODEL: {args.model}")
    report(f"CONNECTOR: {args.connector}")
    report(f"WEIGHT KEY: {WEIGHT_KEY}")

    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        print("[LTX-2 TEST 053] FAIL — Gemma3 capture API missing")
        return 1

    llm = Llama(
        model_path=args.model,
        n_gpu_layers=args.gpu_layers,
        n_ctx=args.context,
        n_batch=args.batch,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    tokens = llm.tokenize(args.prompt.encode("utf-8"), add_bos=True)
    llm.eval(tokens)

    n_layers = ctypes.c_int32()
    n_tokens = ctypes.c_int32()
    n_embd = ctypes.c_int32()
    ptr = binding.llama_get_gemma3_layer_outputs(
        llm._ctx.ctx,
        ctypes.byref(n_layers),
        ctypes.byref(n_tokens),
        ctypes.byref(n_embd),
    )
    if not ptr:
        raise RuntimeError("Native Gemma3 capture returned NULL")

    if (n_layers.value, n_tokens.value, n_embd.value) != (
        EXPECTED_LAYERS, len(tokens), EXPECTED_HIDDEN
    ):
        raise RuntimeError(
            f"Capture dimensions mismatch: {(n_tokens.value, n_layers.value, n_embd.value)}"
        )

    total = n_layers.value * n_tokens.value * n_embd.value
    captured = np.ctypeslib.as_array(ptr, shape=(total,))
    states_np = captured.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
    del captured

    if not np.isfinite(states_np).all():
        raise RuntimeError("Captured Gemma states contain NaN or Inf")

    # Official V1 input layout is [B,T,D,L]. Native capture is [T,L,D].
    # Reorder to [1,T,D,L], then apply the V1 per-sample/per-layer
    # mean-centred min/max scaling before flattening.
    states = torch.from_numpy(states_np).permute(0, 2, 1).unsqueeze(0).contiguous()
    sequence_length = states.shape[1]
    mean = states.mean(dim=(1, 2), keepdim=True)
    x_min = states.amin(dim=(1, 2), keepdim=True)
    x_max = states.amax(dim=(1, 2), keepdim=True)
    normed = 8.0 * (states - mean) / ((x_max - x_min) + 1e-6)
    normed = normed.reshape(1, sequence_length, EXPECTED_INPUT)

    # The production Gemma encoder uses BF16 for the feature-extractor input.
    normed_bf16 = normed.to(torch.bfloat16)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if args.output_chunk < 1:
        raise ValueError("--output-chunk must be positive")

    report(f"CAPTURE: tokens={n_tokens.value}, layers={n_layers.value}, hidden={n_embd.value}")
    report(f"INPUT LAYOUT: [1,{sequence_length},{EXPECTED_HIDDEN},{EXPECTED_LAYERS}]")
    report(f"NORMALIZED FLAT: {tuple(normed_bf16.shape)} dtype={normed_bf16.dtype}")
    report(f"PROJECTION DEVICE: {device} | OUTPUT CHUNK: {args.output_chunk}")
    report(f"NORMALIZED FINITE: {bool(torch.isfinite(normed_bf16).all())}")

    # Stream output-row slices: the 1.44 GB aggregate matrix is never
    # materialized as a whole in system RAM or VRAM.
    x = normed_bf16.to(device=device)
    output = torch.empty((1, sequence_length, EXPECTED_HIDDEN), dtype=torch.bfloat16, device="cpu")
    projection_start = time.perf_counter()
    with safe_open(args.connector, framework="pt", device="cpu") as sf:
        if WEIGHT_KEY not in sf.keys():
            raise KeyError(f"Missing {WEIGHT_KEY}")
        weight_slice = sf.get_slice(WEIGHT_KEY)
        actual_shape = tuple(weight_slice.get_shape())
        if actual_shape != (EXPECTED_HIDDEN, EXPECTED_INPUT):
            raise RuntimeError(f"Aggregate weight shape mismatch: {actual_shape}")
        for row_start in range(0, EXPECTED_HIDDEN, args.output_chunk):
            row_end = min(row_start + args.output_chunk, EXPECTED_HIDDEN)
            weight = weight_slice[row_start:row_end].to(device=device)
            with torch.inference_mode():
                chunk = F.linear(x, weight)
            output[:, :, row_start:row_end] = chunk.to(device="cpu")
            del weight, chunk
            if device.type == "cuda":
                torch.cuda.synchronize()
    projection_seconds = time.perf_counter() - projection_start
    del x

    finite = bool(torch.isfinite(output).all())
    output_fp32 = output.float()
    rms = torch.sqrt(torch.mean(output_fp32.square())).item()
    abs_max = output_fp32.abs().max().item()
    token_rms = torch.sqrt(torch.mean(output_fp32.square(), dim=-1)).flatten()

    report(f"WEIGHT: ({EXPECTED_HIDDEN}, {EXPECTED_INPUT}) dtype=torch.bfloat16, streamed")
    report(f"OUTPUT: {tuple(output.shape)} dtype={output.dtype}")
    report(f"OUTPUT FINITE: {finite}")
    report(f"OUTPUT RMS: {rms:.8g}")
    report(f"OUTPUT ABS MAX: {abs_max:.8g}")
    report(f"PER-TOKEN RMS: min={token_rms.min().item():.8g} max={token_rms.max().item():.8g}")
    report(f"PROJECTION TIME: {projection_seconds:.3f} sec")
    report("EXPECTED OUTPUT: [1,tokens,3840]")
    passed = (
        output.shape == (1, sequence_length, EXPECTED_HIDDEN)
        and finite
        and rms > 0.0
        and abs_max > 0.0
    )
    report(f"RESULT: {'PASS' if passed else 'FAIL'}")
    report(f"TOTAL TIME: {time.perf_counter() - started:.3f} sec")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[LTX-2 TEST {TEST_NUMBER}] {'PASS' if passed else 'FAIL'}")
    print(f"CAPTURE: {n_tokens.value} tokens x 49 layers x 3840")
    print(f"AGGREGATE: 188160 -> 3840 | BF16")
    print(f"OUTPUT: {tuple(output.shape)} | finite={finite} | RMS={rms:.6g}")
    print(f"LOG: {log_path.resolve()}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[LTX-2 TEST {TEST_NUMBER}] FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
