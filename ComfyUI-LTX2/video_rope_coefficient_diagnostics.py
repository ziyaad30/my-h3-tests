"""Test 036: identify whether CUDA RoPE drift starts in angles, trig, or rotation."""
from __future__ import annotations

import os
import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import (
    LTX2KQuantLinear,
    _read_gguf_float_vector,
    _ltx2_video_rope_torch,
)


def _rope_coefficient_report(reader, sample_type):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 036 requires CUDA; CPU fallback is disabled.")
    block_id = 10 if sample_type == "Q3_K" else 0
    if sample_type not in ("Q3_K", "Q5_K"):
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    prefix = f"transformer_blocks.{block_id}.attn1"
    device = torch.device("cuda")
    layers = {}
    norms = {}
    for side in ("q", "k"):
        name = f"{prefix}.to_{side}.weight"
        norm_name = f"{prefix}.{side}_norm.weight"
        layer = LTX2KQuantLinear.from_gguf(reader, name)
        if layer.quant_type != sample_type or layer.in_features != 4096 or layer.out_features != 4096:
            raise ValueError(f"Unexpected {side.upper()} projection type or dimensions.")
        norm, _ = _read_gguf_float_vector(reader, norm_name)
        if norm.shape != (4096,):
            raise ValueError(f"Unexpected {side.upper()} RMSNorm shape.")
        layers[side] = layer
        norms[side] = torch.from_numpy(norm.copy()).to(device=device, dtype=torch.float32)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 036 | {sample_type} | BLOCK {block_id} | RoPE coefficient isolation",
    ]
    for token_count in (8, 16, 32):
        idx = np.arange(4096, dtype=np.float32)
        inputs = np.stack([
            np.sin(idx * np.float32(0.013 + i * 0.001))
            + np.cos(idx * np.float32(0.007 + i * 0.0007))
            for i in range(token_count)
        ]).astype(np.float32, copy=False)
        positions = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)
        x = torch.from_numpy(inputs.copy()).to(device=device)
        pos_gpu = torch.from_numpy(positions.copy()).to(device=device)
        pos_cpu = torch.from_numpy(positions.copy())
        for side in ("q", "k"):
            projected = layers[side](x)
            normed = torch.nn.functional.rms_norm(
                projected, (4096,), weight=norms[side], eps=1e-6
            )
            normed_cpu = normed.detach().cpu()
            _, gpu_debug = _ltx2_video_rope_torch(
                normed.unsqueeze(0), pos_gpu, return_debug=True
            )
            _, gpu64_debug = _ltx2_video_rope_torch(
                normed.unsqueeze(0), pos_gpu, accurate_trig=True, return_debug=True
            )
            _, cpu_debug = _ltx2_video_rope_torch(
                normed_cpu.unsqueeze(0), pos_cpu, return_debug=True
            )
            gpu_out = _ltx2_video_rope_torch(normed.unsqueeze(0), pos_gpu)
            gpu64_out = _ltx2_video_rope_torch(
                normed.unsqueeze(0), pos_gpu, accurate_trig=True
            )
            cpu_out = _ltx2_video_rope_torch(normed_cpu.unsqueeze(0), pos_cpu)

            def diff(a, b):
                return float((a.detach().cpu() - b.detach().cpu()).abs().max().item())

            lines.append(
                f"TOKENS {token_count} {side.upper()} | "
                f"POS {diff(gpu_debug['position_midpoints'], cpu_debug['position_midpoints']):.3g} | "
                f"FRACTION {diff(gpu_debug['fractional'], cpu_debug['fractional']):.3g} | "
                f"ANGLE {diff(gpu_debug['freqs'], cpu_debug['freqs']):.3g} | "
                f"COS {diff(gpu_debug['cos_freq'], cpu_debug['cos_freq']):.3g} | "
                f"SIN {diff(gpu_debug['sin_freq'], cpu_debug['sin_freq']):.3g} | "
                f"COS64 {diff(gpu64_debug['cos_freq'], cpu_debug['cos_freq']):.3g} | "
                f"SIN64 {diff(gpu64_debug['sin_freq'], cpu_debug['sin_freq']):.3g} | "
                f"ROT {diff(gpu_out, cpu_out):.3g} | ROT64 {diff(gpu64_out, cpu_out):.3g}"
            )
    return "\n".join(lines)


class LTX2VideoRoPECoefficientCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_coefficient_check",)
    FUNCTION = "check_video_rope_coefficients"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_video_rope_coefficients(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_coefficient_report(reader, sample_type)
        print(f"[LTX-2 TEST 036] {sample_type} RoPE coefficient isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
