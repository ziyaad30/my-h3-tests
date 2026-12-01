"""Test 035: isolate CUDA RoPE trigonometric precision at longer sequences."""
from __future__ import annotations

import os
import numpy as np
import torch
from gguf.quants import Q3_K, Q5_K

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import (
    LTX2KQuantLinear,
    _read_gguf_float_vector,
    _ltx2_numpy_checkpoint_projection,
    _ltx2_rms_norm_numpy,
    _ltx2_video_rope_numpy,
    _ltx2_video_rope_torch,
)


def _rope_precision_report(reader, sample_type):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 035 requires CUDA; CPU fallback is disabled.")
    decoders = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    if sample_type not in decoders:
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.attn1"
    device = torch.device("cuda")

    layers, biases, norms = {}, {}, {}
    for side in ("q", "k"):
        weight_name = f"{prefix}.to_{side}.weight"
        bias_name = f"{prefix}.to_{side}.bias"
        norm_name = f"{prefix}.{side}_norm.weight"
        layer = LTX2KQuantLinear.from_gguf(reader, weight_name)
        if layer.quant_type != sample_type or (layer.in_features, layer.out_features) != (4096, 4096):
            raise ValueError(f"Unexpected {side.upper()} projection type or shape.")
        bias, _ = _read_gguf_float_vector(reader, bias_name)
        norm, _ = _read_gguf_float_vector(reader, norm_name)
        if bias.shape != (4096,) or norm.shape != (4096,):
            raise ValueError(f"Invalid {side.upper()} bias or RMSNorm shape.")
        layers[side] = (weight_name, layer)
        biases[side] = bias
        norms[side] = norm

    bias_gpu = {k: torch.from_numpy(v.copy()).to(device=device, dtype=torch.float32)
                for k, v in biases.items()}
    norm_gpu = {k: torch.from_numpy(v.copy()).to(device=device, dtype=torch.float32)
                for k, v in norms.items()}

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 035 | {sample_type} | BLOCK {block_id} | CUDA RoPE precision",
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

        input_gpu = torch.from_numpy(inputs.copy()).to(device=device)
        positions_gpu = torch.from_numpy(positions.copy()).to(device=device)
        for side in ("q", "k"):
            weight_name, layer = layers[side]
            gpu_projected = layer(input_gpu, bias=bias_gpu[side])
            gpu_normed = torch.nn.functional.rms_norm(
                gpu_projected, (4096,), weight=norm_gpu[side], eps=1e-6
            )
            normed_gpu_cpu = gpu_normed.detach().cpu().numpy()

            cpu_projected = _ltx2_numpy_checkpoint_projection(
                reader, weight_name, layer, decoders[sample_type],
                inputs, biases[side]
            )
            cpu_normed = _ltx2_rms_norm_numpy(cpu_projected, norms[side])
            projection_diff = float(np.max(np.abs(
                gpu_projected.detach().cpu().numpy() - cpu_projected
            )))
            norm_diff = float(np.max(np.abs(normed_gpu_cpu - cpu_normed)))

            gpu_rope = _ltx2_video_rope_torch(
                gpu_normed.unsqueeze(0), positions_gpu
            ).detach().cpu().numpy()
            gpu_fp64_trig = _ltx2_video_rope_torch(
                gpu_normed.unsqueeze(0), positions_gpu, accurate_trig=True
            ).detach().cpu().numpy()
            normed_cpu_torch = torch.from_numpy(normed_gpu_cpu.copy()).unsqueeze(0)
            positions_cpu = torch.from_numpy(positions.copy())
            cpu_torch_rope = _ltx2_video_rope_torch(
                normed_cpu_torch, positions_cpu
            ).numpy()
            numpy_rope = _ltx2_video_rope_numpy(
                normed_gpu_cpu[None, ...], positions
            )

            cuda_cpu_diff = float(np.max(np.abs(gpu_rope - cpu_torch_rope)))
            fp64_cpu_diff = float(np.max(np.abs(gpu_fp64_trig - cpu_torch_rope)))
            numpy_cpu_diff = float(np.max(np.abs(numpy_rope - cpu_torch_rope)))
            fp64_numpy_diff = float(np.max(np.abs(gpu_fp64_trig - numpy_rope)))
            lines.append(
                f"TOKENS {token_count} {side.upper()} | "
                f"PROJ {projection_diff:.3g} | NORM {norm_diff:.3g} | "
                f"CUDA-CPU {cuda_cpu_diff:.3g} | FP64-CPU {fp64_cpu_diff:.3g} | "
                f"NUMPY-CPU {numpy_cpu_diff:.3g} | FP64-NUMPY {fp64_numpy_diff:.3g}"
            )

    return "\\n".join(lines)


class LTX2VideoRoPEPrecisionCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_precision_check",)
    FUNCTION = "check_video_rope_precision"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_video_rope_precision(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_precision_report(reader, sample_type)
        print(f"[LTX-2 TEST 035] {sample_type} RoPE precision isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
