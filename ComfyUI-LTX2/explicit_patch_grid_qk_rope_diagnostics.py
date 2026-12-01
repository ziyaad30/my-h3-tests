"""Test 044: Q/K + RoPE using an explicitly specified latent patch grid.

This diagnostic does not require a ComfyUI LATENT or a running sampler. Grid
dimensions and scale settings are explicit test inputs, not inferred model data.
"""
from __future__ import annotations

import numpy as np

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import _real_qk_rope_report


class LTX2ExplicitPatchGridQKRoPECheck(LTX2GGUFInspect):
    """Run real checkpoint Q/K + RMSNorm + RoPE on selected grid positions."""

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("qk_rope_report",)
    FUNCTION = "check_explicit_patch_grid_qk_rope"
    CATEGORY = "LTX-2/Diagnostics"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        required = base["required"]
        required["sample_type"] = (["Q3_K", "Q5_K"],)
        required["grid_frames"] = ("INT", {"default": 2, "min": 1, "max": 64})
        required["grid_height"] = ("INT", {"default": 4, "min": 1, "max": 128})
        required["grid_width"] = ("INT", {"default": 4, "min": 1, "max": 128})
        required["fps"] = ("FLOAT", {"default": 24.0, "min": 0.001, "max": 240.0, "step": 0.001})
        required["patch_size"] = ("INT", {"default": 1, "min": 1, "max": 16})
        required["temporal_scale"] = ("INT", {"default": 8, "min": 1, "max": 64})
        required["spatial_scale"] = ("INT", {"default": 32, "min": 1, "max": 256})
        required["causal_fix"] = ("BOOLEAN", {"default": True})
        return base

    def check_explicit_patch_grid_qk_rope(
        self, checkpoint, sample_type, grid_frames, grid_height, grid_width,
        fps, patch_size, temporal_scale, spatial_scale, causal_fix,
    ):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        if fps <= 0:
            raise ValueError("FPS must be greater than zero.")
        if grid_height % patch_size or grid_width % patch_size:
            raise ValueError("Grid height and width must be divisible by patch_size.")

        frame_axis, height_axis, width_axis = np.meshgrid(
            np.arange(grid_frames, dtype=np.float32),
            np.arange(0, grid_height, patch_size, dtype=np.float32),
            np.arange(0, grid_width, patch_size, dtype=np.float32),
            indexing="ij",
        )
        starts = np.stack((frame_axis, height_axis, width_axis), axis=0)
        ends = np.stack((
            frame_axis + 1.0,
            height_axis + float(patch_size),
            width_axis + float(patch_size),
        ), axis=0)
        bounds = np.stack((starts, ends), axis=-1).reshape(3, -1, 2)

        positions = np.empty((1, 3, bounds.shape[1], 2), dtype=np.float32)
        positions[0, 0] = bounds[0] * float(temporal_scale)
        positions[0, 1] = bounds[1] * float(spatial_scale)
        positions[0, 2] = bounds[2] * float(spatial_scale)
        if causal_fix:
            positions[:, 0] = np.maximum(
                positions[:, 0] + 1.0 - float(temporal_scale), 0.0
            )
        positions[:, 0] /= float(fps)

        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_qk_rope_report(
            reader, sample_type, positions_override=positions, token_counts=(8, 16, 32)
        )
        total_tokens = int(positions.shape[2])
        selected = np.linspace(0, total_tokens - 1, num=32, dtype=np.int64)
        header = [
            f"TEST 044 | explicit patch-grid positions + real checkpoint Q/K + RoPE",
            f"GRID: frames={grid_frames}, height={grid_height}, width={grid_width}",
            f"PATCH SIZE: (1, {patch_size}, {patch_size})",
            f"SCALE: temporal={temporal_scale}, spatial={spatial_scale}",
            f"FPS: {fps:.9g} | CAUSAL FIX: {bool(causal_fix)}",
            f"GRID TOKENS: {total_tokens} | TEST TOKEN COUNTS: 8, 16, 32",
            f"32-token position indices: {selected.tolist()}",
            "POSITION SOURCE: explicit diagnostic inputs; no LATENT input or sampler required",
            "CONFIG WARNING: RoPE theta/max_pos/head settings remain the existing LTX-2 reference constants; this test does not prove they are embedded in the distilled GGUF.",
            "",
        ]
        report = report.replace(
            "TEST 023 | real Q/K projections + checkpoint RMSNorm + LTX-2 video RoPE",
            "TEST 044 | real Q/K + RMSNorm + explicit patch-grid RoPE",
        )
        report = report.replace(
            "POSITION GRID: supplied patchifier-grid positions; midpoint indices enabled",
            "POSITION GRID: explicit frame/height/width patch grid; midpoint indices enabled",
        )
        report = report.replace(
            "POSITION GRID: synthetic [t, y, x] ranges; midpoint indices enabled",
            "POSITION GRID: explicit frame/height/width patch grid; midpoint indices enabled",
        )
        report = report.replace(
            "  3-axis video RoPE using explicit synthetic temporal/height/width positions.",
            "  3-axis video RoPE using the explicit patch-grid positions listed above.",
        )
        report = report.replace(
            "  This validates Q/K projection + norm + RoPE, not attention scores, softmax,",
            "  The grid is explicitly specified by diagnostic inputs, not inferred from a model run.\n"
            "  This validates Q/K projection + norm + RoPE, not attention scores, softmax,",
        )
        report = "\n".join(header) + report
        print(
            f"[LTX-2 TEST 044] {sample_type} | 8/16/32 QK tokens | {total_tokens} grid tokens | "
            f"sampled {selected.tolist()}"
        )
        return {"ui": {"text": [report]}, "result": (report,)}
