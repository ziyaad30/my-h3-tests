"""Test 037: isolate CUDA FP64 RoPE angle construction from trig and rotation."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader


def _rope_angle_arithmetic_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 037 requires CUDA; CPU fallback is disabled.")

    inner_dim = 4096
    theta = 10000.0
    max_pos = (20.0, 2048.0, 2048.0)
    grid_width = inner_dim // 6

    exponents = np.linspace(
        math.log(1.0, theta),
        math.log(theta, theta),
        grid_width,
        dtype=np.float64,
    )
    indices_np64 = np.power(theta, exponents) * (math.pi / 2.0)
    indices_np32 = indices_np64.astype(np.float32)
    indices_gpu64 = torch.from_numpy(indices_np32.copy()).to(
        device="cuda", dtype=torch.float64
    )
    indices_cpu64 = torch.from_numpy(indices_np32.copy()).to(dtype=torch.float64)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 037 | CUDA RoPE angle arithmetic isolation",
    ]

    for token_count in (8, 16, 32):
        positions = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        positions_gpu64 = torch.from_numpy(positions.copy()).to(
            device="cuda", dtype=torch.float64
        )
        mid_gpu = positions_gpu64.mean(dim=-1)
        frac_gpu = torch.stack(
            (
                mid_gpu[:, 0, :] / max_pos[0],
                mid_gpu[:, 1, :] / max_pos[1],
                mid_gpu[:, 2, :] / max_pos[2],
            ),
            dim=-1,
        )
        signed_gpu = frac_gpu.unsqueeze(-1) * 2.0 - 1.0
        product_gpu64 = (
            indices_gpu64.view(1, 1, 1, -1) * signed_gpu.unsqueeze(-1)
        )
        angle_gpu32 = product_gpu64.to(torch.float32)

        positions_cpu64 = positions.astype(np.float64)
        mid_cpu = positions_cpu64.mean(axis=-1)
        frac_cpu = np.stack(
            (
                mid_cpu[:, 0, :] / max_pos[0],
                mid_cpu[:, 1, :] / max_pos[1],
                mid_cpu[:, 2, :] / max_pos[2],
            ),
            axis=-1,
        )
        signed_cpu = frac_cpu[..., None] * 2.0 - 1.0
        product_cpu64 = indices_np32.astype(np.float64)[None, None, None, :] * signed_cpu[..., None]
        angle_cpu32 = product_cpu64.astype(np.float32)

        # Alternate algebraic order, evaluated independently on both devices.
        index_grid_gpu = indices_gpu64.view(1, 1, 1, -1)
        index_grid_cpu = indices_np32.astype(np.float64)[None, None, None, :]
        product_alt_gpu64 = (
            (frac_gpu.unsqueeze(-1) * 2.0) * index_grid_gpu - index_grid_gpu
        )
        product_alt_cpu64 = (
            (frac_cpu[..., None] * 2.0) * index_grid_cpu - index_grid_cpu
        )

        # Compare raw FP64 intermediates before the final FP32 cast, then the
        # exact FP32 angle tensor consumed by torch.sin/cos in Test 036.
        def max_diff(a, b):
            aa = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
            bb = b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)
            return float(np.max(np.abs(aa - bb)))

        lines.append(
            f"TOKENS {token_count} | "
            f"INDEX64 {max_diff(indices_gpu64, indices_cpu64):.3g} | "
            f"FRACTION64 {max_diff(frac_gpu, frac_cpu):.3g} | "
            f"SIGNED64 {max_diff(signed_gpu, signed_cpu):.3g} | "
            f"PRODUCT64 {max_diff(product_gpu64, product_cpu64):.3g} | "
            f"ANGLE32 {max_diff(angle_gpu32, angle_cpu32):.3g} | "
            f"ALT_ORDER64 {max_diff(product_alt_gpu64, product_alt_cpu64):.3g} | "
            f"ORDER_SENS {max_diff(product_gpu64, product_alt_gpu64):.3g}"
        )

    return "\n".join(lines)


class LTX2VideoRoPEAngleArithmeticCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_angle_arithmetic_check",)
    FUNCTION = "check_video_rope_angle_arithmetic"
    CATEGORY = "LTX-2/Diagnostics"

    def check_video_rope_angle_arithmetic(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_angle_arithmetic_report(reader)
        print("[LTX-2 TEST 037] CUDA RoPE angle arithmetic isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
