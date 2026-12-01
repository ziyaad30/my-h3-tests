"""Test 040: reproduce production RoPE scalar arithmetic and compare scalar/tensor divisors."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader


def _rope_scalar_semantics_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 040 requires CUDA; CPU fallback is disabled.")

    inner_dim = 4096
    theta = 10000.0
    max_pos = (20.0, 2048.0, 2048.0)
    exponents = np.linspace(
        math.log(1.0, theta), math.log(theta, theta),
        inner_dim // 6, dtype=np.float64,
    )
    indices_np32 = (
        np.power(theta, exponents) * (math.pi / 2.0)
    ).astype(np.float32)
    index_cpu = torch.from_numpy(indices_np32.copy()).to(torch.float64)
    index_gpu = index_cpu.to("cuda")

    def arrays(t):
        return t.detach().cpu().numpy()

    def compare(a, b):
        aa, bb = arrays(a), arrays(b)
        return float(np.max(np.abs(aa - bb))), int(np.count_nonzero(aa != bb))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 040 | production RoPE Python-scalar semantics isolation",
    ]

    for token_count in (8, 16, 32):
        pos_np = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            pos_np[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            pos_np[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            pos_np[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        p_cpu = torch.from_numpy(pos_np.copy()).to(torch.float64)
        p_gpu = p_cpu.to("cuda")
        mid_cpu = p_cpu.mean(dim=-1)
        mid_gpu = p_gpu.mean(dim=-1)

        # Exact production form: Python float divisors, then * 2.0 - 1.0.
        frac_cpu_scalar = torch.stack((
            mid_cpu[:, 0, :] / max_pos[0],
            mid_cpu[:, 1, :] / max_pos[1],
            mid_cpu[:, 2, :] / max_pos[2],
        ), dim=-1)
        frac_gpu_scalar = torch.stack((
            mid_gpu[:, 0, :] / max_pos[0],
            mid_gpu[:, 1, :] / max_pos[1],
            mid_gpu[:, 2, :] / max_pos[2],
        ), dim=-1)
        signed_cpu_scalar = frac_cpu_scalar.unsqueeze(-1) * 2.0 - 1.0
        signed_gpu_scalar = frac_gpu_scalar.unsqueeze(-1) * 2.0 - 1.0
        product_cpu_scalar = index_cpu.view(1, 1, 1, -1) * signed_cpu_scalar
        product_gpu_scalar = index_gpu.view(1, 1, 1, -1) * signed_gpu_scalar

        # Control: divisors supplied as explicit FP64 tensors (Test 039 form).
        max_cpu_tensor = torch.tensor(max_pos, dtype=torch.float64)
        max_gpu_tensor = max_cpu_tensor.to("cuda")
        frac_cpu_tensor = torch.stack((
            mid_cpu[:, 0, :] / max_cpu_tensor[0],
            mid_cpu[:, 1, :] / max_cpu_tensor[1],
            mid_cpu[:, 2, :] / max_cpu_tensor[2],
        ), dim=-1)
        frac_gpu_tensor = torch.stack((
            mid_gpu[:, 0, :] / max_gpu_tensor[0],
            mid_gpu[:, 1, :] / max_gpu_tensor[1],
            mid_gpu[:, 2, :] / max_gpu_tensor[2],
        ), dim=-1)
        signed_cpu_tensor = frac_cpu_tensor.unsqueeze(-1) * 2.0 - 1.0
        signed_gpu_tensor = frac_gpu_tensor.unsqueeze(-1) * 2.0 - 1.0
        product_cpu_tensor = index_cpu.view(1, 1, 1, -1) * signed_cpu_tensor
        product_gpu_tensor = index_gpu.view(1, 1, 1, -1) * signed_gpu_tensor

        scalar_div_cpu_vs_gpu = compare(frac_cpu_scalar, frac_gpu_scalar)
        scalar_angle_cpu_vs_gpu = compare(product_cpu_scalar, product_gpu_scalar)
        tensor_div_cpu_vs_gpu = compare(frac_cpu_tensor, frac_gpu_tensor)
        tensor_angle_cpu_vs_gpu = compare(product_cpu_tensor, product_gpu_tensor)
        scalar_vs_tensor_cpu = compare(frac_cpu_scalar, frac_cpu_tensor)
        scalar_vs_tensor_gpu = compare(frac_gpu_scalar, frac_gpu_tensor)

        # Compare exact FP32 angles consumed by trig.
        angle_cpu32 = product_cpu_scalar.to(torch.float32)
        angle_gpu32 = product_gpu_scalar.to(torch.float32)
        angle32 = compare(angle_cpu32, angle_gpu32)

        lines.append(
            f"TOKENS {token_count} | "
            f"SCALAR_DIV_CPU_GPU {scalar_div_cpu_vs_gpu[0]:.3g}/{scalar_div_cpu_vs_gpu[1]} | "
            f"SCALAR_PRODUCT_CPU_GPU {scalar_angle_cpu_vs_gpu[0]:.3g}/{scalar_angle_cpu_vs_gpu[1]} | "
            f"TENSOR_DIV_CPU_GPU {tensor_div_cpu_vs_gpu[0]:.3g}/{tensor_div_cpu_vs_gpu[1]} | "
            f"TENSOR_PRODUCT_CPU_GPU {tensor_angle_cpu_vs_gpu[0]:.3g}/{tensor_angle_cpu_vs_gpu[1]} | "
            f"SCALAR_VS_TENSOR_CPU {scalar_vs_tensor_cpu[0]:.3g}/{scalar_vs_tensor_cpu[1]} | "
            f"SCALAR_VS_TENSOR_CUDA {scalar_vs_tensor_gpu[0]:.3g}/{scalar_vs_tensor_gpu[1]} | "
            f"ANGLE32_CPU_GPU {angle32[0]:.3g}/{angle32[1]}"
        )

    lines.extend([
        "",
        "SCOPE: Reproduces the production Python-float max_pos divisors and fused",
        "multiply/subtract expression, then compares them with explicit FP64 divisor",
        "tensors. Uses synthetic positions and the reference frequency grid; it does",
        "not read production patchifier positions or infer checkpoint RoPE metadata.",
    ])
    return "\n".join(lines)


class LTX2VideoROPEScalarSemanticsCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_scalar_semantics_check",)
    FUNCTION = "check_video_rope_scalar_semantics"
    CATEGORY = "LTX-2/Diagnostics"

    def check_video_rope_scalar_semantics(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_scalar_semantics_report(reader)
        print("[LTX-2 TEST 040] production RoPE scalar semantics isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
