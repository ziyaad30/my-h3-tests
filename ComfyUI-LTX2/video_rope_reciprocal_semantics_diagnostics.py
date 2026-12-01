"""Test 041: verify PyTorch CUDA scalar division's reciprocal-multiply semantics in LTX-2 RoPE."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader


def _rope_reciprocal_semantics_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 041 requires CUDA; CPU fallback is disabled.")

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
    indices_cpu = torch.from_numpy(indices_np32.copy()).to(torch.float64)
    indices_cuda = indices_cpu.to("cuda")

    def as_numpy(value):
        return value.detach().cpu().numpy()

    def compare(a, b):
        aa, bb = as_numpy(a), as_numpy(b)
        return float(np.max(np.abs(aa - bb))), int(np.count_nonzero(aa != bb))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 041 | CUDA scalar division reciprocal-multiply reproduction",
        "REFERENCE: CPU true division vs CPU reciprocal multiply vs CUDA scalar division",
    ]

    for token_count in (8, 16, 32):
        positions_np = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions_np[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions_np[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions_np[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        pos_cpu = torch.from_numpy(positions_np.copy()).to(torch.float64)
        pos_cuda = pos_cpu.to("cuda")
        mid_cpu = pos_cpu.mean(dim=-1)
        mid_cuda = pos_cuda.mean(dim=-1)

        cpu_true_parts = []
        cpu_recip_parts = []
        cuda_scalar_parts = []
        cuda_tensor_parts = []

        for axis, divisor in enumerate(max_pos):
            cpu_values = mid_cpu[:, axis, :]
            cuda_values = mid_cuda[:, axis, :]

            # CPU true division.
            cpu_true_parts.append(cpu_values / divisor)
            # Reproduce CUDA's documented host reciprocal followed by multiply.
            reciprocal = 1.0 / divisor
            cpu_recip_parts.append(cpu_values * reciprocal)
            # Actual CUDA Python-scalar division path.
            cuda_scalar_parts.append(cuda_values / divisor)
            # Correctly-rounded tensor/tensor CUDA control.
            divisor_cuda = torch.tensor(divisor, dtype=torch.float64, device="cuda")
            cuda_tensor_parts.append(cuda_values / divisor_cuda)

        frac_cpu_true = torch.stack(cpu_true_parts, dim=-1)
        frac_cpu_recip = torch.stack(cpu_recip_parts, dim=-1)
        frac_cuda_scalar = torch.stack(cuda_scalar_parts, dim=-1)
        frac_cuda_tensor = torch.stack(cuda_tensor_parts, dim=-1)

        def make_angles(frac, indices):
            signed = frac.unsqueeze(-1) * 2.0 - 1.0
            return indices.view(1, 1, 1, -1) * signed

        angle_cpu_true = make_angles(frac_cpu_true, indices_cpu)
        angle_cpu_recip = make_angles(frac_cpu_recip, indices_cpu)
        angle_cuda_scalar = make_angles(frac_cuda_scalar, indices_cuda)
        angle_cuda_tensor = make_angles(frac_cuda_tensor, indices_cuda)

        comparisons = {
            "FRAC_CPU_TRUE_VS_CUDA_SCALAR": compare(frac_cpu_true, frac_cuda_scalar),
            "FRAC_CPU_RECIP_VS_CUDA_SCALAR": compare(frac_cpu_recip, frac_cuda_scalar),
            "FRAC_CUDA_TENSOR_VS_SCALAR": compare(frac_cuda_tensor, frac_cuda_scalar),
            "ANGLE_CPU_TRUE_VS_CUDA_SCALAR": compare(angle_cpu_true, angle_cuda_scalar),
            "ANGLE_CPU_RECIP_VS_CUDA_SCALAR": compare(angle_cpu_recip, angle_cuda_scalar),
            "ANGLE_CUDA_TENSOR_VS_SCALAR": compare(angle_cuda_tensor, angle_cuda_scalar),
            "ANGLE32_CPU_TRUE_VS_CUDA": compare(
                angle_cpu_true.to(torch.float32), angle_cuda_scalar.to(torch.float32)
            ),
            "ANGLE32_CPU_RECIP_VS_CUDA": compare(
                angle_cpu_recip.to(torch.float32), angle_cuda_scalar.to(torch.float32)
            ),
        }

        lines.append(
            f"TOKENS {token_count} | " + " | ".join(
                f"{name} {values[0]:.3g}/{values[1]}"
                for name, values in comparisons.items()
            )
        )

    lines.extend([
        "",
        "INTERPRETATION: CPU reciprocal-multiply should reproduce the CUDA scalar path",
        "if this PyTorch build uses the documented reciprocal optimization for FP64.",
        "The tensor-divisor path is the correctly-rounded CUDA control. Positions and",
        "frequency grid are synthetic/reference values, not production patchifier output.",
    ])
    return "\n".join(lines)


class LTX2VideoROPEReciprocalSemanticsCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_reciprocal_semantics_check",)
    FUNCTION = "check_video_rope_reciprocal_semantics"
    CATEGORY = "LTX-2/Diagnostics"

    def check_video_rope_reciprocal_semantics(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_reciprocal_semantics_report(reader)
        print("[LTX-2 TEST 041] CUDA scalar division reciprocal-multiply reproduction completed")
        return {"ui": {"text": [report]}, "result": (report,)}
