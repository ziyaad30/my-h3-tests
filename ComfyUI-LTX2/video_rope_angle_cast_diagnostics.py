"""Test 038: locate FP64-to-FP32 RoPE angle conversion differences."""
from __future__ import annotations

import os
import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader


def _rope_cast_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 038 requires CUDA; CPU fallback is disabled.")

    inner_dim = 4096
    theta = 10000.0
    max_pos = (20.0, 2048.0, 2048.0)
    exponents = np.linspace(0.0, 1.0, inner_dim // 6, dtype=np.float64)
    indices_np32 = (np.power(theta, exponents) * (np.pi / 2.0)).astype(np.float32)
    indices_cuda64 = torch.from_numpy(indices_np32.copy()).to("cuda", dtype=torch.float64)
    indices_cpu64 = torch.from_numpy(indices_np32.copy()).to(dtype=torch.float64)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 038 | CUDA FP64-to-FP32 RoPE angle cast isolation",
    ]

    for token_count in (8, 16, 32):
        positions = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        p_cuda = torch.from_numpy(positions.copy()).to("cuda", dtype=torch.float64)
        mid_cuda = p_cuda.mean(dim=-1)
        frac_cuda = torch.stack((
            mid_cuda[:, 0, :] / max_pos[0],
            mid_cuda[:, 1, :] / max_pos[1],
            mid_cuda[:, 2, :] / max_pos[2],
        ), dim=-1)
        signed_cuda = frac_cuda.unsqueeze(-1) * 2.0 - 1.0
        product_cuda64 = indices_cuda64.view(1, 1, 1, -1) * signed_cuda

        p_cpu64 = positions.astype(np.float64)
        mid_cpu = p_cpu64.mean(axis=-1)
        frac_cpu = np.stack((
            mid_cpu[:, 0, :] / max_pos[0],
            mid_cpu[:, 1, :] / max_pos[1],
            mid_cpu[:, 2, :] / max_pos[2],
        ), axis=-1)
        signed_cpu = frac_cpu[..., None] * 2.0 - 1.0
        product_cpu64 = indices_np32.astype(np.float64)[None, None, None, :] * signed_cpu

        cuda_cast = product_cuda64.to(torch.float32).cpu().numpy()
        cpu_torch_cast = product_cuda64.cpu().to(torch.float32).numpy()
        numpy_cast_of_cuda = product_cuda64.cpu().numpy().astype(np.float32)
        numpy_cpu_cast = product_cpu64.astype(np.float32)

        def diff(a, b):
            return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

        def mismatch(a, b):
            aa = np.asarray(a, dtype=np.float32)
            bb = np.asarray(b, dtype=np.float32)
            mask = aa.view(np.uint32) != bb.view(np.uint32)
            count = int(mask.sum())
            if not count:
                return "NONE"
            flat = int(np.argmax(np.abs(aa - bb)))
            ix = np.unravel_index(flat, aa.shape)
            return (
                f"{count} | IDX {ix} | A {aa[ix]:.9g} "
                f"| B {bb[ix]:.9g} | DIFF {abs(float(aa[ix])-float(bb[ix])):.9g} "
                f"| BITS {int(aa[ix].view(np.uint32))}:{int(bb[ix].view(np.uint32))}"
            )

        lines.append(
            f"TOKENS {token_count} | CUDA_CAST_VS_CPU_TORCH {diff(cuda_cast, cpu_torch_cast):.3g} "
            f"| CUDA_CAST_VS_NUMPY_SAME_PRODUCT {diff(cuda_cast, numpy_cast_of_cuda):.3g} "
            f"| CPU_TORCH_VS_NUMPY_SAME_PRODUCT {diff(cpu_torch_cast, numpy_cast_of_cuda):.3g} "
            f"| CUDA_VS_CPU_PRODUCT_CAST {diff(cuda_cast, numpy_cpu_cast):.3g}"
        )
        lines.append("CAST_MISMATCH CUDA vs CPU TORCH | " + mismatch(cuda_cast, cpu_torch_cast))
        lines.append("CAST_MISMATCH CUDA vs NUMPY SAME PRODUCT | " + mismatch(cuda_cast, numpy_cast_of_cuda))
        lines.append("CAST_MISMATCH CPU TORCH vs NUMPY SAME PRODUCT | " + mismatch(cpu_torch_cast, numpy_cast_of_cuda))

    return "\n".join(lines)


class LTX2VideoRoPEAngleCastCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_angle_cast_check",)
    FUNCTION = "check_video_rope_angle_cast"
    CATEGORY = "LTX-2/Diagnostics"

    def check_video_rope_angle_cast(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_cast_report(reader)
        print("[LTX-2 TEST 038] CUDA FP64-to-FP32 angle cast isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
