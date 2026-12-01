"""Test 039: locate the first CPU/CUDA FP64 RoPE arithmetic divergence."""
from __future__ import annotations

import os
import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader


def _rope_fp64_stage_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 039 requires CUDA; CPU fallback is disabled.")

    inner_dim = 4096
    theta = 10000.0
    max_pos = (20.0, 2048.0, 2048.0)
    exponents = np.linspace(0.0, 1.0, inner_dim // 6, dtype=np.float64)
    index_np = (np.power(theta, exponents) * (np.pi / 2.0)).astype(np.float32)

    index_cpu = torch.from_numpy(index_np.copy()).to(torch.float64)
    index_gpu = index_cpu.to("cuda")
    max_cpu = torch.tensor(max_pos, dtype=torch.float64)
    max_gpu = max_cpu.to("cuda")

    def cpu_cuda_arrays(cpu_tensor, gpu_tensor):
        a = cpu_tensor.detach().numpy()
        b = gpu_tensor.detach().cpu().numpy()
        return a, b

    def stats(a, b):
        delta = np.abs(a - b)
        return float(delta.max()), int(np.count_nonzero(a != b))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 039 | CPU vs CUDA FP64 RoPE arithmetic stage isolation",
    ]

    for token_count in (8, 16, 32):
        pos = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            pos[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            pos[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            pos[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        p_cpu = torch.from_numpy(pos.copy()).to(torch.float64)
        p_gpu = p_cpu.to("cuda")

        # Mirror the production expression operation-by-operation on both devices.
        mid_cpu = p_cpu.mean(dim=-1)
        mid_gpu = p_gpu.mean(dim=-1)

        frac_cpu = torch.stack((
            mid_cpu[:, 0, :] / max_cpu[0],
            mid_cpu[:, 1, :] / max_cpu[1],
            mid_cpu[:, 2, :] / max_cpu[2],
        ), dim=-1)
        frac_gpu = torch.stack((
            mid_gpu[:, 0, :] / max_gpu[0],
            mid_gpu[:, 1, :] / max_gpu[1],
            mid_gpu[:, 2, :] / max_gpu[2],
        ), dim=-1)

        doubled_cpu = frac_cpu * 2.0
        doubled_gpu = frac_gpu * 2.0
        signed_cpu = doubled_cpu - 1.0
        signed_gpu = doubled_gpu - 1.0

        scaled_cpu = index_cpu.view(1, 1, 1, -1) * signed_cpu.unsqueeze(-1)
        scaled_gpu = index_gpu.view(1, 1, 1, -1) * signed_gpu.unsqueeze(-1)

        stages = (
            ("MIDPOINT", mid_cpu, mid_gpu),
            ("DIVISION", frac_cpu, frac_gpu),
            ("MULTIPLY_2", doubled_cpu, doubled_gpu),
            ("SUBTRACT_1", signed_cpu, signed_gpu),
            ("FREQ_PRODUCT", scaled_cpu, scaled_gpu),
        )

        stage_stats = []
        for name, ct, gt in stages:
            ca, ga = cpu_cuda_arrays(ct, gt)
            md, count = stats(ca, ga)
            stage_stats.append(f"{name} {md:.3g}/{count}")

        cpu_angle = scaled_cpu.to(torch.float32).numpy()
        gpu_angle = scaled_gpu.to(torch.float32).cpu().numpy()
        angle_max, angle_count = stats(cpu_angle, gpu_angle)

        # Locate the FP64 product pair with the greatest difference and report
        # each value's distance to the nearest FP32 rounding midpoint.
        ca, ga = cpu_cuda_arrays(scaled_cpu, scaled_gpu)
        flat = int(np.argmax(np.abs(ca - ga)))
        ix = np.unravel_index(flat, ca.shape)
        cval, gval = float(ca[ix]), float(ga[ix])

        def midpoint_distance(value):
            rounded = np.float32(value)
            bits = rounded.view(np.uint32)
            lower = np.nextafter(rounded, np.float32(-np.inf), dtype=np.float32)
            upper = np.nextafter(rounded, np.float32(np.inf), dtype=np.float32)
            lo_mid = (float(lower) + float(rounded)) * 0.5
            hi_mid = (float(rounded) + float(upper)) * 0.5
            return min(abs(value - lo_mid), abs(value - hi_mid))

        lines.append(f"TOKENS {token_count} | " + " | ".join(stage_stats))
        lines.append(
            f"ANGLE32_MAX {angle_max:.9g} | ANGLE32_MISMATCH {angle_count} "
            f"| PRODUCT_MAX_IDX {ix} | CPU64 {cval:.17g} | CUDA64 {gval:.17g} "
            f"| PRODUCT_DIFF {abs(cval-gval):.3g} "
            f"| CPU_ROUND_MID_DIST {midpoint_distance(cval):.3g} "
            f"| CUDA_ROUND_MID_DIST {midpoint_distance(gval):.3g}"
        )

    return "\n".join(lines)


class LTX2VideoRoPEFP64StageCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("video_rope_fp64_stage_check",)
    FUNCTION = "check_video_rope_fp64_stages"
    CATEGORY = "LTX-2/Diagnostics"

    def check_video_rope_fp64_stages(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _rope_fp64_stage_report(reader)
        print("[LTX-2 TEST 039] CPU/CUDA FP64 RoPE stage isolation completed")
        return {"ui": {"text": [report]}, "result": (report,)}
