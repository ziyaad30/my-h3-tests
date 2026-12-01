"""Test 043: build LTX-2 video RoPE positions from an actual ComfyUI latent."""
from __future__ import annotations

import torch


class LTX2VideoPatchifierPositionCheck:
    """Reproduce the upstream VideoLatentPatchifier -> get_pixel_coords path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.001, "max": 240.0, "step": 0.001}),
                "patch_size": ("INT", {"default": 1, "min": 1, "max": 16}),
                "temporal_scale": ("INT", {"default": 8, "min": 1, "max": 64}),
                "spatial_scale": ("INT", {"default": 32, "min": 1, "max": 256}),
                "causal_fix": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("position_report",)
    FUNCTION = "check_positions"
    CATEGORY = "LTX-2/Diagnostics"
    OUTPUT_NODE = True

    def check_positions(
        self, latent, fps, patch_size, temporal_scale, spatial_scale, causal_fix
    ):
        samples = latent.get("samples")
        if not isinstance(samples, torch.Tensor) or samples.ndim != 5:
            raise ValueError("Expected ComfyUI LATENT samples with shape [B,C,F,H,W].")
        if fps <= 0:
            raise ValueError("FPS must be greater than zero.")

        batch, channels, frames, height, width = map(int, samples.shape)
        if height % patch_size or width % patch_size:
            raise ValueError(
                f"Latent H/W ({height}x{width}) must be divisible by patch_size={patch_size}."
            )
        device = samples.device
        grid_f = torch.arange(0, frames, 1, device=device, dtype=torch.float32)
        grid_h = torch.arange(0, height, patch_size, device=device, dtype=torch.float32)
        grid_w = torch.arange(0, width, patch_size, device=device, dtype=torch.float32)
        coords = torch.meshgrid(grid_f, grid_h, grid_w, indexing="ij")
        starts = torch.stack(coords, dim=0)
        ends = torch.stack(
            [
                starts[0] + 1,
                starts[1] + patch_size,
                starts[2] + patch_size,
            ],
            dim=0,
        )
        bounds = torch.stack((starts, ends), dim=-1)
        bounds = bounds.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        bounds = bounds.reshape(batch, 3, -1, 2).contiguous()

        positions = torch.stack(
            (
                bounds[:, 0] * temporal_scale,
                bounds[:, 1] * spatial_scale,
                bounds[:, 2] * spatial_scale,
            ),
            dim=1,
        )
        if causal_fix:
            positions[:, 0] = (
                positions[:, 0] + 1 - temporal_scale
            ).clamp(min=0)
        positions = positions.to(torch.float32)
        positions[:, 0] = positions[:, 0] / float(fps)

        token_count = int(positions.shape[2])
        sample_indices = sorted(set((0, min(1, token_count - 1), token_count // 2, token_count - 1)))
        lines = [
            "FILE: actual ComfyUI LATENT input",
            "TEST 043 | production video patchifier position construction",
            f"LATENT SHAPE: B={batch}, C={channels}, F={frames}, H={height}, W={width}",
            f"PATCH GRID: F={frames}, H={height // patch_size}, W={width // patch_size}",
            f"TOKEN COUNT: {token_count}",
            f"PATCH SIZE: (1, {patch_size}, {patch_size})",
            f"SCALE FACTORS: time={temporal_scale}, height={spatial_scale}, width={spatial_scale}",
            f"FPS: {fps:.9g}",
            f"CAUSAL FIX: {bool(causal_fix)}",
            f"OUTPUT DEVICE: {positions.device}",
            f"OUTPUT DTYPE: {positions.dtype}",
            f"POSITIONS SHAPE: {tuple(positions.shape)} [B,3,T,2]",
            "AXES: time, height, width; bounds: [start, end)",
            "",
            "SAMPLED POSITION BOUNDS:",
        ]
        cpu = positions[0].detach().cpu()
        for idx in sample_indices:
            t, y, x = cpu[:, idx, :].tolist()
            lines.append(
                f"  TOKEN {idx}: T=({t[0]:.9g},{t[1]:.9g}) "
                f"Y=({y[0]:.9g},{y[1]:.9g}) X=({x[0]:.9g},{x[1]:.9g})"
            )

        # Independent scalar reference for the generated coordinate values.
        # This also catches flattening/order errors in the meshgrid construction.
        ref_rows = []
        gh, gw = height // patch_size, width // patch_size
        for idx in sample_indices:
            fi = idx // (gh * gw)
            rem = idx % (gh * gw)
            yi, xi = divmod(rem, gw)
            t0, t1 = fi * temporal_scale, (fi + 1) * temporal_scale
            if causal_fix:
                t0, t1 = max(0, t0 + 1 - temporal_scale), max(0, t1 + 1 - temporal_scale)
            t0, t1 = t0 / fps, t1 / fps
            y0, y1 = yi * patch_size * spatial_scale, (yi * patch_size + patch_size) * spatial_scale
            x0, x1 = xi * patch_size * spatial_scale, (xi * patch_size + patch_size) * spatial_scale
            ref_rows.append((idx, (t0, t1), (y0, y1), (x0, x1)))

        max_error = 0.0
        for idx, t_ref, y_ref, x_ref in ref_rows:
            actual = cpu[:, idx, :].tolist()
            expected = (t_ref, y_ref, x_ref)
            for axis in range(3):
                for bound in range(2):
                    max_error = max(max_error, abs(actual[axis][bound] - expected[axis][bound]))
        lines.extend([
            "",
            f"SCALAR REFERENCE MAX ABS ERROR: {max_error:.9g}",
            f"POSITION CHECK: {'PASS' if max_error == 0.0 else 'FAIL'}",
            "",
            "SCOPE: Uses the actual latent tensor dimensions and reproduces the upstream",
            "VideoLatentPatchifier grid order, [start,end) bounds, VAE scaling, causal",
            "temporal correction, and FPS normalization. This validates generated positions",
            "for this latent shape; it does not inspect the checkpoint's embedded model config",
            "or run Q/K projections and RoPE.",
        ])
        report = "\n".join(lines)
        print(f"[LTX-2 TEST 043] {token_count} actual latent positions | max error {max_error:.9g}")
        return {"ui": {"text": [report]}, "result": (report,)}
