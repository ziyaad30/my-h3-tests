"""B5.2: independent CPU reference for all checkpoint timestep/AdaLN branches."""
from __future__ import annotations

import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from .dense_probe import _resolve_gguf
from .gguf_reader import GGUFReader, GGML_TYPES
from .av_block import VIDEO_DIM, AUDIO_DIM, GGUFBlockWeights, _dense_array
from .av_latent_probe import _adaln


BRANCHES = (
    ("video_timestep", "adaln_single", VIDEO_DIM, 6, 1000.0),
    ("audio_timestep", "audio_adaln_single", AUDIO_DIM, 6, 1000.0),
    ("video_cross_scale_shift", "av_ca_video_scale_shift_adaln_single", VIDEO_DIM, 4, 1000.0),
    ("audio_cross_scale_shift", "av_ca_audio_scale_shift_adaln_single", AUDIO_DIM, 4, 1000.0),
    ("video_cross_gate", "av_ca_a2v_gate_adaln_single", VIDEO_DIM, 1, 1.0),
    ("audio_cross_gate", "av_ca_v2a_gate_adaln_single", AUDIO_DIM, 1, 1.0),
)


def _cpu_linear(reader, name, x):
    weight, dims, kind = _dense_array(reader, name)
    if kind not in ("F32", "BF16") or len(dims) != 2:
        raise ValueError(f"{name}: independent B5.2 CPU reference requires an F32/BF16 matrix; got {kind} {dims}")
    in_features, out_features = dims
    if x.shape[-1] != in_features:
        raise ValueError(f"{name}: input width {x.shape[-1]} != GGUF input width {in_features}")
    # GGUF stores linear dimensions as [in_features, out_features], while
    # the logical PyTorch weight is [out_features, in_features]. The payload
    # order matches the latter contiguous matrix layout used by the loader.
    w = weight.numpy().reshape(out_features, in_features)
    bias_name = name[:-6] + "bias"
    bias, bias_dims, bias_kind = _dense_array(reader, bias_name)
    if bias_kind not in ("F32", "BF16") or bias_dims != (out_features,):
        raise ValueError(f"{bias_name}: expected dense bias [{out_features}], got {bias_kind} {bias_dims}")
    y = x.numpy() @ w.T
    y += bias.numpy().reshape(1, out_features)
    return torch.from_numpy(np.asarray(y, dtype=np.float32).copy())


def _cpu_silu(x):
    # Stable SiLU, independently evaluated on the CPU reference path.
    a = x.numpy()
    y = np.empty_like(a, dtype=np.float32)
    positive = a >= 0
    y[positive] = a[positive] / (1.0 + np.exp(-a[positive]))
    exp_a = np.exp(a[~positive])
    y[~positive] = a[~positive] * exp_a / (1.0 + exp_a)
    return torch.from_numpy(y)


def _reference_branch(reader, prefix, width, count, timestep, multiplier):
    from comfy.ldm.lightricks.model import get_timestep_embedding

    t = torch.tensor([[float(timestep) * multiplier]], dtype=torch.float32)
    emb = get_timestep_embedding(
        t.flatten(), 256, flip_sin_to_cos=True,
        downscale_freq_shift=0.0, scale=1.0,
    ).to(device="cpu", dtype=torch.float32).reshape(1, 256)

    h = _cpu_linear(reader, f"{prefix}.emb.timestep_embedder.linear_1.weight", emb)
    h = _cpu_silu(h)
    h = _cpu_linear(reader, f"{prefix}.emb.timestep_embedder.linear_2.weight", h)
    h = _cpu_silu(h)
    out = _cpu_linear(reader, f"{prefix}.linear.weight", h)
    return out.reshape(1, 1, count, width)


def run_b52(checkpoint, block_index, timestep):
    if not torch.cuda.is_available():
        raise RuntimeError("B5.2 requires CUDA for the production-path comparison; CPU-only fallback is disabled")
    if not 0 <= int(block_index) < 48:
        raise ValueError("Block index must be in the checkpoint range 0..47")
    if not 0.0 <= float(timestep) <= 1.0:
        raise ValueError("Timestep must be normalized to [0,1]")

    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    weights = GGUFBlockWeights(reader, int(block_index))
    started = time.perf_counter()
    results = []
    failures = []

    for label, prefix, width, count, multiplier in BRANCHES:
        # CPU reference reads/dequantizes each dense tensor independently.
        reference = _reference_branch(reader, prefix, width, count, timestep, multiplier)
        # Actual path is the same checkpoint-driven CUDA helper used by B5.1.
        t_cuda = torch.tensor([[float(timestep)]], device="cuda", dtype=torch.float32)
        actual = _adaln(weights, prefix, t_cuda, width, count, multiplier).detach().cpu()
        if actual.shape != reference.shape:
            raise RuntimeError(f"{label}: output shape mismatch {tuple(actual.shape)} vs {tuple(reference.shape)}")
        delta = (actual.float() - reference.float()).abs()
        max_abs = float(delta.max().item())
        denom = reference.float().abs().clamp_min(1e-6)
        max_rel = float((delta / denom).max().item())
        # BF16 source weights execute as FP16 on sm75; allow the measured
        # accumulation/rounding difference, but reject broad numerical drift.
        passed = bool(torch.allclose(actual.float(), reference.float(), rtol=2e-2, atol=2e-2))
        if not passed:
            failures.append(label)
        results.append((label, prefix, tuple(actual.shape), max_abs, max_rel, passed))
        del reference, actual, t_cuda, delta, denom
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000.0
    lines = [
        "TEST B5.2 | independent CPU reference for checkpoint timestep/AdaLN",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"BLOCK CONFIG: block={int(block_index)} | transformer blocks=48",
        f"TIMESTEP: {float(timestep):.6g} normalized | branch multipliers: timestep=1000, gate=1",
        "REFERENCE: independent CPU GGUF dense-payload decode + NumPy matrix multiply + CPU SiLU",
        "CUDA PATH: production B5.1 checkpoint projection helper + CUDA SiLU",
        "COMPARISON: rtol=0.02, atol=0.02",
    ]
    for label, prefix, shape, max_abs, max_rel, passed in results:
        lines.append(
            f"{label}: {prefix} | output={shape} | max_abs={max_abs:.9g} "
            f"| max_rel={max_rel:.9g} | {'PASS' if passed else 'FAIL'}"
        )
    lines.extend([
        f"BRANCHES: {len(results)}/6 | passed={sum(int(r[-1]) for r in results)}",
        f"TOTAL B5.2 TIME: {elapsed:.3f} ms",
        f"RESULT: {'PASS' if not failures else 'FAIL'}",
        "SCOPE: six timestep/AdaLN branches only; patchify, attention, FFNs and full AV block are not numerically validated by B5.2.",
    ])
    report = "\n".join(lines)
    print(f"[LTX-2 BETA B5.2] branches={len(results)} | passed={len(results)-len(failures)} | total={elapsed:.1f}ms")
    del weights, reader
    torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(report)
    return report


class LTX2AdaLNReferenceProbe:
    @classmethod
    def INPUT_TYPES(cls):
        from .dense_probe import _gguf_file_choices
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {"required": {
            "checkpoint": (choices,),
            "block_index": ("INT", {"default": 10, "min": 0, "max": 47}),
            "timestep": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, checkpoint, block_index, timestep):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B5.2 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b52(checkpoint, block_index, timestep)
        return {"ui": {"text": [report]}, "result": (report,)}
