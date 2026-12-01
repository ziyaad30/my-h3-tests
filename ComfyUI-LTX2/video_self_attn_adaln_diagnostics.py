"""Test 029: real video self-attention AdaLN input and gated residual."""
from __future__ import annotations

import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import _read_gguf_float_vector
from .video_adaln_timestep_diagnostics import (
    _find_tensor, _read_matrix, _numpy_timestep_embedding,
    _numpy_linear, _numpy_silu,
)


def _real_video_self_attn_adaln_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 029 requires CUDA; CPU fallback is disabled.")

    suffixes = {
        "TIME1_WEIGHT": "adaln_single.emb.timestep_embedder.linear_1.weight",
        "TIME1_BIAS": "adaln_single.emb.timestep_embedder.linear_1.bias",
        "TIME2_WEIGHT": "adaln_single.emb.timestep_embedder.linear_2.weight",
        "TIME2_BIAS": "adaln_single.emb.timestep_embedder.linear_2.bias",
        "ADALN_WEIGHT": "adaln_single.linear.weight",
        "ADALN_BIAS": "adaln_single.linear.bias",
        "TABLE": "transformer_blocks.10.scale_shift_table",
    }
    names = {key: _find_tensor(reader, suffix) for key, suffix in suffixes.items()}
    shapes = {
        "TIME1_WEIGHT": (256, 4096), "TIME1_BIAS": (4096,),
        "TIME2_WEIGHT": (4096, 4096), "TIME2_BIAS": (4096,),
        "ADALN_WEIGHT": (4096, 24576), "ADALN_BIAS": (24576,),
        "TABLE": (4096, 6),
    }
    arrays, types = {}, {}
    for key, name in names.items():
        arrays[key], types[key] = _read_matrix(reader, name, shapes[key])
    table = arrays["TABLE"].T.copy()

    # Three deterministic timestep values, one per synthetic video token.
    timesteps = np.array([0.125, 0.5, 0.875], dtype=np.float32) * np.float32(1000.0)
    embedding_cpu = _numpy_timestep_embedding(timesteps)
    h1_cpu = _numpy_silu(_numpy_linear(
        embedding_cpu, arrays["TIME1_WEIGHT"], arrays["TIME1_BIAS"]))
    h2_cpu = _numpy_silu(_numpy_linear(
        h1_cpu, arrays["TIME2_WEIGHT"], arrays["TIME2_BIAS"]))
    modulation_cpu = _numpy_linear(
        h2_cpu, arrays["ADALN_WEIGHT"], arrays["ADALN_BIAS"]
    ).reshape(3, 6, 4096)
    ada_cpu = table[None, :, :] + modulation_cpu
    shift_cpu, scale_cpu, gate_cpu = (ada_cpu[:, i, :] for i in (0, 1, 2))

    indices = np.arange(4096, dtype=np.float32)
    hidden_cpu = np.stack([
        np.sin(indices * np.float32(0.008 + i * 0.001))
        + np.cos(indices * np.float32(0.003 + i * 0.0007))
        for i in range(3)
    ]).astype(np.float32, copy=False) * np.float32(0.2)
    # Deterministic stand-in for the self-attention output: this test isolates
    # AdaLN modulation application and the learned residual gate, not attention.
    attention_cpu = np.stack([
        np.cos(indices * np.float32(0.005 + i * 0.0009))
        - np.sin(indices * np.float32(0.002 + i * 0.0005))
        for i in range(3)
    ]).astype(np.float32, copy=False) * np.float32(0.03)

    mean_square = np.mean(hidden_cpu * hidden_cpu, axis=-1, keepdims=True)
    norm_cpu = hidden_cpu / np.sqrt(mean_square + np.float32(1e-6))
    modulated_cpu = norm_cpu * (np.float32(1.0) + scale_cpu) + shift_cpu
    result_cpu = hidden_cpu + attention_cpu * gate_cpu

    device = torch.device("cuda")
    gpu = {
        key: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for key, value in arrays.items() if key != "TABLE"
    }
    table_gpu = torch.from_numpy(table.copy()).to(device=device)
    hidden_gpu = torch.from_numpy(hidden_cpu.copy()).to(device=device)
    attention_gpu = torch.from_numpy(attention_cpu.copy()).to(device=device)
    time_gpu = torch.from_numpy(timesteps.copy()).to(device=device)
    half = 128
    exponent = -np.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / float(half)
    freq = torch.exp(exponent)
    angles = time_gpu[:, None] * freq[None, :]
    sc = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    embedding_gpu = torch.cat((sc[:, half:], sc[:, :half]), dim=-1)
    h1_gpu = torch.nn.functional.silu(embedding_gpu @ gpu["TIME1_WEIGHT"] + gpu["TIME1_BIAS"])
    h2_gpu = torch.nn.functional.silu(h1_gpu @ gpu["TIME2_WEIGHT"] + gpu["TIME2_BIAS"])
    modulation_gpu = (h2_gpu @ gpu["ADALN_WEIGHT"] + gpu["ADALN_BIAS"]).reshape(3, 6, 4096)
    ada_gpu = table_gpu[None, :, :] + modulation_gpu
    shift_gpu, scale_gpu, gate_gpu = (ada_gpu[:, i, :] for i in (0, 1, 2))
    norm_gpu = torch.nn.functional.rms_norm(hidden_gpu, (4096,), eps=1e-6)
    modulated_gpu = norm_gpu * (1.0 + scale_gpu) + shift_gpu
    result_gpu = hidden_gpu + attention_gpu * gate_gpu

    comparisons = [
        ("SELF-ATTENTION SHIFT", shift_gpu, shift_cpu),
        ("SELF-ATTENTION SCALE", scale_gpu, scale_cpu),
        ("SELF-ATTENTION GATE", gate_gpu, gate_cpu),
        ("SELF-ATTENTION RMSNORM", norm_gpu, norm_cpu),
        ("MODULATED SELF-ATTENTION INPUT", modulated_gpu, modulated_cpu),
        ("GATED SELF-ATTENTION RESIDUAL", result_gpu, result_cpu),
    ]
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 029 | real video self-attention AdaLN input + gated residual",
        "BLOCK: 10 | VIDEO WIDTH: 4096 | TOKENS: 3",
        "TABLE GROUPS: 0=self-attention shift, 1=self-attention scale, 2=self-attention residual gate",
        "TIMESTEPS: synthetic [0.125, 0.5, 0.875] x 1000",
        "RMSNORM: unweighted full-width, epsilon 1e-6",
        "NOTE: attention output is synthetic; attention projections/RoPE are Test 024.",
        "",
    ]
    for key in ("TIME1_WEIGHT", "TIME2_WEIGHT", "ADALN_WEIGHT", "TABLE"):
        lines.append(f"{key}: {names[key]} | {types[key]} | GGUF shape {list(arrays[key].shape)}")
    failures = []
    for label, actual, expected in comparisons:
        actual_np = actual.detach().cpu().numpy() if isinstance(actual, torch.Tensor) else actual
        difference = float(np.max(np.abs(actual_np - expected)))
        passed = bool(np.allclose(actual_np, expected, rtol=1e-4, atol=1e-4))
        lines.extend([
            f"{label} MAX ABS DIFFERENCE (GPU vs CPU): {difference:.9g}",
            f"{label} COMPARISON: {'PASS' if passed else 'FAIL'}",
        ])
        if not passed:
            failures.append(label)
    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  Uses the actual checkpoint timestep MLP, AdaLN projection and block 10 table.",
        "  Validates self-attention shift/scale application and group-2 gated residual",
        "  against an independent NumPy reference. The attention output is deterministic",
        "  synthetic data; actual self-attention projections, Q/K RMSNorm, RoPE and",
        "  attention are validated separately by Test 024. This is not a full block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoSelfAttentionAdalnCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_self_attention_adaln_check",)
    FUNCTION = "check_real_video_self_attention_adaln"
    CATEGORY = "LTX-2/Diagnostics"

    def check_real_video_self_attention_adaln(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_self_attn_adaln_report(reader)
        print("[LTX-2 TEST 029] real video self-attention AdaLN + gated residual passed")
        return {"ui": {"text": [report]}, "result": (report,)}
