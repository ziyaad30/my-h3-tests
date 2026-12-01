"""Test 028: real video AdaLN-single timestep embedding network."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import _read_gguf_float_vector


def _find_tensor(reader, suffix):
    matches = [
        item[0] for item in reader.tensors
        if item[0] == suffix or item[0].endswith("." + suffix)
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Expected exactly one GGUF tensor matching {suffix!r}; found {matches}."
        )
    return matches[0]


def _read_matrix(reader, name, expected_shape):
    values, kind = _read_gguf_float_vector(reader, name)
    if values.shape != expected_shape:
        raise ValueError(
            f"{name} expected GGUF-order shape {expected_shape}, got {values.shape}."
        )
    return values.astype(np.float32, copy=False), kind


def _numpy_linear(x, weight, bias):
    # GGUF matrix dimensions are [input, output]; PyTorch Linear stores
    # [output, input]. The GGUF array is therefore used without reshaping.
    result = x @ weight
    if bias is not None:
        result = result + bias[None, :]
    return result.astype(np.float32, copy=False)


def _numpy_silu(x):
    return x / (np.float32(1.0) + np.exp(-x))


def _numpy_timestep_embedding(timesteps):
    # LTX-2 Timesteps(num_channels=256, flip_sin_to_cos=True,
    # downscale_freq_shift=0, max_period=10000).
    half_dim = 128
    exponent = -math.log(10000.0) * np.arange(half_dim, dtype=np.float32) / np.float32(half_dim)
    frequencies = np.exp(exponent).astype(np.float32, copy=False)
    angles = timesteps[:, None].astype(np.float32) * frequencies[None, :]
    sin_cos = np.concatenate((np.sin(angles), np.cos(angles)), axis=-1)
    return np.concatenate((sin_cos[:, half_dim:], sin_cos[:, :half_dim]), axis=-1)


def _real_video_adaln_timestep_report(reader):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 028 requires CUDA; CPU fallback is disabled.")

    # Official LTX-2 AdaLayerNormSingle:
    # Timesteps(256) -> timestep_embedder.linear_1 -> SiLU ->
    # linear_2 -> SiLU -> adaln_single.linear (6 * 4096).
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

    # Expected GGUF dimension order is [input, output].
    expected = {
        "TIME1_WEIGHT": (256, 4096),
        "TIME1_BIAS": (4096,),
        "TIME2_WEIGHT": (4096, 4096),
        "TIME2_BIAS": (4096,),
        "ADALN_WEIGHT": (4096, 24576),
        "ADALN_BIAS": (24576,),
        "TABLE": (4096, 6),
    }
    arrays, types = {}, {}
    for key, name in names.items():
        arrays[key], types[key] = _read_matrix(reader, name, expected[key])

    table = arrays["TABLE"].T.copy()
    device = torch.device("cuda")
    gpu = {
        key: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for key, value in arrays.items()
        if key != "TABLE"
    }
    table_gpu = torch.from_numpy(table.copy()).to(device=device, dtype=torch.float32)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 028 | real LTX-2 video AdaLN-single timestep embedding network",
        "VIDEO HIDDEN WIDTH: 4096",
        "TIMESTEP EMBEDDING WIDTH: 256",
        "TIMESTEP SCALE MULTIPLIER: 1000 (LTX-2 reference default)",
        "TIMESTEP EMBEDDING: sinusoidal 256D, cos then sin, max_period=10000",
        "NETWORK: linear_1 -> SiLU -> linear_2 -> SiLU -> AdaLN linear",
        "OUTPUT: 6 x 4096 modulation values",
        "",
    ]
    for key in (
        "TIME1_WEIGHT", "TIME1_BIAS", "TIME2_WEIGHT", "TIME2_BIAS",
        "ADALN_WEIGHT", "ADALN_BIAS", "TABLE",
    ):
        lines.append(f"{key}: {names[key]} | {types[key]} | GGUF shape {list(arrays[key].shape)}")
    lines.append("")

    # One timestep per batch item, broadcast over the tested token sequence.
    # Values are deterministic test inputs, not a claim about a sampler schedule.
    timestep_values = np.array([0.125, 0.5, 0.875], dtype=np.float32)
    timestep_scaled = timestep_values * np.float32(1000.0)
    sinusoidal_cpu = _numpy_timestep_embedding(timestep_scaled)
    time1_cpu = _numpy_linear(sinusoidal_cpu, arrays["TIME1_WEIGHT"], arrays["TIME1_BIAS"])
    time1_act_cpu = _numpy_silu(time1_cpu)
    time2_cpu = _numpy_linear(time1_act_cpu, arrays["TIME2_WEIGHT"], arrays["TIME2_BIAS"])
    embedded_cpu = _numpy_silu(time2_cpu)
    modulation_cpu = _numpy_linear(embedded_cpu, arrays["ADALN_WEIGHT"], arrays["ADALN_BIAS"])
    modulation_cpu = modulation_cpu.reshape(3, 6, 4096)
    ada_cpu = table[None, :, :] + modulation_cpu

    timesteps_gpu = torch.from_numpy(timestep_scaled.copy()).to(device=device)
    half_dim = 128
    exponent_gpu = (
        -math.log(10000.0)
        * torch.arange(half_dim, device=device, dtype=torch.float32)
        / float(half_dim)
    )
    frequencies_gpu = torch.exp(exponent_gpu)
    angles_gpu = timesteps_gpu[:, None] * frequencies_gpu[None, :]
    sin_cos_gpu = torch.cat((torch.sin(angles_gpu), torch.cos(angles_gpu)), dim=-1)
    sinusoidal_gpu = torch.cat((sin_cos_gpu[:, half_dim:], sin_cos_gpu[:, :half_dim]), dim=-1)
    time1_gpu = sinusoidal_gpu @ gpu["TIME1_WEIGHT"] + gpu["TIME1_BIAS"]
    time1_act_gpu = torch.nn.functional.silu(time1_gpu)
    time2_gpu = time1_act_gpu @ gpu["TIME2_WEIGHT"] + gpu["TIME2_BIAS"]
    embedded_gpu = torch.nn.functional.silu(time2_gpu)
    modulation_gpu = (
        embedded_gpu @ gpu["ADALN_WEIGHT"] + gpu["ADALN_BIAS"]
    ).reshape(3, 6, 4096)
    ada_gpu = table_gpu[None, :, :] + modulation_gpu

    comparisons = [
        ("SINUSOIDAL TIMESTEP EMBEDDING", sinusoidal_gpu, sinusoidal_cpu),
        ("TIMESTEP LINEAR 1", time1_gpu, time1_cpu),
        ("TIMESTEP LINEAR 1 SILU", time1_act_gpu, time1_act_cpu),
        ("TIMESTEP LINEAR 2", time2_gpu, time2_cpu),
        ("OUTER ADALN SILU", embedded_gpu, embedded_cpu),
        ("ADALN LINEAR OUTPUT", modulation_gpu, modulation_cpu),
        ("TABLE + TIMESTEP MODULATION", ada_gpu, ada_cpu),
    ]
    failures = []
    for label, actual, reference in comparisons:
        actual_np = actual.detach().cpu().numpy() if isinstance(actual, torch.Tensor) else actual
        max_abs = float(np.max(np.abs(actual_np - reference)))
        passed = bool(np.allclose(actual_np, reference, rtol=1e-4, atol=1e-4))
        lines.extend([
            f"{label} MAX ABS DIFFERENCE (GPU vs CPU): {max_abs:.9g}",
            f"{label} COMPARISON: {'PASS' if passed else 'FAIL'}",
        ])
        if not passed:
            failures.append(label)
    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  Uses the actual checkpoint video adaln_single timestep MLP weights,",
        "  biases and final AdaLN projection, plus transformer block 10's actual",
        "  scale_shift_table. The sinusoidal timestep values are deterministic",
        "  synthetic inputs scaled by the official LTX-2 default multiplier 1000.",
        "  CPU reference independently evaluates sinusoidal embedding, both",
        "  timestep MLP layers, both SiLU activations, final AdaLN projection,",
        "  and table addition with NumPy.",
        "  This validates production video AdaLN modulation generation, but not",
        "  sampler-specific timestep construction or a complete transformer block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoAdalnTimestepCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_adaln_timestep_check",)
    FUNCTION = "check_real_video_adaln_timestep"
    CATEGORY = "LTX-2/Diagnostics"

    def check_real_video_adaln_timestep(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_adaln_timestep_report(reader)
        print("[LTX-2 TEST 028] real video AdaLN timestep network passed")
        return {"ui": {"text": [report]}, "result": (report,)}
