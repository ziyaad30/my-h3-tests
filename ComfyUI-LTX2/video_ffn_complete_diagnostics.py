"""Test 031: integrated real video FFN timestep AdaLN, FFN and gated residual."""
from __future__ import annotations

import os

import numpy as np
import torch
from gguf.quants import Q3_K, Q5_K

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import (
    LTX2KQuantLinear,
    _read_gguf_float_vector,
    _ltx2_numpy_checkpoint_projection,
)
from .video_ffn_adaln_diagnostics import _ffn_numpy_gelu_tanh
from .video_adaln_timestep_diagnostics import (
    _find_tensor,
    _read_matrix,
    _numpy_timestep_embedding,
    _numpy_linear,
    _numpy_silu,
)


def _real_video_ffn_complete_report(reader, sample_type):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 031 requires CUDA; CPU fallback is disabled.")
    decoder_map = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    if sample_type not in decoder_map:
        raise ValueError(f"Unsupported quantization type: {sample_type}")

    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.ff"
    weight_names = {
        "IN": prefix + ".net.0.proj.weight",
        "OUT": prefix + ".net.2.weight",
    }
    bias_names = {
        "IN": prefix + ".net.0.proj.bias",
        "OUT": prefix + ".net.2.bias",
    }
    expected_dims = {"IN": (4096, 16384), "OUT": (16384, 4096)}
    layers, quant_types = {}, {}
    for key, name in weight_names.items():
        layer = LTX2KQuantLinear.from_gguf(reader, name)
        actual = (layer.in_features, layer.out_features)
        if actual != expected_dims[key]:
            raise ValueError(f"{name} expected input/output {expected_dims[key]}, got {actual}.")
        if layer.quant_type not in decoder_map:
            raise ValueError(f"{name} uses unsupported quantization {layer.quant_type}.")
        if layer.quant_type != sample_type:
            raise ValueError(f"Selected {sample_type}, but {name} is {layer.quant_type}.")
        layers[key], quant_types[key] = layer, layer.quant_type

    biases, bias_types = {}, {}
    for key, name in bias_names.items():
        biases[key], bias_types[key] = _read_gguf_float_vector(reader, name)
        expected = (16384,) if key == "IN" else (4096,)
        if biases[key].shape != expected:
            raise ValueError(f"{name} expected {expected}, got {biases[key].shape}.")

    ada_suffixes = {
        "TIME1_WEIGHT": "adaln_single.emb.timestep_embedder.linear_1.weight",
        "TIME1_BIAS": "adaln_single.emb.timestep_embedder.linear_1.bias",
        "TIME2_WEIGHT": "adaln_single.emb.timestep_embedder.linear_2.weight",
        "TIME2_BIAS": "adaln_single.emb.timestep_embedder.linear_2.bias",
        "ADALN_WEIGHT": "adaln_single.linear.weight",
        "ADALN_BIAS": "adaln_single.linear.bias",
        "TABLE": f"transformer_blocks.{block_id}.scale_shift_table",
    }
    ada_names = {key: _find_tensor(reader, suffix) for key, suffix in ada_suffixes.items()}
    ada_shapes = {
        "TIME1_WEIGHT": (256, 4096), "TIME1_BIAS": (4096,),
        "TIME2_WEIGHT": (4096, 4096), "TIME2_BIAS": (4096,),
        "ADALN_WEIGHT": (4096, 24576), "ADALN_BIAS": (24576,),
        "TABLE": (4096, 6),
    }
    ada_arrays, ada_types = {}, {}
    for key, name in ada_names.items():
        ada_arrays[key], ada_types[key] = _read_matrix(reader, name, ada_shapes[key])
    table_cpu = ada_arrays["TABLE"].T.copy()

    device = layers["IN"].packed_weights.device
    bias_gpu = {
        key: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for key, value in biases.items()
    }
    ada_gpu = {
        key: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for key, value in ada_arrays.items() if key != "TABLE"
    }
    table_gpu = torch.from_numpy(table_cpu.copy()).to(device=device, dtype=torch.float32)
    timestep = np.float32(500.0)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 031 | integrated real video FFN timestep AdaLN + FFN + gated residual",
        f"QUANTIZATION: {sample_type} | BLOCK: {block_id}",
        "VIDEO FFN WIDTHS: 4096 -> 16384 -> 4096",
        "TIMESTEP: 0.5 x 1000, shared across all tokens in each sample",
        "ORDER: timestep AdaLN -> FFN RMSNorm -> shift/scale -> input projection",
        "       -> GELU(tanh) -> output projection -> group-5 gate -> residual",
        "FFN TABLE GROUPS: 3=shift, 4=scale, 5=residual gate",
        "",
    ]
    for key in ("IN", "OUT"):
        lines.extend([
            f"{key} WEIGHT: {weight_names[key]} | {quant_types[key]}",
            f"{key} BIAS: {bias_names[key]} | {bias_types[key]}",
        ])
    for key in ("TIME1_WEIGHT", "TIME2_WEIGHT", "ADALN_WEIGHT", "TABLE"):
        lines.append(f"{key}: {ada_names[key]} | {ada_types[key]}")
    lines.append("")

    failures = []
    for token_count in (1, 4):
        idx = np.arange(4096, dtype=np.float32)
        hidden_cpu = np.stack([
            np.sin(idx * np.float32(0.009 + i * 0.001))
            + np.cos(idx * np.float32(0.004 + i * 0.0006))
            for i in range(token_count)
        ]).astype(np.float32, copy=False) * np.float32(0.2)

        ts_cpu = np.array([timestep], dtype=np.float32)
        emb_cpu = _numpy_timestep_embedding(ts_cpu)
        h1_cpu = _numpy_silu(_numpy_linear(
            emb_cpu, ada_arrays["TIME1_WEIGHT"], ada_arrays["TIME1_BIAS"]))
        h2_cpu = _numpy_silu(_numpy_linear(
            h1_cpu, ada_arrays["TIME2_WEIGHT"], ada_arrays["TIME2_BIAS"]))
        modulation_cpu = _numpy_linear(
            h2_cpu, ada_arrays["ADALN_WEIGHT"], ada_arrays["ADALN_BIAS"]
        ).reshape(1, 6, 4096)
        table_plus_cpu = table_cpu[None, :, :] + modulation_cpu
        shift_cpu, scale_cpu, gate_cpu = (
            table_plus_cpu[:, group, :] for group in (3, 4, 5)
        )

        mean_square = np.mean(hidden_cpu * hidden_cpu, axis=-1, keepdims=True)
        norm_cpu = hidden_cpu / np.sqrt(mean_square + np.float32(1e-6))
        modulated_cpu = norm_cpu * (np.float32(1.0) + scale_cpu) + shift_cpu
        pre_cpu = _ltx2_numpy_checkpoint_projection(
            reader, weight_names["IN"], layers["IN"],
            decoder_map[quant_types["IN"]], modulated_cpu, biases["IN"])
        activated_cpu = _ffn_numpy_gelu_tanh(pre_cpu)
        ffn_cpu = _ltx2_numpy_checkpoint_projection(
            reader, weight_names["OUT"], layers["OUT"],
            decoder_map[quant_types["OUT"]], activated_cpu, biases["OUT"])
        residual_cpu = hidden_cpu + ffn_cpu * gate_cpu

        hidden_gpu = torch.from_numpy(hidden_cpu.copy()).to(device=device)
        timestep_gpu = torch.tensor([float(timestep)], device=device, dtype=torch.float32)
        half = 128
        exponent = -np.log(10000.0) * torch.arange(
            half, device=device, dtype=torch.float32) / float(half)
        frequencies = torch.exp(exponent)
        angles = timestep_gpu[:, None] * frequencies[None, :]
        sin_cos = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        embedding_gpu = torch.cat((sin_cos[:, half:], sin_cos[:, :half]), dim=-1)
        t1 = torch.nn.functional.silu(
            embedding_gpu @ ada_gpu["TIME1_WEIGHT"] + ada_gpu["TIME1_BIAS"])
        t2 = torch.nn.functional.silu(
            t1 @ ada_gpu["TIME2_WEIGHT"] + ada_gpu["TIME2_BIAS"])
        modulation_gpu = (
            t2 @ ada_gpu["ADALN_WEIGHT"] + ada_gpu["ADALN_BIAS"]
        ).reshape(1, 6, 4096)
        table_plus_gpu = table_gpu[None, :, :] + modulation_gpu
        shift_gpu, scale_gpu, gate_gpu = (
            table_plus_gpu[:, group, :] for group in (3, 4, 5)
        )
        norm_gpu = torch.nn.functional.rms_norm(hidden_gpu, (4096,), eps=1e-6)
        modulated_gpu = norm_gpu * (1.0 + scale_gpu) + shift_gpu
        pre_gpu = layers["IN"](modulated_gpu, bias=bias_gpu["IN"])
        activated_gpu = torch.nn.functional.gelu(pre_gpu, approximate="tanh")
        ffn_gpu = layers["OUT"](activated_gpu, bias=bias_gpu["OUT"])
        residual_gpu = hidden_gpu + ffn_gpu * gate_gpu

        comparisons = [
            ("TIMESTEP ADA LN MODULATION", modulation_gpu, modulation_cpu),
            ("FFN SHIFT", shift_gpu, shift_cpu),
            ("FFN SCALE", scale_gpu, scale_cpu),
            ("FFN GATE", gate_gpu, gate_cpu),
            ("FFN RMSNORM", norm_gpu, norm_cpu),
            ("MODULATED FFN INPUT", modulated_gpu, modulated_cpu),
            ("FFN INPUT PROJECTION", pre_gpu, pre_cpu),
            ("GELU TANH", activated_gpu, activated_cpu),
            ("FFN OUTPUT PROJECTION", ffn_gpu, ffn_cpu),
            ("GATED RESIDUAL OUTPUT", residual_gpu, residual_cpu),
        ]
        lines.append(f"TOKEN COUNT: {token_count}")
        lines.append(
            f"PROJECTION KERNELS: IN={layers['IN'].last_kernel}, OUT={layers['OUT'].last_kernel}")
        for label, actual, expected in comparisons:
            actual_np = actual.detach().cpu().numpy()
            difference = float(np.max(np.abs(actual_np - expected)))
            passed = bool(np.allclose(actual_np, expected, rtol=1e-4, atol=1e-4))
            lines.extend([
                f"{label} MAX ABS DIFFERENCE (GPU vs CPU): {difference:.9g}",
                f"{label} COMPARISON: {'PASS' if passed else 'FAIL'}",
            ])
            if not passed:
                failures.append(f"{token_count} tokens: {label}")
        lines.append("COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4")
        lines.append("TOKEN RESULT: " + (
            "FAIL" if any(item.startswith(f"{token_count} tokens:") for item in failures)
            else "PASS"))
        lines.append("")

    lines.extend([
        "VALIDATION SCOPE:",
        "  Executes the checkpoint's actual timestep MLP, AdaLN projection, selected",
        "  block scale_shift_table, FFN shift/scale/gate groups 3/4/5, unweighted",
        "  full-width RMSNorm, quantized FFN input/output projections with biases,",
        "  GELU(tanh), and learned gated residual. One timestep is shared across tokens.",
        "  The independent CPU reference uses NumPy and gguf-py decoding. Inputs are",
        "  deterministic synthetic hidden states. This validates the integrated video",
        "  FFN residual sublayer, not text cross-attention, audio/AV exchange, or a full block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoFFNCompleteCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_ffn_complete_check",)
    FUNCTION = "check_real_video_ffn_complete"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_video_ffn_complete(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_ffn_complete_report(reader, sample_type)
        print(f"[LTX-2 TEST 031] {sample_type} integrated video FFN residual passed")
        return {"ui": {"text": [report]}, "result": (report,)}
