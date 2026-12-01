"""Test 030: integrated real video self-attention AdaLN, attention and gated residual."""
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
    _ltx2_rms_norm_numpy,
    _ltx2_video_rope_numpy,
    _ltx2_video_rope_torch,
)
from .attention_diagnostics import (
    _attention_numpy,
    _attention_torch,
    _resolve_to_out_tensor,
)
from .video_adaln_timestep_diagnostics import (
    _find_tensor,
    _read_matrix,
    _numpy_timestep_embedding,
    _numpy_linear,
    _numpy_silu,
)


def _real_video_self_attention_complete_report(reader, sample_type):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 030 requires CUDA; CPU fallback is disabled.")
    if sample_type not in ("Q3_K", "Q5_K"):
        raise ValueError(f"Unsupported quantization type: {sample_type}")

    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.attn1"
    weight_names = {key: prefix + f".to_{key.lower()}.weight" for key in ("Q", "K", "V")}
    bias_names = {key: prefix + f".to_{key.lower()}.bias" for key in ("Q", "K", "V")}
    out_weight, out_bias = _resolve_to_out_tensor(reader, prefix)
    weight_names["OUT"], bias_names["OUT"] = out_weight, out_bias
    norm_names = {"Q": prefix + ".q_norm.weight", "K": prefix + ".k_norm.weight"}

    decoder_map = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    layers, quant_types = {}, {}
    for key, name in weight_names.items():
        layer = LTX2KQuantLinear.from_gguf(reader, name)
        if (layer.in_features, layer.out_features) != (4096, 4096):
            raise ValueError(f"{name} must be 4096x4096; got {layer.in_features}x{layer.out_features}.")
        layers[key], quant_types[key] = layer, layer.quant_type
        if layer.quant_type not in decoder_map:
            raise ValueError(f"{name} uses unsupported quantization {layer.quant_type}; Test 030 supports Q3_K/Q5_K.")
    if quant_types["Q"] != sample_type:
        raise ValueError(f"Selected {sample_type}, but block {block_id} Q projection is {quant_types['Q']}.")

    biases, bias_types = {}, {}
    for key, name in bias_names.items():
        biases[key], bias_types[key] = _read_gguf_float_vector(reader, name)
        if biases[key].shape != (4096,):
            raise ValueError(f"{name} expected [4096], got {biases[key].shape}.")
    norms, norm_types = {}, {}
    for key, name in norm_names.items():
        norms[key], norm_types[key] = _read_gguf_float_vector(reader, name)
        if norms[key].shape != (4096,):
            raise ValueError(f"{name} expected [4096], got {norms[key].shape}.")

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

    device = layers["Q"].packed_weights.device
    bias_gpu = {k: torch.from_numpy(v.copy()).to(device=device) for k, v in biases.items()}
    norm_gpu = {k: torch.from_numpy(v.copy()).to(device=device) for k, v in norms.items()}
    ada_gpu = {
        k: torch.from_numpy(v.copy()).to(device=device)
        for k, v in ada_arrays.items() if k != "TABLE"
    }
    table_gpu = torch.from_numpy(table_cpu.copy()).to(device=device)
    heads, head_dim = 32, 128
    timestep = np.float32(0.5 * 1000.0)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 030 | integrated real video self-attention AdaLN + attention + gated residual",
        f"QUANTIZATION: {sample_type} | BLOCK: {block_id}",
        "VIDEO WIDTH: 4096 | HEADS: 32 x 128",
        "TIMESTEP: 0.5 x 1000, shared across all tokens in each sample",
        "ORDER: timestep AdaLN -> RMSNorm -> shift/scale -> Q/K/V -> Q/K RMSNorm + RoPE",
        "       -> bidirectional attention -> output projection -> group-2 gate -> residual",
        "ROPE POSITIONS: deterministic synthetic [t,y,x] ranges",
        "",
    ]
    for key in ("Q", "K", "V", "OUT"):
        lines.extend([
            f"{key} WEIGHT: {weight_names[key]} | {quant_types[key]}",
            f"{key} BIAS: {bias_names[key]} | {bias_types[key]}",
        ])
    for key in ("Q", "K"):
        lines.append(f"{key} NORM: {norm_names[key]} | {norm_types[key]}")
    for key in ("TIME1_WEIGHT", "TIME2_WEIGHT", "ADALN_WEIGHT", "TABLE"):
        lines.append(f"{key}: {ada_names[key]} | {ada_types[key]}")
    lines.append("")

    failures = []
    for token_count in (1, 4):
        idx = np.arange(4096, dtype=np.float32)
        hidden_cpu = np.stack([
            np.sin(idx * np.float32(0.013 + i * 0.001))
            + np.cos(idx * np.float32(0.007 + i * 0.0007))
            for i in range(token_count)
        ]).astype(np.float32, copy=False) * np.float32(0.2)
        positions = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        # Independent CPU timestep network; one timestep embedding is broadcast
        # to all video tokens, matching the per-sample timestep conditioning.
        ts_cpu = np.array([timestep], dtype=np.float32)
        emb_cpu = _numpy_timestep_embedding(ts_cpu)
        h1_cpu = _numpy_silu(_numpy_linear(emb_cpu, ada_arrays["TIME1_WEIGHT"], ada_arrays["TIME1_BIAS"]))
        h2_cpu = _numpy_silu(_numpy_linear(h1_cpu, ada_arrays["TIME2_WEIGHT"], ada_arrays["TIME2_BIAS"]))
        mod_cpu = _numpy_linear(h2_cpu, ada_arrays["ADALN_WEIGHT"], ada_arrays["ADALN_BIAS"]).reshape(1, 6, 4096)
        table_plus_cpu = table_cpu[None, :, :] + mod_cpu
        shift_cpu, scale_cpu, gate_cpu = (table_plus_cpu[:, i, :] for i in (0, 1, 2))

        mean_square = np.mean(hidden_cpu * hidden_cpu, axis=-1, keepdims=True)
        norm_input_cpu = hidden_cpu / np.sqrt(mean_square + np.float32(1e-6))
        modulated_cpu = norm_input_cpu * (np.float32(1.0) + scale_cpu) + shift_cpu

        projected_cpu = {
            key: _ltx2_numpy_checkpoint_projection(
                reader, weight_names[key], layers[key], decoder_map[quant_types[key]],
                modulated_cpu, biases[key]
            )
            for key in ("Q", "K", "V")
        }
        qn_cpu = _ltx2_rms_norm_numpy(projected_cpu["Q"], norms["Q"])[None, ...]
        kn_cpu = _ltx2_rms_norm_numpy(projected_cpu["K"], norms["K"])[None, ...]
        q_cpu = _ltx2_video_rope_numpy(qn_cpu, positions)
        k_cpu = _ltx2_video_rope_numpy(kn_cpu, positions)
        v_cpu = projected_cpu["V"][None, ...]
        scores_cpu, probs_cpu, attended_cpu = _attention_numpy(q_cpu, k_cpu, v_cpu, heads, head_dim)
        output_cpu = _ltx2_numpy_checkpoint_projection(
            reader, weight_names["OUT"], layers["OUT"], decoder_map[quant_types["OUT"]],
            attended_cpu.squeeze(0), biases["OUT"]
        )
        residual_cpu = hidden_cpu + output_cpu * gate_cpu

        hidden_gpu = torch.from_numpy(hidden_cpu.copy()).to(device=device)
        pos_gpu = torch.from_numpy(positions.copy()).to(device=device)
        timestep_gpu = torch.tensor([float(timestep)], device=device, dtype=torch.float32)
        half = 128
        exponent = -np.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / float(half)
        frequencies = torch.exp(exponent)
        angles = timestep_gpu[:, None] * frequencies[None, :]
        sin_cos = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        emb_gpu = torch.cat((sin_cos[:, half:], sin_cos[:, :half]), dim=-1)
        th1 = torch.nn.functional.silu(emb_gpu @ ada_gpu["TIME1_WEIGHT"] + ada_gpu["TIME1_BIAS"])
        th2 = torch.nn.functional.silu(th1 @ ada_gpu["TIME2_WEIGHT"] + ada_gpu["TIME2_BIAS"])
        modulation_gpu = (th2 @ ada_gpu["ADALN_WEIGHT"] + ada_gpu["ADALN_BIAS"]).reshape(1, 6, 4096)
        table_plus_gpu = table_gpu[None, :, :] + modulation_gpu
        shift_gpu, scale_gpu, gate_gpu = (table_plus_gpu[:, i, :] for i in (0, 1, 2))
        norm_input_gpu = torch.nn.functional.rms_norm(hidden_gpu, (4096,), eps=1e-6)
        modulated_gpu = norm_input_gpu * (1.0 + scale_gpu) + shift_gpu

        projected_gpu = {
            key: layers[key](modulated_gpu, bias=bias_gpu[key])
            for key in ("Q", "K", "V")
        }
        qn_gpu = torch.nn.functional.rms_norm(projected_gpu["Q"], (4096,), weight=norm_gpu["Q"], eps=1e-6).unsqueeze(0)
        kn_gpu = torch.nn.functional.rms_norm(projected_gpu["K"], (4096,), weight=norm_gpu["K"], eps=1e-6).unsqueeze(0)
        q_gpu = _ltx2_video_rope_torch(qn_gpu, pos_gpu)
        k_gpu = _ltx2_video_rope_torch(kn_gpu, pos_gpu)
        v_gpu = projected_gpu["V"].unsqueeze(0)
        scores_gpu, probs_gpu, attended_gpu = _attention_torch(q_gpu, k_gpu, v_gpu, heads, head_dim)
        output_gpu = layers["OUT"](attended_gpu.squeeze(0), bias=bias_gpu["OUT"])
        residual_gpu = hidden_gpu + output_gpu * gate_gpu

        comparisons = [
            ("ADALN MODULATION", modulation_gpu, mod_cpu),
            ("MODULATED SELF-ATTENTION INPUT", modulated_gpu, modulated_cpu),
            ("Q PROJECTION", projected_gpu["Q"], projected_cpu["Q"]),
            ("K PROJECTION", projected_gpu["K"], projected_cpu["K"]),
            ("V PROJECTION", projected_gpu["V"], projected_cpu["V"]),
            ("Q RMSNORM + ROPE", q_gpu, q_cpu),
            ("K RMSNORM + ROPE", k_gpu, k_cpu),
            ("ATTENTION SCORES", scores_gpu, scores_cpu),
            ("SOFTMAX PROBABILITIES", probs_gpu, probs_cpu),
            ("ATTENTION VALUE OUTPUT", attended_gpu, attended_cpu),
            ("OUTPUT PROJECTION", output_gpu, output_cpu),
            ("GATED RESIDUAL OUTPUT", residual_gpu, residual_cpu),
        ]
        lines.append(f"TOKEN COUNT: {token_count}")
        lines.append("PROJECTION KERNELS: " + ", ".join(f"{k}={layers[k].last_kernel}" for k in ("Q", "K", "V", "OUT")))
        for label, actual, expected in comparisons:
            actual_np = actual.detach().cpu().numpy() if isinstance(actual, torch.Tensor) else actual
            difference = float(np.max(np.abs(actual_np - expected)))
            passed = bool(np.allclose(actual_np, expected, rtol=1e-4, atol=1e-4))
            lines.extend([
                f"{label} MAX ABS DIFFERENCE (GPU vs CPU): {difference:.9g}",
                f"{label} COMPARISON: {'PASS' if passed else 'FAIL'}",
            ])
            if not passed:
                failures.append(f"{token_count} tokens: {label}")
        lines.append("COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4")
        lines.append("TOKEN RESULT: " + ("PASS" if not any(x.startswith(f"{token_count} tokens:") for x in failures) else "FAIL"))
        lines.append("")

    lines.extend([
        "VALIDATION SCOPE:",
        "  Executes the selected checkpoint's actual timestep MLP, AdaLN projection,",
        "  block scale_shift_table, video Q/K/V/output projections and biases, Q/K",
        "  RMSNorm, split 3-axis RoPE, bidirectional attention, output projection,",
        "  and learned group-2 gated residual. One timestep embedding is shared across",
        "  all tokens. The independent CPU reference uses NumPy plus gguf-py decoding.",
        "  Inputs and RoPE positions are deterministic synthetic values. This validates",
        "  the integrated video self-attention residual sublayer, not text cross-attention,",
        "  audio/AV exchange, FFN, patchification, or a complete transformer block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoSelfAttentionCompleteCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_self_attention_complete_check",)
    FUNCTION = "check_real_video_self_attention_complete"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_video_self_attention_complete(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_self_attention_complete_report(reader, sample_type)
        print(f"[LTX-2 TEST 030] {sample_type} integrated video self-attention residual passed")
        return {"ui": {"text": [report]}, "result": (report,)}
