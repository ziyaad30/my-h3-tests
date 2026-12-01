"""Test 024: real LTX-2 video self-attention against an independent NumPy reference."""
from __future__ import annotations

import os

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


def _attention_weight_type(reader, tensor_name):
    matches = [item for item in reader.tensors if item[0] == tensor_name]
    if len(matches) != 1:
        raise KeyError(
            f"Expected exactly one tensor named {tensor_name!r}; found {len(matches)}."
        )
    type_names = {11: "Q3_K", 13: "Q5_K"}
    ggml_type = int(matches[0][2])
    if ggml_type not in type_names:
        raise ValueError(
            f"{tensor_name} uses GGML type {ggml_type}; Test 024 currently supports "
            "Q3_K and Q5_K projection matrices only."
        )
    return type_names[ggml_type]


def _resolve_to_out_tensor(reader, prefix):
    # ComfyUI defines to_out as Sequential(Linear, Dropout), which normally
    # serializes the Linear parameters as to_out.0.*. Resolve from the actual
    # GGUF directory rather than assuming a name that is not present.
    candidates = [
        prefix + ".to_out.0.weight",
        prefix + ".to_out.weight",
    ]
    matches = [
        name for name in candidates
        if any(item[0] == name for item in reader.tensors)
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Expected one output projection under {prefix}.to_out; "
            f"found {matches or 'no supported to_out weight tensor'}."
        )
    weight_name = matches[0]
    bias_name = weight_name[:-len("weight")] + "bias"
    if not any(item[0] == bias_name for item in reader.tensors):
        raise KeyError(f"Missing output projection bias tensor: {bias_name}")
    return weight_name, bias_name


def _load_attention_projection(reader, weight_name):
    quant_type = _attention_weight_type(reader, weight_name)
    return LTX2KQuantLinear.from_gguf(reader, weight_name), quant_type


def _attention_numpy(q, k, v, heads, head_dim):
    """Independent float32 scaled-dot-product attention for [1, T, inner]."""
    import numpy as np

    tokens = q.shape[1]
    qh = q.reshape(1, tokens, heads, head_dim).transpose(0, 2, 1, 3)
    kh = k.reshape(1, tokens, heads, head_dim).transpose(0, 2, 1, 3)
    vh = v.reshape(1, tokens, heads, head_dim).transpose(0, 2, 1, 3)
    scores = np.matmul(qh, kh.transpose(0, 1, 3, 2))
    scores *= np.float32(head_dim ** -0.5)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max).astype(np.float32, copy=False)
    probabilities = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    attended = np.matmul(probabilities, vh)
    merged = attended.transpose(0, 2, 1, 3).reshape(1, tokens, heads * head_dim)
    return scores, probabilities, merged


def _attention_torch(q, k, v, heads, head_dim):
    import torch

    batch, tokens, inner = q.shape
    qh = q.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
    kh = k.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
    vh = v.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * (head_dim ** -0.5)
    probabilities = torch.softmax(scores, dim=-1)
    attended = torch.matmul(probabilities, vh)
    merged = attended.transpose(1, 2).contiguous().reshape(batch, tokens, inner)
    return scores, probabilities, merged


def _real_video_self_attention_report(reader, sample_type):
    """Compare real Q/K/V/OUT projections and video self-attention with NumPy."""
    import numpy as np
    import torch
    from gguf.quants import Q3_K, Q5_K

    if not torch.cuda.is_available():
        raise RuntimeError("Test 024 requires CUDA; CPU fallback is disabled.")
    if sample_type not in ("Q3_K", "Q5_K"):
        raise ValueError(f"Unsupported quantization type: {sample_type}")

    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.attn1"
    names = {
        "Q": prefix + ".to_q.weight",
        "K": prefix + ".to_k.weight",
        "V": prefix + ".to_v.weight",
    }
    bias_names = {
        "Q": prefix + ".to_q.bias",
        "K": prefix + ".to_k.bias",
        "V": prefix + ".to_v.bias",
    }
    norm_names = {
        "Q": prefix + ".q_norm.weight",
        "K": prefix + ".k_norm.weight",
    }
    out_weight_name, out_bias_name = _resolve_to_out_tensor(reader, prefix)
    names["OUT"] = out_weight_name
    bias_names["OUT"] = out_bias_name

    layers = {}
    quant_types = {}
    for label, weight_name in names.items():
        layers[label], quant_types[label] = _load_attention_projection(
            reader, weight_name
        )
        if layers[label].in_features != 4096 or layers[label].out_features != 4096:
            raise ValueError(
                f"{label} projection must be 4096x4096 for video self-attention; "
                f"got input={layers[label].in_features}, output={layers[label].out_features}."
            )

    if quant_types["Q"] != sample_type:
        raise ValueError(
            f"Selected {sample_type}, but block {block_id} Q projection is {quant_types['Q']}."
        )

    biases = {}
    bias_types = {}
    for label, tensor_name in bias_names.items():
        biases[label], bias_types[label] = _read_gguf_float_vector(reader, tensor_name)
        if biases[label].shape != (4096,):
            raise ValueError(
                f"{label} bias must have shape (4096,), got {biases[label].shape}."
            )

    norms = {}
    norm_types = {}
    for label, tensor_name in norm_names.items():
        norms[label], norm_types[label] = _read_gguf_float_vector(reader, tensor_name)
        if norms[label].shape != (4096,):
            raise ValueError(
                f"{label} RMSNorm weight must have shape (4096,), got {norms[label].shape}."
            )

    decoder_map = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    device = layers["Q"].packed_weights.device
    bias_gpu = {
        label: torch.from_numpy(values.copy()).to(device=device, dtype=torch.float32)
        for label, values in biases.items()
    }
    norm_gpu = {
        label: torch.from_numpy(values.copy()).to(device=device, dtype=torch.float32)
        for label, values in norms.items()
    }

    heads, head_dim = 32, 128
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 024 | real LTX-2 video self-attention | Q/K/V + RoPE + softmax + OUT",
        f"QUANTIZATION SELECTION: {sample_type}",
        f"BLOCK: {block_id}",
        f"HEAD CONFIG: {heads} x {head_dim}",
        "ATTENTION: unmasked bidirectional scaled dot-product self-attention",
        "ATTENTION SCALE: 1/sqrt(128)",
        "Q/K RMSNORM EPSILON: 1e-6",
        "ROPE: split 3-axis video | theta 10000 | max_pos [20, 2048, 2048]",
        "POSITION GRID: synthetic [t, y, x] ranges; midpoint indices enabled",
        "",
    ]
    for label in ("Q", "K", "V", "OUT"):
        lines.extend([
            f"{label} WEIGHT: {names[label]} | {quant_types[label]} | {list(layers[label].gguf_dimensions)}",
            f"{label} BIAS: {bias_names[label]} | {bias_types[label]} | {list(biases[label].shape)}",
        ])
    for label in ("Q", "K"):
        lines.append(
            f"{label} NORM: {norm_names[label]} | {norm_types[label]} | {list(norms[label].shape)}"
        )
    lines.append("")

    failures = []
    for token_count in (1, 4):
        indices = np.arange(4096, dtype=np.float32)
        input_cpu = np.stack([
            np.sin(indices * np.float32(0.013 + i * 0.001))
            + np.cos(indices * np.float32(0.007 + i * 0.0007))
            for i in range(token_count)
        ]).astype(np.float32, copy=False)
        positions = np.empty((1, 3, token_count, 2), dtype=np.float32)
        for i in range(token_count):
            positions[0, 0, i] = (i * 2.0, i * 2.0 + 1.0)
            positions[0, 1, i] = (16.0 + i * 4.0, 17.0 + i * 4.0)
            positions[0, 2, i] = (32.0 + i * 8.0, 34.0 + i * 8.0)

        input_gpu = torch.from_numpy(input_cpu.copy()).to(device=device)
        positions_gpu = torch.from_numpy(positions.copy()).to(device=device)

        projected_gpu = {}
        projected_cpu = {}
        for label in ("Q", "K", "V"):
            projected_gpu[label] = layers[label](
                input_gpu, bias=bias_gpu[label]
            )
            projected_cpu[label] = _ltx2_numpy_checkpoint_projection(
                reader,
                names[label],
                layers[label],
                decoder_map[quant_types[label]],
                input_cpu,
                biases[label],
            )

        q_norm_gpu = torch.nn.functional.rms_norm(
            projected_gpu["Q"], (4096,), weight=norm_gpu["Q"], eps=1e-6
        ).unsqueeze(0)
        k_norm_gpu = torch.nn.functional.rms_norm(
            projected_gpu["K"], (4096,), weight=norm_gpu["K"], eps=1e-6
        ).unsqueeze(0)
        q_gpu = _ltx2_video_rope_torch(q_norm_gpu, positions_gpu)
        k_gpu = _ltx2_video_rope_torch(k_norm_gpu, positions_gpu)
        v_gpu = projected_gpu["V"].unsqueeze(0)

        q_norm_cpu = _ltx2_rms_norm_numpy(projected_cpu["Q"], norms["Q"])[None, ...]
        k_norm_cpu = _ltx2_rms_norm_numpy(projected_cpu["K"], norms["K"])[None, ...]
        q_cpu = _ltx2_video_rope_numpy(q_norm_cpu, positions)
        k_cpu = _ltx2_video_rope_numpy(k_norm_cpu, positions)
        v_cpu = projected_cpu["V"][None, ...]

        scores_gpu, probs_gpu, attended_gpu = _attention_torch(
            q_gpu, k_gpu, v_gpu, heads, head_dim
        )
        scores_cpu, probs_cpu, attended_cpu = _attention_numpy(
            q_cpu, k_cpu, v_cpu, heads, head_dim
        )
        output_gpu = layers["OUT"](
            attended_gpu.squeeze(0), bias=bias_gpu["OUT"]
        ).unsqueeze(0)
        output_cpu = _ltx2_numpy_checkpoint_projection(
            reader,
            names["OUT"],
            layers["OUT"],
            decoder_map[quant_types["OUT"]],
            attended_cpu.squeeze(0),
            biases["OUT"],
        )[None, ...]

        comparisons = [
            ("Q PROJECTION", projected_gpu["Q"].detach().cpu().numpy(), projected_cpu["Q"]),
            ("K PROJECTION", projected_gpu["K"].detach().cpu().numpy(), projected_cpu["K"]),
            ("V PROJECTION", projected_gpu["V"].detach().cpu().numpy(), projected_cpu["V"]),
            ("Q RMSNORM + ROPE", q_gpu.detach().cpu().numpy(), q_cpu),
            ("K RMSNORM + ROPE", k_gpu.detach().cpu().numpy(), k_cpu),
            ("ATTENTION SCORES", scores_gpu.detach().cpu().numpy(), scores_cpu),
            ("SOFTMAX PROBABILITIES", probs_gpu.detach().cpu().numpy(), probs_cpu),
            ("ATTENTION VALUE OUTPUT", attended_gpu.detach().cpu().numpy(), attended_cpu),
            ("OUTPUT PROJECTION", output_gpu.detach().cpu().numpy(), output_cpu),
        ]
        lines.append(f"TOKEN COUNT: {token_count}")
        lines.append(
            "PROJECTION KERNELS: "
            + ", ".join(f"{key}={layers[key].last_kernel}" for key in ("Q", "K", "V", "OUT"))
        )
        for label, actual, reference in comparisons:
            max_abs = float(np.max(np.abs(actual - reference)))
            passed = bool(np.allclose(actual, reference, rtol=1e-4, atol=1e-4))
            lines.extend([
                f"{label} MAX ABS DIFFERENCE (GPU vs CPU): {max_abs:.9g}",
                f"{label} COMPARISON: {'PASS' if passed else 'FAIL'}",
            ])
            if not passed:
                failures.append(f"{token_count} tokens: {label}")
        lines.append("COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4")
        lines.append("TOKEN RESULT: " + ("PASS" if not any(
            item.startswith(f"{token_count} tokens:") for item in failures
        ) else "FAIL"))
        lines.append("")

    lines.extend([
        "VALIDATION SCOPE:",
        "  Uses the selected checkpoint block's actual Q/K/V/output projection weights",
        "  and biases, plus its stored full-width Q/K RMSNorm vectors. Q/K receive",
        "  split 3-axis video RoPE; V does not. Attention is unmasked bidirectional",
        "  scaled dot-product attention over the synthetic token sequence.",
        "  The independent CPU reference decodes each quantized matrix with gguf-py,",
        "  then computes projections, normalization, RoPE, attention, softmax, and",
        "  output projection with NumPy.",
        "  This does not validate AdaLN input modulation, residual addition, cross-attention,",
        "  FFN, production patchifier positions, or a complete transformer block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\\n".join(lines))
    return "\\n".join(lines)


class LTX2RealVideoSelfAttentionCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_self_attention_check",)
    FUNCTION = "check_real_video_self_attention"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_video_self_attention(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_self_attention_report(reader, sample_type)
        print(
            f"[LTX-2 TEST 024] {sample_type} real video self-attention "
            "Q/K/V + RoPE + softmax + output projection passed"
        )
        return {"ui": {"text": [report]}, "result": (report,)}
