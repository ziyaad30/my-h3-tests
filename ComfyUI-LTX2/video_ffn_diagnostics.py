"""Test 026: real LTX-2 video feed-forward network against NumPy."""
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


def _ffn_numpy_gelu_tanh(values):
    """NumPy equivalent of torch.nn.functional.gelu(..., approximate='tanh')."""
    coefficient = np.float32(np.sqrt(2.0 / np.pi))
    cubic = np.float32(0.044715)
    inner = coefficient * (values + cubic * values * values * values)
    return np.float32(0.5) * values * (np.float32(1.0) + np.tanh(inner))


def _real_video_ffn_report(reader, sample_type):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 026 requires CUDA; CPU fallback is disabled.")
    decoder_map = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    if sample_type not in decoder_map:
        raise ValueError(f"Unsupported quantization type: {sample_type}")

    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.ff"
    names = {
        "IN": prefix + ".net.0.proj.weight",
        "OUT": prefix + ".net.2.weight",
    }
    bias_names = {
        "IN": prefix + ".net.0.proj.bias",
        "OUT": prefix + ".net.2.bias",
    }
    layers, quant_types = {}, {}
    for label, name in names.items():
        layers[label] = LTX2KQuantLinear.from_gguf(reader, name)
        quant_types[label] = layers[label].quant_type
        expected = (4096, 16384) if label == "IN" else (16384, 4096)
        actual = (layers[label].in_features, layers[label].out_features)
        if actual != expected:
            raise ValueError(
                f"{label} FFN projection expected input/output {expected}, got {actual}."
            )
        if quant_types[label] != sample_type:
            raise ValueError(
                f"Selected {sample_type}, but {name} is {quant_types[label]}."
            )

    biases, bias_types = {}, {}
    for label, name in bias_names.items():
        biases[label], bias_types[label] = _read_gguf_float_vector(reader, name)
        expected = (16384,) if label == "IN" else (4096,)
        if biases[label].shape != expected:
            raise ValueError(f"{name} expected shape {expected}, got {biases[label].shape}.")

    device = layers["IN"].packed_weights.device
    bias_gpu = {
        label: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for label, value in biases.items()
    }
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 026 | real LTX-2 video FFN | quantized input + GELU(tanh) + output",
        f"QUANTIZATION SELECTION: {sample_type}",
        f"BLOCK: {block_id}",
        "VIDEO FFN WIDTHS: 4096 -> 16384 -> 4096",
        "ACTIVATION: torch GELU approximate='tanh' (LTX-2 GELUApprox)",
        "INPUT: deterministic synthetic video hidden states",
        "",
    ]
    for label in ("IN", "OUT"):
        lines.extend([
            f"{label} WEIGHT: {names[label]} | {quant_types[label]} | {list(layers[label].gguf_dimensions)}",
            f"{label} BIAS: {bias_names[label]} | {bias_types[label]} | {list(biases[label].shape)}",
        ])
    lines.append("")

    failures = []
    for token_count in (1, 4):
        indices = np.arange(4096, dtype=np.float32)
        input_cpu = np.stack([
            np.sin(indices * np.float32(0.010 + i * 0.0011))
            + np.cos(indices * np.float32(0.005 + i * 0.0008))
            for i in range(token_count)
        ]).astype(np.float32, copy=False)
        input_gpu = torch.from_numpy(input_cpu.copy()).to(device=device)

        pre_gpu = layers["IN"](input_gpu, bias=bias_gpu["IN"])
        pre_cpu = _ltx2_numpy_checkpoint_projection(
            reader, names["IN"], layers["IN"], decoder_map[quant_types["IN"]],
            input_cpu, biases["IN"]
        )
        activated_gpu = torch.nn.functional.gelu(pre_gpu, approximate="tanh")
        activated_cpu = _ffn_numpy_gelu_tanh(pre_cpu)
        output_gpu = layers["OUT"](activated_gpu, bias=bias_gpu["OUT"])
        output_cpu = _ltx2_numpy_checkpoint_projection(
            reader, names["OUT"], layers["OUT"], decoder_map[quant_types["OUT"]],
            activated_cpu, biases["OUT"]
        )

        comparisons = [
            ("INPUT PROJECTION", pre_gpu.detach().cpu().numpy(), pre_cpu),
            ("GELU TANH ACTIVATION", activated_gpu.detach().cpu().numpy(), activated_cpu),
            ("FFN OUTPUT PROJECTION", output_gpu.detach().cpu().numpy(), output_cpu),
        ]
        lines.extend([
            f"TOKEN COUNT: {token_count}",
            f"PROJECTION KERNELS: IN={layers['IN'].last_kernel}, OUT={layers['OUT'].last_kernel}",
        ])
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
        lines.append("TOKEN RESULT: " + ("FAIL" if any(
            item.startswith(f"{token_count} tokens:") for item in failures
        ) else "PASS"))
        lines.append("")

    lines.extend([
        "VALIDATION SCOPE:",
        "  Uses the selected block's actual video FFN net.0.proj and net.2",
        "  quantized checkpoint matrices and stored biases. The activation follows",
        "  the official LTX-2 GELUApprox implementation (GELU tanh approximation).",
        "  The CPU reference independently decodes Q3_K/Q5_K matrices with gguf-py",
        "  and computes both projections and activation with NumPy.",
        "  This validates the FFN module only; it does not validate AdaLN input",
        "  modulation, the FFN residual gate, or the complete transformer block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoFFNCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_ffn_check",)
    FUNCTION = "check_real_video_ffn"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_video_ffn(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_ffn_report(reader, sample_type)
        print(f"[LTX-2 TEST 026] {sample_type} real video FFN passed")
        return {"ui": {"text": [report]}, "result": (report,)}
