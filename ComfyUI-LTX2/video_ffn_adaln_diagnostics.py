"""Test 027: real video FFN AdaLN modulation and gated residual."""
from __future__ import annotations

import os

import numpy as np
import torch

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import (
    LTX2KQuantLinear,
    _read_gguf_float_vector,
    _ltx2_numpy_checkpoint_projection,
)
from .video_ffn_diagnostics import _ffn_numpy_gelu_tanh


def _real_video_ffn_adaln_report(reader, sample_type):
    """Validate the checkpoint FFN table, AdaLN input, FFN, gate and residual."""
    from gguf.quants import Q3_K, Q5_K

    if not torch.cuda.is_available():
        raise RuntimeError("Test 027 requires CUDA; CPU fallback is disabled.")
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
    table_name = f"transformer_blocks.{block_id}.scale_shift_table"

    layers, quant_types = {}, {}
    for label, tensor_name in names.items():
        layers[label] = LTX2KQuantLinear.from_gguf(reader, tensor_name)
        quant_types[label] = layers[label].quant_type
        expected = (4096, 16384) if label == "IN" else (16384, 4096)
        actual = (layers[label].in_features, layers[label].out_features)
        if actual != expected:
            raise ValueError(
                f"{label} FFN projection expected input/output {expected}, got {actual}."
            )
        if quant_types[label] != sample_type:
            raise ValueError(
                f"Selected {sample_type}, but {tensor_name} is {quant_types[label]}."
            )

    biases, bias_types = {}, {}
    for label, tensor_name in bias_names.items():
        biases[label], bias_types[label] = _read_gguf_float_vector(reader, tensor_name)
        expected = (16384,) if label == "IN" else (4096,)
        if biases[label].shape != expected:
            raise ValueError(f"{tensor_name} expected shape {expected}, got {biases[label].shape}.")

    # The upstream parameter is [6, 4096] in PyTorch; GGUF stores dimensions
    # in file order, so the expected GGUF array shape is [4096, 6].
    table, table_type = _read_gguf_float_vector(reader, table_name)
    if table.shape != (4096, 6):
        raise ValueError(
            f"{table_name} expected GGUF-order shape (4096, 6), got {table.shape}."
        )
    table = table.T.copy()

    device = layers["IN"].packed_weights.device
    bias_gpu = {
        label: torch.from_numpy(value.copy()).to(device=device, dtype=torch.float32)
        for label, value in biases.items()
    }
    table_gpu = torch.from_numpy(table.copy()).to(device=device, dtype=torch.float32)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 027 | real LTX-2 video FFN AdaLN + gated residual",
        f"QUANTIZATION SELECTION: {sample_type}",
        f"BLOCK: {block_id}",
        "VIDEO WIDTHS: 4096 -> 16384 -> 4096",
        f"FFN SCALE/SHIFT TABLE: {table_name} | {table_type} | GGUF shape [4096, 6]",
        "TABLE GROUPS: rows 3=FFN shift, 4=FFN scale, 5=FFN residual gate",
        "TIMESTEP MODULATION: deterministic synthetic values (not checkpoint timestep-MLP output)",
        "RMSNORM: unweighted full-width RMSNorm, epsilon 1e-6",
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
        residual_cpu = np.stack([
            np.sin(indices * np.float32(0.009 + i * 0.001))
            + np.cos(indices * np.float32(0.004 + i * 0.0006))
            for i in range(token_count)
        ]).astype(np.float32, copy=False) * np.float32(0.2)

        modulation_cpu = np.empty((token_count, 6, 4096), dtype=np.float32)
        for group in range(6):
            modulation_cpu[:, group, :] = (
                np.sin(indices[None, :] * np.float32(0.001 + group * 0.0001)
                       + np.arange(token_count, dtype=np.float32)[:, None] * np.float32(0.13))
                * np.float32(0.025 + group * 0.002)
            )

        residual_gpu = torch.from_numpy(residual_cpu.copy()).to(device=device)
        modulation_gpu = torch.from_numpy(modulation_cpu.copy()).to(device=device)

        # BasicAVTransformerBlock.get_ada_values: learned table + timestep
        # modulation, then select FFN groups (3, 4, 5) as shift/scale/gate.
        ada_gpu = table_gpu[None, :, :] + modulation_gpu
        shift_gpu, scale_gpu, gate_gpu = (ada_gpu[:, index, :] for index in (3, 4, 5))
        norm_gpu = torch.nn.functional.rms_norm(
            residual_gpu, (4096,), eps=1e-6
        )
        scaled_gpu = norm_gpu * (1.0 + scale_gpu) + shift_gpu
        pre_gpu = layers["IN"](scaled_gpu, bias=bias_gpu["IN"])
        activated_gpu = torch.nn.functional.gelu(pre_gpu, approximate="tanh")
        ffn_gpu = layers["OUT"](activated_gpu, bias=bias_gpu["OUT"])
        result_gpu = residual_gpu + ffn_gpu * gate_gpu

        ada_cpu = table[None, :, :] + modulation_cpu
        shift_cpu, scale_cpu, gate_cpu = (ada_cpu[:, index, :] for index in (3, 4, 5))
        mean_square = np.mean(residual_cpu * residual_cpu, axis=-1, keepdims=True)
        norm_cpu = residual_cpu / np.sqrt(mean_square + np.float32(1e-6))
        scaled_cpu = norm_cpu * (np.float32(1.0) + scale_cpu) + shift_cpu
        pre_cpu = _ltx2_numpy_checkpoint_projection(
            reader, names["IN"], layers["IN"], decoder_map[quant_types["IN"]],
            scaled_cpu, biases["IN"]
        )
        activated_cpu = _ffn_numpy_gelu_tanh(pre_cpu)
        ffn_cpu = _ltx2_numpy_checkpoint_projection(
            reader, names["OUT"], layers["OUT"], decoder_map[quant_types["OUT"]],
            activated_cpu, biases["OUT"]
        )
        result_cpu = residual_cpu + ffn_cpu * gate_cpu

        comparisons = [
            ("ADA LN SHIFT", shift_gpu.detach().cpu().numpy(), shift_cpu),
            ("ADA LN SCALE", scale_gpu.detach().cpu().numpy(), scale_cpu),
            ("ADA LN GATE", gate_gpu.detach().cpu().numpy(), gate_cpu),
            ("RMSNORM", norm_gpu.detach().cpu().numpy(), norm_cpu),
            ("MODULATED FFN INPUT", scaled_gpu.detach().cpu().numpy(), scaled_cpu),
            ("FFN INPUT PROJECTION", pre_gpu.detach().cpu().numpy(), pre_cpu),
            ("GELU TANH", activated_gpu.detach().cpu().numpy(), activated_cpu),
            ("FFN OUTPUT PROJECTION", ffn_gpu.detach().cpu().numpy(), ffn_cpu),
            ("GATED RESIDUAL OUTPUT", result_gpu.detach().cpu().numpy(), result_cpu),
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
        "  Uses the selected block's stored six-row scale_shift_table, including",
        "  its actual FFN shift, scale and residual-gate rows, plus actual quantized",
        "  FFN matrices and checkpoint biases. The timestep modulation added to the",
        "  table is deterministic synthetic input; the learned timestep embedding",
        "  and AdaLN linear projection are not evaluated by this test.",
        "  The independent CPU reference uses NumPy RMSNorm/GELU and gguf-py",
        "  Q3_K/Q5_K matrix decoding for both FFN projections.",
        "  This validates the video FFN residual stage, not the full transformer block.",
    ])
    if failures:
        lines.append("FAILED STAGES: " + "; ".join(failures))
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2RealVideoFFNAdalnCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_video_ffn_adaln_check",)
    FUNCTION = "check_real_video_ffn_adaln"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_video_ffn_adaln(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_video_ffn_adaln_report(reader, sample_type)
        print(f"[LTX-2 TEST 027] {sample_type} real video FFN AdaLN + gated residual passed")
        return {"ui": {"text": [report]}, "result": (report,)}
