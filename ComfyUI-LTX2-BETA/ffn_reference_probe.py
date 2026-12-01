"""B6.1: independent CPU numerical reference for the real audio FFN in block 4."""
from __future__ import annotations

import os
import numpy as np
import torch

from gguf.quants import Q3_K, Q5_K

from .av_latent_probe import run_b51
from .dense_probe import _resolve_gguf
from .gguf_reader import GGUFReader, GGML_TYPES
from .av_block import AUDIO_DIM, _dense_array


_QUANT_DECODERS = {11: Q3_K, 13: Q5_K}


def _cpu_linear(reader, tensor_name, inputs):
    entry = next((item for item in reader.tensors if item[0] == tensor_name), None)
    if entry is None:
        raise KeyError(f"Missing checkpoint tensor: {tensor_name}")
    _, dims, kind, _ = entry
    if len(dims) != 2:
        raise ValueError(f"{tensor_name}: expected rank-2 matrix, found {list(dims)}")
    in_features, out_features = map(int, dims)
    if inputs.ndim != 2 or inputs.shape[1] != in_features:
        raise ValueError(f"{tensor_name}: input shape {inputs.shape} does not match {in_features}")
    result = np.empty((inputs.shape[0], out_features), dtype=np.float32)

    if kind in _QUANT_DECODERS:
        decoder = _QUANT_DECODERS[kind]
        block_bytes = 110 if kind == 11 else 176
        blocks_per_row = in_features // 256
        if in_features % 256:
            raise ValueError(f"{tensor_name}: input width is not K-block aligned")
        payload = reader.read_tensor_payload(tensor_name)["data"]
        packed_all = np.frombuffer(payload, dtype=np.uint8).reshape(
            out_features * blocks_per_row, block_bytes
        )
        rows_per_chunk = max(1, 4096 // blocks_per_row)
        for row_start in range(0, out_features, rows_per_chunk):
            row_stop = min(out_features, row_start + rows_per_chunk)
            block_start = row_start * blocks_per_row
            block_stop = row_stop * blocks_per_row
            decoded = decoder.dequantize_blocks(
                packed_all[block_start:block_stop]
            ).reshape(row_stop - row_start, in_features).astype(np.float32, copy=False)
            result[:, row_start:row_stop] = inputs @ decoded.T
        quant_name = GGML_TYPES[kind]
    elif kind in (0, 30):
        weight, weight_dims, weight_kind = _dense_array(reader, tensor_name)
        if weight_kind not in ("F32", "BF16") or weight_dims != (in_features, out_features):
            raise ValueError(f"{tensor_name}: unsupported dense matrix layout")
        matrix = weight.numpy().reshape(out_features, in_features)
        result[:] = inputs @ matrix.T
        quant_name = weight_kind
    else:
        raise ValueError(f"{tensor_name}: unsupported reference type {GGML_TYPES.get(kind, kind)}")

    bias_name = tensor_name[:-6] + "bias"
    bias, bias_dims, bias_kind = _dense_array(reader, bias_name)
    if bias_kind not in ("F32", "BF16") or bias_dims != (out_features,):
        raise ValueError(f"{bias_name}: expected dense bias [{out_features}]")
    result += bias.numpy().reshape(1, out_features)
    return result, quant_name


def _gelu_tanh_numpy(x):
    x = np.asarray(x, dtype=np.float32)
    c = np.float32(np.sqrt(2.0 / np.pi))
    return np.float32(0.5) * x * (
        np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x))
    )


def _compare(label, actual, reference, rtol, atol):
    actual = np.asarray(actual, dtype=np.float32).reshape(reference.shape)
    reference = np.asarray(reference, dtype=np.float32)
    delta = np.abs(actual - reference)
    max_abs = float(delta.max()) if delta.size else 0.0
    denominator = np.maximum(np.abs(reference), np.float32(1e-6))
    max_rel = float((delta / denominator).max()) if delta.size else 0.0
    passed = bool(np.allclose(actual, reference, rtol=rtol, atol=atol))
    return label, max_abs, max_rel, passed


def _array_stats(value):
    array = np.asarray(value, dtype=np.float32)
    return {
        "shape": tuple(array.shape),
        "rms": float(np.sqrt(np.mean(np.square(array), dtype=np.float64))),
        "mean": float(np.mean(array, dtype=np.float64)),
        "std": float(np.std(array, dtype=np.float64)),
        "max_abs": float(np.max(np.abs(array))) if array.size else 0.0,
        "min": float(np.min(array)) if array.size else 0.0,
        "max": float(np.max(array)) if array.size else 0.0,
    }


def _cpu_weight_stats(reader, tensor_name):
    entry = next((item for item in reader.tensors if item[0] == tensor_name), None)
    if entry is None:
        raise KeyError(f"Missing checkpoint tensor: {tensor_name}")
    _, dims, kind, _ = entry
    if len(dims) != 2:
        raise ValueError(f"{tensor_name}: expected rank-2 matrix")
    in_features, out_features = map(int, dims)
    if kind not in _QUANT_DECODERS:
        weight, _, weight_kind = _dense_array(reader, tensor_name)
        return _array_stats(weight.numpy()), weight_kind
    decoder = _QUANT_DECODERS[kind]
    block_bytes = 110 if kind == 11 else 176
    blocks_per_row = in_features // 256
    if in_features % 256:
        raise ValueError(f"{tensor_name}: input width is not K-block aligned")
    payload = reader.read_tensor_payload(tensor_name)["data"]
    packed = np.frombuffer(payload, dtype=np.uint8).reshape(
        out_features * blocks_per_row, block_bytes
    )
    count = 0
    total = 0.0
    total_sq = 0.0
    minimum = float("inf")
    maximum = float("-inf")
    max_abs = 0.0
    rows_per_chunk = max(1, 4096 // blocks_per_row)
    for row_start in range(0, out_features, rows_per_chunk):
        row_stop = min(out_features, row_start + rows_per_chunk)
        block_start = row_start * blocks_per_row
        block_stop = row_stop * blocks_per_row
        values = decoder.dequantize_blocks(
            packed[block_start:block_stop]
        ).astype(np.float32, copy=False)
        count += values.size
        total += float(np.sum(values, dtype=np.float64))
        total_sq += float(np.sum(np.square(values, dtype=np.float64), dtype=np.float64))
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        max_abs = max(max_abs, float(np.max(np.abs(values))))
    mean = total / count
    variance = max(0.0, total_sq / count - mean * mean)
    return {
        "shape": (out_features, in_features),
        "rms": float(np.sqrt(total_sq / count)),
        "mean": mean,
        "std": float(np.sqrt(variance)),
        "max_abs": max_abs,
        "min": minimum,
        "max": maximum,
    }, GGML_TYPES[kind]

def run_b61(checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B6.1 requires CUDA; CPU-only fallback is disabled")
    block_index = 4
    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    capture = {}
    base_report = run_b51(
        checkpoint, video_latent, audio_latent, video_context, audio_context,
        attention_mask, 0, block_index + 1, 1, timestep, frame_rate,
        causal_temporal_positioning, reference_block=block_index,
        reference_capture=capture,
    )
    required = {
        "residual_in", "input", "project_cuda", "gelu_cuda", "output_cuda",
        "gate", "gated_update_cuda", "residual_out_cuda",
    }
    missing = sorted(required.difference(capture))
    if missing:
        raise RuntimeError(f"B6.1 did not capture all target FFN tensors: {missing}")

    ff_input = capture["input"].reshape(-1, AUDIO_DIM).astype(np.float32, copy=False)
    residual = capture["residual_in"].astype(np.float32, copy=False)
    gate = capture["gate"].astype(np.float32, copy=False)
    prefix = f"transformer_blocks.{block_index}.audio_ff"
    reference_project, project_type = _cpu_linear(
        reader, f"{prefix}.net.0.proj.weight", ff_input,
    )
    reference_gelu = _gelu_tanh_numpy(reference_project)
    reference_output, output_type = _cpu_linear(
        reader, f"{prefix}.net.2.weight", reference_gelu,
    )
    if reference_output.size != residual.size:
        raise ValueError(
            f"Audio FFN output has {reference_output.size} values, "
            f"but residual input has shape {residual.shape} ({residual.size} values)"
        )
    reference_output_tokens = reference_output.reshape(residual.shape)
    if gate.shape[-1] != AUDIO_DIM or gate.ndim > residual.ndim:
        raise ValueError(
            f"Audio FFN gate shape {gate.shape} cannot broadcast over residual {residual.shape}"
        )
    try:
        reference_update = reference_output_tokens * gate
    except ValueError as exc:
        raise ValueError(
            f"Audio FFN gate shape {gate.shape} does not broadcast over "
            f"token output shape {reference_output_tokens.shape}"
        ) from exc
    reference_residual = residual + reference_update

    projection_weight_stats, projection_weight_type = _cpu_weight_stats(
        reader, f"{prefix}.net.0.proj.weight"
    )
    output_weight_stats, output_weight_type = _cpu_weight_stats(
        reader, f"{prefix}.net.2.weight"
    )
    projection_bias, _, projection_bias_type = _dense_array(
        reader, f"{prefix}.net.0.proj.bias"
    )
    output_bias, _, output_bias_type = _dense_array(
        reader, f"{prefix}.net.2.bias"
    )
    distributions = [
        ("normalized FFN input", capture["input"]),
        ("projection output", capture["project_cuda"]),
        ("GELU output", capture["gelu_cuda"]),
        ("output projection", capture["output_cuda"]),
        ("FFN gate", gate),
        ("gated update", capture["gated_update_cuda"]),
        ("residual input", residual),
        ("residual output", capture["residual_out_cuda"]),
    ]

    comparisons = [
        _compare("FFN projection", capture["project_cuda"], reference_project, 1e-4, 1e-4),
        _compare("tanh GELU", capture["gelu_cuda"], reference_gelu, 2e-4, 2e-4),
        _compare("FFN output projection", capture["output_cuda"], reference_output, 1e-4, 1e-4),
        _compare("gated FFN update", capture["gated_update_cuda"], reference_update, 2e-4, 2e-4),
        _compare("residual addition", capture["residual_out_cuda"], reference_residual, 2e-4, 2e-4),
    ]
    passed = all(item[3] for item in comparisons)
    lines = [
        "TEST B6.1 | independent CPU reference for checkpoint audio FFN",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"TARGET: {prefix} | distilled 19B AV transformer",
        f"LATENT INPUT: video={tuple(video_latent['samples'].shape)} | audio={tuple(audio_latent['samples'].shape)}",
        f"EXECUTION: real blocks 0..{block_index} streamed one at a time | captured block {block_index} audio FFN",
        f"FFN SHAPES: {AUDIO_DIM} -> {reference_project.shape[-1]} -> {AUDIO_DIM}",
        f"WEIGHT FORMATS: project={project_type} | output={output_type}",
        "CPU REFERENCE: GGUF payload dequantization (Q3_K/Q5_K) + NumPy matmul + stored bias",
        "ACTIVATION REFERENCE: independent NumPy tanh-approximate GELU",
        "GATE: same captured checkpoint gate used on both paths; isolates FFN math from AdaLN",
        "COMPARISON TOLERANCES: projections rtol=1e-4/atol=1e-4; GELU/update/residual rtol=2e-4/atol=2e-4",
        f"PROJECTION WEIGHT: type={projection_weight_type} | shape={projection_weight_stats['shape']} | RMS={projection_weight_stats['rms']:.8g} | mean={projection_weight_stats['mean']:.8g} | max_abs={projection_weight_stats['max_abs']:.8g}",
        f"OUTPUT WEIGHT: type={output_weight_type} | shape={output_weight_stats['shape']} | RMS={output_weight_stats['rms']:.8g} | mean={output_weight_stats['mean']:.8g} | max_abs={output_weight_stats['max_abs']:.8g}",
        f"PROJECTION BIAS: type={projection_bias_type} | RMS={_array_stats(projection_bias.numpy())['rms']:.8g} | max_abs={_array_stats(projection_bias.numpy())['max_abs']:.8g}",
        f"OUTPUT BIAS: type={output_bias_type} | RMS={_array_stats(output_bias.numpy())['rms']:.8g} | max_abs={_array_stats(output_bias.numpy())['max_abs']:.8g}",
        "ACTIVATION / GATE DISTRIBUTIONS (RMS | mean | std | max_abs):",
    ]
    for label, values in distributions:
        stats = _array_stats(values)
        lines.append(
            f"  {label}: RMS={stats['rms']:.8g} | mean={stats['mean']:.8g} | "
            f"std={stats['std']:.8g} | max_abs={stats['max_abs']:.8g}"
        )
    lines.append("NUMERICAL COMPARISONS:")
    for label, max_abs, max_rel, item_pass in comparisons:
        lines.append(f"{label}: max_abs={max_abs:.9g} | max_rel={max_rel:.9g} | {'PASS' if item_pass else 'FAIL'}")
    lines.extend([
        f"CHECKS: {sum(int(item[3]) for item in comparisons)}/{len(comparisons)}",
        f"RESULT: {'PASS' if passed else 'FAIL'}",
        "SCOPE: block 4 audio FFN checkpoint projections, tanh GELU, gated update and residual addition. Does not validate attention, other blocks, final output projection, sampler or VAE.",
        "",
        "STREAMED PREFIX EXECUTION:",
        base_report,
    ])
    report="\n".join(lines)
    print(f"[LTX-2 BETA B6.1] block={block_index} | checks={sum(int(x[3]) for x in comparisons)}/5 | {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise RuntimeError(report)
    return report


class LTX2AudioFFNReferenceProbe:
    @classmethod
    def INPUT_TYPES(cls):
        from .dense_probe import _gguf_file_choices
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {"required": {
            "checkpoint": (choices,),
            "video_latent": ("LATENT",),
            "audio_latent": ("LATENT",),
            "video_context": ("LTX2_VIDEO_CONTEXT",),
            "audio_context": ("LTX2_AUDIO_CONTEXT",),
            "attention_mask": ("LTX2_ATTENTION_MASK",),
            "timestep": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, checkpoint, video_latent, audio_latent, video_context,
            audio_context, attention_mask, timestep, frame_rate,
            causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B6.1 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b61(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning,
        )
        return {"ui": {"text": [report]}, "result": (report,)}
