"""B6.3: independent CPU reference for block-4 audio FFN normalization and full path."""
from __future__ import annotations

import os
import time
import numpy as np
import torch
from comfy.utils import ProgressBar

from .adaln_reference_probe import _reference_branch
from .av_block import AUDIO_DIM, ACTIVATION_NORM_EPS, _dense_array
from .av_latent_probe import run_b51
from .dense_probe import _resolve_gguf
from .ffn_reference_probe import _cpu_linear, _gelu_tanh_numpy, _compare, _array_stats
from .gguf_reader import GGUFReader


def _token_rms(value):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [B,T,D] for per-token RMS, got {x.shape}")
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=-1))


def _format_token_rms(label, values):
    rows = _token_rms(values)
    return f"{label}: " + " | ".join(
        f"b{batch}/t{token}={rows[batch, token]:.7g}"
        for batch in range(rows.shape[0])
        for token in range(rows.shape[1])
    )


def run_b63(checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B6.3 requires CUDA; CPU-only fallback is disabled")
    block_index = 4
    started = time.perf_counter()
    progress = ProgressBar(4)
    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    capture = {}
    base_report = run_b51(
        checkpoint, video_latent, audio_latent, video_context, audio_context,
        attention_mask, 0, block_index + 1, 1, timestep, frame_rate,
        causal_temporal_positioning, reference_block=block_index,
        reference_capture=capture,
    )
    progress.update_absolute(1)

    required = {
        "residual_in", "input", "project_cuda", "gelu_cuda", "output_cuda",
        "gate", "gated_update_cuda", "residual_out_cuda",
        "audio_timestep_modulation", "audio_scale_shift_table",
    }
    missing = sorted(required.difference(capture))
    if missing:
        raise RuntimeError(f"B6.3 missing block-4 capture values: {missing}")

    prefix = f"transformer_blocks.{block_index}.audio_ff"
    reference_modulation = _reference_branch(
        reader, "audio_adaln_single", AUDIO_DIM, 6, float(timestep), 1000.0
    ).numpy()
    table, table_dims, table_type = _dense_array(
        reader, f"transformer_blocks.{block_index}.audio_scale_shift_table"
    )
    if table_dims != (AUDIO_DIM, 6):
        raise ValueError(
            f"Audio modulation table dimensions {table_dims}; expected {(AUDIO_DIM, 6)}"
        )
    reference_table = table.numpy().reshape(6, AUDIO_DIM)
    actual_table = capture["audio_scale_shift_table"]
    actual_modulation = capture["audio_timestep_modulation"]

    residual = np.asarray(capture["residual_in"], dtype=np.float32)
    if residual.ndim != 3 or residual.shape[-1] != AUDIO_DIM:
        raise ValueError(f"Unexpected audio FFN residual shape: {residual.shape}")
    shift = reference_table[3].reshape(1, 1, AUDIO_DIM) + reference_modulation[:, :, 3, :]
    scale = reference_table[4].reshape(1, 1, AUDIO_DIM) + reference_modulation[:, :, 4, :]
    normalized = residual * np.reciprocal(
        np.sqrt(np.mean(np.square(residual), axis=-1, keepdims=True) + ACTIVATION_NORM_EPS)
    )
    normalized = normalized * (1.0 + scale) + shift
    progress.update_absolute(2)

    actual_input = np.asarray(capture["input"], dtype=np.float32)
    reference_project, project_type = _cpu_linear(
        reader, f"{prefix}.net.0.proj.weight",
        normalized.reshape(-1, AUDIO_DIM),
    )
    reference_gelu = _gelu_tanh_numpy(reference_project)
    reference_output, output_type = _cpu_linear(
        reader, f"{prefix}.net.2.weight", reference_gelu,
    )
    reference_project = reference_project.reshape(actual_input.shape[0], actual_input.shape[1], -1)
    reference_gelu = reference_gelu.reshape(actual_input.shape[0], actual_input.shape[1], -1)
    reference_output = reference_output.reshape(residual.shape)

    gate = np.asarray(capture["gate"], dtype=np.float32)
    reference_gate = (
        reference_table[5].reshape(1, 1, AUDIO_DIM)
        + reference_modulation[:, :, 5, :]
    )
    # Keep the independently validated gate comparison separate from the FFN
    # arithmetic comparison, so small CUDA/CPU gate rounding does not contaminate
    # the output-projection and residual checks.
    reference_update = reference_output * gate
    reference_residual = residual + reference_update

    comparisons = [
        _compare("audio timestep/AdaLN output", actual_modulation, reference_modulation, 2e-2, 2e-2),
        _compare("checkpoint audio modulation table", actual_table, reference_table, 1e-6, 1e-6),
        _compare("FFN RMSNorm + AdaLN input", actual_input, normalized, 3e-3, 3e-3),
        _compare("FFN input projection", capture["project_cuda"], reference_project, 1e-3, 1e-3),
        _compare("tanh GELU", capture["gelu_cuda"], reference_gelu, 1e-3, 1e-3),
        _compare("FFN output projection", capture["output_cuda"], reference_output, 2e-2, 2e-2),
        _compare("independent FFN gate", gate, reference_gate, 2e-2, 2e-2),
        _compare("gated FFN update", capture["gated_update_cuda"], reference_update, 8e-2, 8e-2),
        _compare("residual addition", capture["residual_out_cuda"], reference_residual, 8e-2, 8e-2),
    ]
    progress.update_absolute(3)

    distributions = [
        ("residual input", residual),
        ("independently normalized FFN input", normalized),
        ("CUDA normalized FFN input", actual_input),
        ("CPU FFN projection", reference_project),
        ("CUDA FFN projection", capture["project_cuda"]),
        ("CPU GELU", reference_gelu),
        ("CPU output projection", reference_output),
        ("CUDA output projection", capture["output_cuda"]),
        ("independent gate", reference_gate),
        ("CPU gated update", reference_update),
        ("CPU residual output", reference_residual),
    ]
    lines = [
        "TEST B6.3 | independent CPU reference for audio FFN normalization + full path",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"TARGET: transformer_blocks.{block_index}.audio_ff | distilled 19B AV transformer",
        f"LATENT INPUT: video={tuple(video_latent['samples'].shape)} | audio={tuple(audio_latent['samples'].shape)}",
        f"EXECUTION: real blocks 0..{block_index} streamed one at a time | captured block {block_index}",
        f"TIMESTEP: {float(timestep):.7g} normalized | AdaLN multiplier=1000 | RMSNorm eps={ACTIVATION_NORM_EPS:g}",
        f"MODULATION TABLE: GGUF {table_type} | logical shape={tuple(reference_table.shape)}",
        f"FFN WEIGHTS: projection={project_type} | output={output_type}",
        "CPU REFERENCE: GGUF payload decode + NumPy RMSNorm/AdaLN + NumPy matmul + tanh-GELU",
        "COMPARISONS (tolerances account for propagated CPU/GPU floating-point differences):",
    ]
    for name, max_abs, max_rel, ok in comparisons:
        lines.append(f"{name}: max_abs={max_abs:.9g} | max_rel={max_rel:.9g} | {'PASS' if ok else 'FAIL'}")
    lines.append("DISTRIBUTIONS (RMS | mean | std | max_abs):")
    for name, values in distributions:
        stats = _array_stats(values)
        lines.append(
            f"  {name}: RMS={stats['rms']:.8g} | mean={stats['mean']:.8g} | "
            f"std={stats['std']:.8g} | max_abs={stats['max_abs']:.8g}"
        )
    lines.append("PER-TOKEN RMS:")
    lines.append("  " + _format_token_rms("residual input", residual))
    lines.append("  " + _format_token_rms("normalized FFN input", normalized))
    lines.append("  " + _format_token_rms("FFN output", reference_output))
    lines.append("  " + _format_token_rms("gated update", reference_update))
    passed = all(item[3] for item in comparisons)
    elapsed = (time.perf_counter() - started) * 1000.0
    lines.extend([
        f"CHECKS: {sum(int(item[3]) for item in comparisons)}/{len(comparisons)}",
        f"RESULT: {'PASS' if passed else 'FAIL'}",
        f"TOTAL B6.3 TIME: {elapsed:.3f} ms",
        "SCOPE: independent CPU reconstruction of block-4 audio RMSNorm/AdaLN input, both FFN projections, tanh-GELU, gate, gated update and residual. Attention and downstream transformer blocks remain outside this test.",
        "",
        "STREAMED PREFIX EXECUTION:",
        base_report,
    ])
    report = "\n".join(lines)
    progress.update_absolute(4)
    print(
        f"[LTX-2 BETA B6.3] block={block_index} | "
        f"checks={sum(int(item[3]) for item in comparisons)}/{len(comparisons)} | "
        f"{'PASS' if passed else 'FAIL'} | total={elapsed:.1f}ms"
    )
    del reader
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(report)
    return report


class LTX2AudioFFNInputReferenceProbe:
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
            raise RuntimeError("B6.3 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b63(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning,
        )
        return {"ui": {"text": [report]}, "result": (report,)}
