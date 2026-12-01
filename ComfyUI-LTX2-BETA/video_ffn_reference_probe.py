"""B6.4: independent CPU reference for the final video FFN in block 47."""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import torch
from comfy.utils import ProgressBar

from .adaln_reference_probe import _reference_branch
from .av_block import VIDEO_DIM, ACTIVATION_NORM_EPS, _dense_array
from .av_latent_probe import run_b51
from .dense_probe import _resolve_gguf
from .ffn_reference_probe import _cpu_linear, _gelu_tanh_numpy, _compare, _array_stats
from .gguf_reader import GGUFReader


def _token_rms(value):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [B,T,D] for per-token RMS, got {x.shape}")
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=-1))


def _format_token_rms(label, values, indices):
    rows = _token_rms(values)
    return f"{label}: " + " | ".join(
        f"b{batch}/t{int(token)}={rows[batch, int(token)]:.7g}"
        for batch in range(rows.shape[0])
        for token in indices
    )


def run_b64(checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B6.4 requires CUDA; CPU-only fallback is disabled")
    block_index = 47
    started = time.perf_counter()
    progress = ProgressBar(4)
    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    capture = {}
    base_report = run_b51(
        checkpoint, video_latent, audio_latent, video_context, audio_context,
        attention_mask, 0, block_index + 1, 1, timestep, frame_rate,
        causal_temporal_positioning, reference_block=block_index,
        video_ffn_reference_capture=capture,
    )
    progress.update_absolute(1)

    required = {
        "residual_in", "input", "project_cuda", "gelu_cuda", "output_cuda",
        "gate", "gated_update_cuda", "residual_out_cuda",
        "video_timestep_modulation", "video_scale_shift_table",
    }
    missing = sorted(required.difference(capture))
    if missing:
        raise RuntimeError(f"B6.4 missing block-47 video FFN capture values: {missing}")

    prefix = f"transformer_blocks.{block_index}.ff"
    reference_modulation = _reference_branch(
        reader, "adaln_single", VIDEO_DIM, 6, float(timestep), 1000.0
    ).numpy()
    table, table_dims, table_type = _dense_array(
        reader, f"transformer_blocks.{block_index}.scale_shift_table"
    )
    if table_dims != (VIDEO_DIM, 6):
        raise ValueError(
            f"Video modulation table dimensions {table_dims}; expected {(VIDEO_DIM, 6)}"
        )
    reference_table = table.numpy().reshape(6, VIDEO_DIM)
    actual_table = capture["video_scale_shift_table"]
    actual_modulation = capture["video_timestep_modulation"]

    residual = np.asarray(capture["residual_in"], dtype=np.float32)
    if residual.ndim != 3 or residual.shape[-1] != VIDEO_DIM:
        raise ValueError(f"Unexpected video FFN residual shape: {residual.shape}")
    # Isolate RMSNorm from timestep-MLP rounding: the timestep branch is
    # independently compared above, while this check must use the exact
    # modulation tensor consumed by the CUDA block.
    shift = reference_table[3].reshape(1, 1, VIDEO_DIM) + actual_modulation[:, :, 3, :]
    scale = reference_table[4].reshape(1, 1, VIDEO_DIM) + actual_modulation[:, :, 4, :]
    # Accumulate the independent CPU RMS reduction in float64. At block 47,
    # residual magnitudes are large enough that NumPy's default float32 mean
    # introduces avoidable reduction error versus torch's CUDA reduction. Cast
    # the inverse-RMS factor back to float32 before applying the affine terms.
    mean_square = np.mean(
        np.square(residual.astype(np.float64)), axis=-1, keepdims=True
    )
    inverse_rms = np.reciprocal(
        np.sqrt(mean_square + ACTIVATION_NORM_EPS)
    ).astype(np.float32)
    normalized = residual * inverse_rms
    normalized = normalized * (1.0 + scale) + shift
    actual_input = np.asarray(capture["input"], dtype=np.float32)
    progress.update_absolute(2)

    token_count = normalized.shape[1]
    sample_indices = np.unique(
        np.linspace(0, token_count - 1, num=min(9, token_count), dtype=np.int64)
    )
    selected_input = normalized[:, sample_indices, :].reshape(-1, VIDEO_DIM)
    reference_project, project_type = _cpu_linear(
        reader, f"{prefix}.net.0.proj.weight", selected_input,
    )
    reference_gelu = _gelu_tanh_numpy(reference_project)
    reference_output, output_type = _cpu_linear(
        reader, f"{prefix}.net.2.weight", reference_gelu,
    )
    reference_project = reference_project.reshape(residual.shape[0], len(sample_indices), -1)
    reference_gelu = reference_gelu.reshape(residual.shape[0], len(sample_indices), -1)
    reference_output = reference_output.reshape(residual.shape[0], len(sample_indices), VIDEO_DIM)

    cuda_project = np.asarray(capture["project_cuda"], dtype=np.float32)[:, sample_indices, :]
    cuda_gelu = np.asarray(capture["gelu_cuda"], dtype=np.float32)[:, sample_indices, :]
    cuda_output = np.asarray(capture["output_cuda"], dtype=np.float32)[:, sample_indices, :]
    gate_raw = np.asarray(capture["gate"], dtype=np.float32)
    if gate_raw.ndim != 3 or gate_raw.shape[0] != residual.shape[0] or gate_raw.shape[2] != VIDEO_DIM:
        raise ValueError(f"Unexpected video FFN gate shape: {gate_raw.shape}")
    if gate_raw.shape[1] == 1:
        # The timestep-derived FFN gate is shared across tokens and broadcast by
        # the production block; expand it only for the sampled-token comparison.
        selected_gate = np.broadcast_to(
            gate_raw, (gate_raw.shape[0], len(sample_indices), VIDEO_DIM)
        )
    elif gate_raw.shape[1] == token_count:
        selected_gate = gate_raw[:, sample_indices, :]
    else:
        raise ValueError(
            f"Video FFN gate token dimension must be 1 or {token_count}, got {gate_raw.shape[1]}"
        )
    reference_gate = (
        reference_table[5].reshape(1, 1, VIDEO_DIM)
        + reference_modulation[:, :, 5, :]
    )
    reference_gate = np.broadcast_to(
        reference_gate[:, :1, :], (residual.shape[0], len(sample_indices), VIDEO_DIM)
    )
    reference_update = reference_output * selected_gate
    selected_residual = residual[:, sample_indices, :]
    reference_residual = selected_residual + reference_update

    comparisons = [
        _compare("video timestep/AdaLN output", actual_modulation, reference_modulation, 2e-2, 2e-2),
        _compare("checkpoint video modulation table", actual_table, reference_table, 1e-6, 1e-6),
        _compare("video FFN RMSNorm + AdaLN input", actual_input, normalized, 3e-3, 3e-3),
        _compare("video FFN input projection (9 sampled tokens)", cuda_project, reference_project, 1e-3, 1e-3),
        _compare("video tanh GELU (9 sampled tokens)", cuda_gelu, reference_gelu, 1e-3, 1e-3),
        _compare("video FFN output projection (9 sampled tokens)", cuda_output, reference_output, 2e-2, 2e-2),
        _compare("independent video FFN gate (9 sampled tokens)", selected_gate, reference_gate, 2e-2, 2e-2),
        _compare("video gated FFN update (9 sampled tokens)", np.asarray(capture["gated_update_cuda"])[:, sample_indices, :], reference_update, 8e-2, 8e-2),
        _compare("video residual addition (9 sampled tokens)", np.asarray(capture["residual_out_cuda"])[:, sample_indices, :], reference_residual, 8e-2, 8e-2),
    ]
    progress.update_absolute(3)

    distributions = [
        ("residual input (all tokens)", residual),
        ("independently normalized FFN input (all tokens)", normalized),
        ("CUDA normalized FFN input (all tokens)", actual_input),
        ("CPU FFN projection (sampled tokens)", reference_project),
        ("CUDA FFN projection (sampled tokens)", cuda_project),
        ("CPU GELU (sampled tokens)", reference_gelu),
        ("CPU output projection (sampled tokens)", reference_output),
        ("CUDA output projection (sampled tokens)", cuda_output),
        ("independent gate (sampled tokens)", reference_gate),
        ("CPU gated update (sampled tokens)", reference_update),
        ("CPU residual output (sampled tokens)", reference_residual),
    ]
    lines = [
        "TEST B6.4 | independent CPU reference for final video FFN",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"TARGET: transformer_blocks.{block_index}.ff | distilled 19B AV transformer",
        f"LATENT INPUT: video={tuple(video_latent['samples'].shape)} | audio={tuple(audio_latent['samples'].shape)}",
        f"EXECUTION: real blocks 0..{block_index} streamed one at a time | captured block {block_index}",
        f"TIMESTEP: {float(timestep):.7g} normalized | AdaLN multiplier=1000 | RMSNorm eps={ACTIVATION_NORM_EPS:g}",
        f"MODULATION TABLE: GGUF {table_type} | logical shape={tuple(reference_table.shape)}",
        f"FFN WEIGHTS: projection={project_type} | output={output_type}",
        f"REFERENCE TOKENS: {len(sample_indices)}/{token_count} evenly spaced video tokens | indices={sample_indices.tolist()}",
        "CPU REFERENCE: GGUF payload decode + NumPy RMSNorm/AdaLN + NumPy matmul + tanh-GELU",
        "COMPARISONS (all-token normalization; FFN matrix references use the listed sampled tokens):",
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
    lines.append("PER-TOKEN RMS (sampled tokens):")
    lines.append("  " + _format_token_rms("residual input", residual, sample_indices))
    lines.append("  " + _format_token_rms("normalized FFN input", normalized, sample_indices))
    lines.append("  " + _format_token_rms("FFN output", reference_output, np.arange(len(sample_indices))))
    lines.append("  " + _format_token_rms("gated update", reference_update, np.arange(len(sample_indices))))
    passed = all(item[3] for item in comparisons)
    elapsed = (time.perf_counter() - started) * 1000.0
    lines.extend([
        f"CHECKS: {sum(int(item[3]) for item in comparisons)}/{len(comparisons)}",
        f"RESULT: {'PASS' if passed else 'FAIL'}",
        f"TOTAL B6.4 TIME: {elapsed:.3f} ms",
        "SCOPE: independently validates the block-47 video FFN normalization/AdaLN input, sampled Q3_K/Q5_K projections, tanh-GELU, gate, gated update and residual. Other attention stages and full-model numerical equivalence remain outside this test.",
        "",
        "STREAMED PREFIX EXECUTION:",
        base_report,
    ])
    report = "\n".join(lines)
    progress.update_absolute(4)
    print(
        f"[LTX-2 BETA B6.4] block={block_index} | sampled_tokens={len(sample_indices)} | "
        f"checks={sum(int(item[3]) for item in comparisons)}/{len(comparisons)} | "
        f"{'PASS' if passed else 'FAIL'} | total={elapsed:.1f}ms"
    )
    del reader
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(report)
    return report


class LTX2VideoFFNReferenceProbe:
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
            raise RuntimeError("B6.4 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b64(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning,
        )
        return {"ui": {"text": [report]}, "result": (report,)}
