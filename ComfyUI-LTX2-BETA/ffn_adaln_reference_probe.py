"""B6.2: independent CPU reference for block-4 audio FFN AdaLN and gate."""
from __future__ import annotations

import gc
import os
import time
import numpy as np
import torch
from comfy.utils import ProgressBar
from .adaln_reference_probe import _reference_branch
from .av_block import AUDIO_DIM, _dense_array
from .av_latent_probe import run_b51
from .dense_probe import _resolve_gguf
from .gguf_reader import GGUFReader

def _stats(value):
    x = np.asarray(value, dtype=np.float32)
    return {
        "shape": tuple(x.shape),
        "rms": float(np.sqrt(np.mean(np.square(x), dtype=np.float64))),
        "mean": float(np.mean(x, dtype=np.float64)),
        "std": float(np.std(x, dtype=np.float64)),
        "max_abs": float(np.max(np.abs(x))) if x.size else 0.0,
        "p99_abs": float(np.quantile(np.abs(x), 0.99)) if x.size else 0.0,
    }

def _compare(name, actual, expected, rtol=2e-2, atol=2e-2):
    a = np.asarray(actual, dtype=np.float32)
    e = np.asarray(expected, dtype=np.float32)
    if a.shape != e.shape:
        raise ValueError(f"{name}: shape mismatch {a.shape} vs {e.shape}")
    delta = np.abs(a - e)
    max_abs = float(delta.max()) if delta.size else 0.0
    denom = np.maximum(np.abs(e), np.float32(1e-6))
    max_rel = float((delta / denom).max()) if delta.size else 0.0
    return name, max_abs, max_rel, bool(np.allclose(a, e, rtol=rtol, atol=atol))

def run_b62(checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B6.2 requires CUDA; CPU-only fallback is disabled")
    block_index = 4
    started = time.perf_counter()
    progress = ProgressBar(3)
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
    required = {"audio_timestep_modulation", "audio_scale_shift_table",
                "audio_ffn_gate_actual", "gate"}
    missing = sorted(required.difference(capture))
    if missing:
        raise RuntimeError(f"B6.2 missing captured gate inputs: {missing}")

    reference_modulation = _reference_branch(
        reader, "audio_adaln_single", AUDIO_DIM, 6, float(timestep), 1000.0
    ).numpy()
    actual_modulation = capture["audio_timestep_modulation"]
    table, table_dims, table_type = _dense_array(
        reader, f"transformer_blocks.{block_index}.audio_scale_shift_table"
    )
    if table_dims != (AUDIO_DIM, 6):
        raise ValueError(f"Audio modulation table has dimensions {table_dims}, expected {(AUDIO_DIM, 6)}")
    reference_table = table.numpy().reshape(6, AUDIO_DIM)
    reference_gate = reference_table[5].reshape(1, 1, AUDIO_DIM) + reference_modulation[:, :, 5, :]
    actual_gate = capture["audio_ffn_gate_actual"]
    captured_gate = capture["gate"]
    progress.update_absolute(2)

    comparisons = [
        _compare("audio timestep/AdaLN output", actual_modulation, reference_modulation),
        _compare("checkpoint audio modulation table", capture["audio_scale_shift_table"], reference_table),
        _compare("FFN gate from independent CPU operands", actual_gate, reference_gate),
        _compare("captured gate consistency", captured_gate, actual_gate, rtol=1e-6, atol=1e-6),
    ]
    output_projection = np.asarray(capture["output_cuda"], dtype=np.float32)
    gated_update = np.asarray(capture["gated_update_cuda"], dtype=np.float32)
    if output_projection.ndim != 3 or actual_gate.shape != (output_projection.shape[0], 1, AUDIO_DIM):
        raise ValueError(f"Unexpected FFN output/gate shapes: {output_projection.shape}, {actual_gate.shape}")
    broadcast_gate = np.broadcast_to(actual_gate, output_projection.shape)
    corr = float(np.corrcoef(output_projection.reshape(-1), broadcast_gate.reshape(-1))[0, 1])
    progress.update_absolute(3)
    elapsed = (time.perf_counter() - started) * 1000.0
    passed = all(item[3] for item in comparisons)
    lines = [
        "TEST B6.2 | independent CPU reference for audio FFN AdaLN and gate",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"TARGET: transformer_blocks.{block_index}.audio_ff | distilled 19B AV transformer",
        f"LATENT INPUT: video={tuple(video_latent['samples'].shape)} | audio={tuple(audio_latent['samples'].shape)}",
        f"EXECUTION: real blocks 0..{block_index} streamed one at a time | captured block {block_index}",
        f"TIMESTEP: {float(timestep):.7g} normalized | audio AdaLN multiplier=1000",
        "REFERENCE: independent CPU GGUF dense payload + NumPy matmul + CPU SiLU",
        f"MODULATION TABLE: GGUF F32/BF16={table_type} | logical shape={tuple(reference_table.shape)}",
        "COMPARISONS (rtol=0.02, atol=0.02 except captured-gate identity):",
    ]
    for name, max_abs, max_rel, ok in comparisons:
        lines.append(f"{name}: max_abs={max_abs:.9g} | max_rel={max_rel:.9g} | {'PASS' if ok else 'FAIL'}")
    lines.extend([
        "GATE / UPDATE DISTRIBUTIONS (RMS | mean | std | max_abs | p99_abs):",
        f"  timestep modulation: {_stats(actual_modulation)}",
        f"  table row 5: {_stats(reference_table[5])}",
        f"  final gate: {_stats(actual_gate)}",
        f"  FFN output: {_stats(output_projection)}",
        f"  gated update: {_stats(gated_update)}",
        f"OUTPUT/GATE ELEMENTWISE CORRELATION: {corr:.8g}",
        f"CHECKS: {sum(int(x[3]) for x in comparisons)}/{len(comparisons)}",
        f"RESULT: {'PASS' if passed else 'FAIL'}",
        f"TOTAL B6.2 TIME: {elapsed:.3f} ms",
        "SCOPE: independently validates block-4 audio timestep/AdaLN output, checkpoint modulation table, final FFN gate and captured gate consistency. It does not validate attention, the full transformer, sampler, final projection or VAE.",
        "",
        "STREAMED PREFIX EXECUTION:",
        base_report,
    ])
    report = "\n".join(lines)
    print(f"[LTX-2 BETA B6.2] block={block_index} | checks={sum(int(x[3]) for x in comparisons)}/4 | {'PASS' if passed else 'FAIL'}")
    del reader
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(report)
    return report

class LTX2AudioFFNAdaLNReferenceProbe:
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
    def run(self, checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B6.2 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b62(checkpoint, video_latent, audio_latent, video_context, audio_context,
                         attention_mask, timestep, frame_rate, causal_temporal_positioning)
        return {"ui": {"text": [report]}, "result": (report,)}

NODE_CLASS_MAPPINGS = {"LTX2AudioFFNAdaLNReferenceProbe": LTX2AudioFFNAdaLNReferenceProbe}
