"""B5.3: independent CPU reference for real latent patchification and projections."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .av_block import AUDIO_DIM, VIDEO_DIM, GGUFBlockWeights, _dense_array
from .av_latent_probe import _patchify, _samples
from .dense_probe import _resolve_gguf
from .gguf_reader import GGUFReader


def _numpy_patchify(video, audio, causal):
    video_array = video.detach().cpu().float().contiguous().numpy()
    audio_array = audio.detach().cpu().float().contiguous().numpy()
    batch, channels, frames, height, width = video_array.shape
    audio_batch, audio_channels, audio_frames, audio_frequency = audio_array.shape
    if batch != audio_batch:
        raise ValueError("Video and audio latent batch sizes must match")
    if channels != 128 or audio_channels != 8 or audio_frequency != 16:
        raise ValueError("Expected video [B,128,F,H,W] and audio [B,8,T,16] latents")

    video_tokens = np.transpose(video_array, (0, 2, 3, 4, 1)).reshape(
        batch, frames * height * width, channels
    ).copy()
    audio_tokens = np.transpose(audio_array, (0, 2, 1, 3)).reshape(
        batch, audio_frames, audio_channels * audio_frequency
    ).copy()

    grid = np.stack(
        np.meshgrid(
            np.arange(frames, dtype=np.int64),
            np.arange(height, dtype=np.int64),
            np.arange(width, dtype=np.int64),
            indexing="ij",
        ),
        axis=0,
    ).reshape(3, -1)
    video_start = np.broadcast_to(grid[None], (batch, 3, grid.shape[-1])).copy()
    video_end = video_start + 1
    video_coords = np.stack((video_start, video_end), axis=-1).astype(np.float32)
    video_coords *= np.asarray((8, 32, 32), dtype=np.float32).reshape(1, 3, 1, 1)
    if causal:
        video_coords[:, 0] = np.maximum(video_coords[:, 0] + 1.0 - 8.0, 0.0)

    audio_indices = np.arange(audio_frames, dtype=np.float32)
    audio_start = np.maximum(audio_indices * 4.0 + 1.0 - 4.0, 0.0) * (160.0 / 16000.0)
    audio_end_indices = audio_indices + 1.0
    audio_end = np.maximum(audio_end_indices * 4.0 + 1.0 - 4.0, 0.0) * (160.0 / 16000.0)
    audio_coords = np.stack((audio_start, audio_end), axis=-1).reshape(1, 1, audio_frames, 2)
    audio_coords = np.broadcast_to(audio_coords, (batch, 1, audio_frames, 2)).copy()
    return video_tokens, audio_tokens, video_coords, audio_coords


def _cpu_dense_projection(reader, name, inputs, in_features, out_features):
    weight, dims, kind = _dense_array(reader, name)
    if kind not in ("F32", "BF16") or dims != (in_features, out_features):
        raise ValueError(
            f"{name}: B5.3 CPU reference requires dense GGUF [{in_features},{out_features}], "
            f"found {kind} {list(dims)}"
        )
    bias_name = name[:-6] + "bias"
    bias, bias_dims, bias_kind = _dense_array(reader, bias_name)
    if bias_kind not in ("F32", "BF16") or bias_dims != (out_features,):
        raise ValueError(
            f"{bias_name}: expected dense bias [{out_features}], "
            f"found {bias_kind} {list(bias_dims)}"
        )
    matrix = weight.detach().cpu().numpy().reshape(out_features, in_features)
    vector = bias.detach().cpu().numpy().reshape(1, out_features)
    result = inputs @ matrix.T
    result += vector
    return np.asarray(result, dtype=np.float32)


def _difference(actual, reference):
    delta = np.abs(actual.astype(np.float32, copy=False) - reference.astype(np.float32, copy=False))
    max_abs = float(delta.max()) if delta.size else 0.0
    denominator = np.maximum(np.abs(reference), 1e-6)
    max_rel = float((delta / denominator).max()) if delta.size else 0.0
    return max_abs, max_rel


def run_b53(checkpoint, block_index, video_latent, audio_latent, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B5.3 requires CUDA for production-path comparison; CPU-only fallback is disabled")
    if not 0 <= int(block_index) < 48:
        raise ValueError("Block index must be in the checkpoint range 0..47")

    video = _samples(video_latent, "video_latent", 5, 128)
    audio = _samples(audio_latent, "audio_latent", 4, 8)
    if audio.shape[0] != video.shape[0] or audio.shape[-1] != 16:
        raise ValueError("Audio latent must be [B,8,T,16] with matching video batch")

    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    started = time.perf_counter()

    # Production patchifier implementation, run on CPU so its output can be
    # compared directly with the separate NumPy layout/coordinate reference.
    video_tokens, audio_tokens, video_coords, audio_coords = _patchify(
        video.detach().cpu().float(), audio.detach().cpu().float(), bool(causal_temporal_positioning)
    )
    ref_video, ref_audio, ref_video_coords, ref_audio_coords = _numpy_patchify(
        video, audio, bool(causal_temporal_positioning)
    )

    video_patch_error = _difference(video_tokens.detach().cpu().numpy(), ref_video)
    audio_patch_error = _difference(audio_tokens.detach().cpu().numpy(), ref_audio)
    video_coord_error = _difference(video_coords.detach().cpu().numpy(), ref_video_coords)
    audio_coord_error = _difference(audio_coords.detach().cpu().numpy(), ref_audio_coords)

    if not np.array_equal(video_tokens.detach().cpu().numpy(), ref_video):
        raise RuntimeError(f"Video patchification differs from independent NumPy layout: max_abs={video_patch_error[0]:.9g}")
    if not np.array_equal(audio_tokens.detach().cpu().numpy(), ref_audio):
        raise RuntimeError(f"Audio patchification differs from independent NumPy layout: max_abs={audio_patch_error[0]:.9g}")
    if not np.allclose(video_coords.detach().cpu().numpy(), ref_video_coords, rtol=0.0, atol=1e-7):
        raise RuntimeError(f"Video coordinates differ from independent NumPy reference: max_abs={video_coord_error[0]:.9g}")
    if not np.allclose(audio_coords.detach().cpu().numpy(), ref_audio_coords, rtol=0.0, atol=1e-7):
        raise RuntimeError(f"Audio coordinates differ from independent NumPy reference: max_abs={audio_coord_error[0]:.9g}")

    weights = GGUFBlockWeights(reader, int(block_index))
    video_input = torch.from_numpy(ref_video).to(device="cuda", dtype=torch.float32)
    audio_input = torch.from_numpy(ref_audio).to(device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        video_actual = weights.global_linear(
            "patchify_proj.weight", video_input, 128, VIDEO_DIM
        ).detach().cpu().numpy()
        audio_actual = weights.global_linear(
            "audio_patchify_proj.weight", audio_input, 128, AUDIO_DIM
        ).detach().cpu().numpy()

    video_reference = _cpu_dense_projection(
        reader, "patchify_proj.weight", ref_video, 128, VIDEO_DIM
    )
    audio_reference = _cpu_dense_projection(
        reader, "audio_patchify_proj.weight", ref_audio, 128, AUDIO_DIM
    )
    video_projection_error = _difference(video_actual, video_reference)
    audio_projection_error = _difference(audio_actual, audio_reference)
    video_pass = bool(np.allclose(video_actual, video_reference, rtol=0.02, atol=0.02))
    audio_pass = bool(np.allclose(audio_actual, audio_reference, rtol=0.02, atol=0.02))

    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000.0
    passed = video_pass and audio_pass
    lines = [
        "TEST B5.3 | independent CPU reference for latent patchify + projection",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"BLOCK CONFIG: block={int(block_index)} | transformer blocks=48",
        f"VIDEO LATENT: {tuple(video.shape)} -> tokens={tuple(video_tokens.shape)}",
        f"AUDIO LATENT: {tuple(audio.shape)} -> tokens={tuple(audio_tokens.shape)}",
        f"VIDEO CAUSAL COORDINATE FIX: {bool(causal_temporal_positioning)}",
        "PATCHIFY REFERENCE: independent NumPy transpose/reshape + coordinate construction",
        f"VIDEO PATCHIFY: max_abs={video_patch_error[0]:.9g} | exact={np.array_equal(video_tokens.detach().cpu().numpy(), ref_video)} | PASS",
        f"AUDIO PATCHIFY: max_abs={audio_patch_error[0]:.9g} | exact={np.array_equal(audio_tokens.detach().cpu().numpy(), ref_audio)} | PASS",
        f"VIDEO COORDINATES: max_abs={video_coord_error[0]:.9g} | tolerance=1e-7 | PASS",
        f"AUDIO COORDINATES: max_abs={audio_coord_error[0]:.9g} | tolerance=1e-7 | PASS",
        "PROJECTION REFERENCE: independent CPU GGUF dense-payload decode + NumPy matrix multiply + stored bias",
        f"VIDEO PATCHIFY PROJECTION: output={tuple(video_actual.shape)} | max_abs={video_projection_error[0]:.9g} | max_rel={video_projection_error[1]:.9g} | {'PASS' if video_pass else 'FAIL'}",
        f"AUDIO PATCHIFY PROJECTION: output={tuple(audio_actual.shape)} | max_abs={audio_projection_error[0]:.9g} | max_rel={audio_projection_error[1]:.9g} | {'PASS' if audio_pass else 'FAIL'}",
        "PROJECTION TOLERANCE: rtol=0.02, atol=0.02",
        f"PATCHIFY CHECKS: 4/4 | PROJECTION CHECKS: {int(video_pass)+int(audio_pass)}/2",
        f"TOTAL B5.3 TIME: {elapsed:.3f} ms",
        f"RESULT: {'PASS' if passed else 'FAIL'}",
        "SCOPE: video/audio latent patchification, latent coordinate generation and the two patchify projections only; AdaLN, RoPE application, attention, FFNs and full AV block are not numerically validated by B5.3.",
    ]
    report = "\n".join(lines)
    print(f"[LTX-2 BETA B5.3] patchify=4/4 | projections={int(video_pass)+int(audio_pass)}/2 | total={elapsed:.1f}ms")
    del weights, reader, video_input, audio_input, video_actual, audio_actual
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(report)
    return report


class LTX2LatentPatchifyReferenceProbe:
    @classmethod
    def INPUT_TYPES(cls):
        from .dense_probe import _gguf_file_choices
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {"required": {
            "checkpoint": (choices,),
            "block_index": ("INT", {"default": 10, "min": 0, "max": 47}),
            "video_latent": ("LATENT",),
            "audio_latent": ("LATENT",),
            "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, checkpoint, block_index, video_latent, audio_latent, causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B5.3 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b53(checkpoint, block_index, video_latent, audio_latent, causal_temporal_positioning)
        return {"ui": {"text": [report]}, "result": (report,)}
