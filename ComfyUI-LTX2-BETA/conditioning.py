"""Build standard ComfyUI CONDITIONING from LTX-2 AV connector outputs."""
from __future__ import annotations

import torch

from .gemma_encoder import GEMMA_HIDDEN


def build_av_conditioning(video: torch.Tensor, audio: torch.Tensor, attention_mask: torch.Tensor):
    """Return the standard [[context, metadata]] ComfyUI conditioning object.

    LTXAVModel expects video and audio text contexts concatenated on the feature
    axis. Its context preparation splits the last dimension into the configured
    video and audio context widths. The attention mask is carried in the normal
    CONDITIONING metadata dictionary.
    """
    if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
        raise TypeError("Video and audio contexts must be torch tensors")
    if video.ndim != 3 or audio.ndim != 3:
        raise ValueError(
            f"Expected video/audio contexts [B,T,D], got {tuple(video.shape)} and {tuple(audio.shape)}"
        )
    if video.shape != audio.shape:
        raise ValueError(
            f"Video/audio context shapes must match, got {tuple(video.shape)} and {tuple(audio.shape)}"
        )
    if video.shape[-1] != GEMMA_HIDDEN:
        raise ValueError(f"Video context width {video.shape[-1]}; expected {GEMMA_HIDDEN}")
    if audio.shape[-1] != GEMMA_HIDDEN:
        raise ValueError(f"Audio context width {audio.shape[-1]}; expected {GEMMA_HIDDEN}")
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise ValueError("AV contexts contain NaN or Inf")

    expected_mask_shape = tuple(video.shape[:2])
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("Attention mask must be a torch tensor")
    if tuple(attention_mask.shape) != expected_mask_shape:
        raise ValueError(
            f"Attention mask shape {tuple(attention_mask.shape)}; expected {expected_mask_shape}"
        )
    if attention_mask.dtype != torch.bool:
        raise TypeError(f"Attention mask must be boolean, got {attention_mask.dtype}")

    # Standard ComfyUI LTX text encoders return float32 conditioning tensors.
    # Keep this CPU-resident; the model manages device placement downstream.
    context = torch.cat((video, audio), dim=-1).to(
        device="cpu", dtype=torch.float32
    ).contiguous()
    mask = attention_mask.to(device="cpu", dtype=torch.bool).contiguous()

    expected_context_shape = (
        video.shape[0], video.shape[1], GEMMA_HIDDEN * 2
    )
    if tuple(context.shape) != expected_context_shape:
        raise RuntimeError(
            f"Combined AV context shape {tuple(context.shape)}; expected {expected_context_shape}"
        )
    if not torch.isfinite(context).all():
        raise RuntimeError("Combined AV conditioning contains NaN or Inf")
    if tuple(mask.shape) != tuple(context.shape[:2]):
        raise RuntimeError("Conditioning mask does not align with combined AV context")

    conditioning = [[context, {"attention_mask": mask}]]
    valid_tokens = int(mask.sum().item())
    total_tokens = mask.numel()
    print(
        "[LTX-2 BETA B2.0] Standard CONDITIONING built | "
        f"context={tuple(context.shape)} | dtype={context.dtype} | "
        f"mask={tuple(mask.shape)} | valid={valid_tokens}/{total_tokens} | "
        f"finite=True | device={context.device}"
    )
    return conditioning
