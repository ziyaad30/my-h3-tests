"""Prototype utilities for splitting and rejoining joint H3 latent streams.

The tail selector keeps video and audio context aligned using H3's temporal
position-grid convention. It does not perform denoising or claim to implement
continuation conditioning by itself.
"""
from __future__ import annotations

import math
import torch

_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
_FRAME_RESCALE = 5.0 / 3.0
_DEFAULT_FPS = 24.0
_AUDIO_LATENTS_PER_SECOND = 40.0


def _samples(value, label):
    if not isinstance(value, dict) or "samples" not in value:
        raise TypeError(f"{label} must be a ComfyUI LATENT dictionary with 'samples'.")
    tensor = value["samples"]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} samples must be a torch.Tensor.")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{label} contains NaN or Inf.")
    return tensor


class H3LatentTail_prototype:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_latent": ("LATENT",),
                "audio_latent": ("LATENT",),
                "video_context_latents": ("INT", {"default": 2, "min": 1, "max": 1000}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT", "LATENT", "LATENT")
    RETURN_NAMES = ("video_prefix", "audio_prefix", "video_context", "audio_context")
    FUNCTION = "split"
    CATEGORY = "MiniMax H3/Prototype"
    TITLE = "H3 Latent Tail_prototype"

    def split(self, video_latent, audio_latent, video_context_latents, fps):
        video = _samples(video_latent, "video_latent")
        audio = _samples(audio_latent, "audio_latent")

        if video.ndim != 5 or tuple(video.shape[:2]) != (1, 24):
            raise ValueError(f"Expected video latent [1,24,T,H,W], got {tuple(video.shape)}.")
        if audio.ndim != 4 or tuple(audio.shape[:3]) != (1, 32, 2):
            raise ValueError(f"Expected audio latent [1,32,2,T], got {tuple(audio.shape)}.")
        if video.shape[-2] % 2 or video.shape[-1] % 2:
            raise ValueError("Video latent spatial dimensions must be even for H3 patchification.")
        if not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError("fps must be a positive finite number.")

        video_t = int(video.shape[2])
        audio_t = int(audio.shape[3])
        context_video_t = int(video_context_latents)
        if context_video_t >= video_t:
            raise ValueError(
                f"video_context_latents ({context_video_t}) must be smaller than "
                f"the source video latent length ({video_t}) so a prefix remains."
            )

        # H3 video temporal position spans follow FRAME_PER_TOKEN and
        # FRAME_RESCALE. One audio latent time step is 1/40 second.
        start_index = video_t - context_video_t
        frame_span_sum = sum(
            _FRAME_PER_TOKEN[index % len(_FRAME_PER_TOKEN)]
            for index in range(start_index, video_t)
        )
        # The video RoPE grid advances by FRAME_RESCALE * FRAME_PER_TOKEN;
        # the audio grid advances one position per audio latent. Match those
        # units directly (the full audio stream is independently sized at 40 Hz).
        audio_context_t = int(round(
            _FRAME_RESCALE * frame_span_sum * (_DEFAULT_FPS / float(fps))
        ))
        if audio_context_t < 1 or audio_context_t >= audio_t:
            raise ValueError(
                f"Derived audio context length {audio_context_t} is invalid for "
                f"source audio latent length {audio_t}. Check FPS and video latent shape."
            )

        video_prefix = video[:, :, :start_index].contiguous()
        video_context = video[:, :, start_index:].contiguous()
        audio_prefix_t = audio_t - audio_context_t
        audio_prefix = audio[:, :, :, :audio_prefix_t].contiguous()
        audio_context = audio[:, :, :, audio_prefix_t:].contiguous()
        video_time_offset = _FRAME_RESCALE * sum(
            _FRAME_PER_TOKEN[index % len(_FRAME_PER_TOKEN)]
            for index in range(start_index)
        ) * (_DEFAULT_FPS / float(fps))

        print(
            "[H3 Latent Tail_prototype] Split aligned context: "
            f"video prefix={tuple(video_prefix.shape)}, "
            f"video context={tuple(video_context.shape)}, "
            f"audio prefix={tuple(audio_prefix.shape)}, "
            f"audio context={tuple(audio_context.shape)} "
            f"(FPS={float(fps):g}).",
            flush=True,
        )
        return (
            {"samples": video_prefix},
            {"samples": audio_prefix},
            {"samples": video_context, "h3_video_frame_offset": start_index,
             "h3_video_time_offset": video_time_offset},
            {"samples": audio_context, "h3_audio_frame_offset": audio_prefix_t},
        )


class H3LatentMerge_prototype:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_prefix": ("LATENT",),
                "audio_prefix": ("LATENT",),
                "video_extension": ("LATENT",),
                "audio_extension": ("LATENT",),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "merge"
    CATEGORY = "MiniMax H3/Prototype"
    TITLE = "H3 Latent Merge_prototype"

    def merge(self, video_prefix, audio_prefix, video_extension, audio_extension):
        vp = _samples(video_prefix, "video_prefix")
        ap = _samples(audio_prefix, "audio_prefix")
        ve = _samples(video_extension, "video_extension")
        ae = _samples(audio_extension, "audio_extension")

        if vp.ndim != 5 or ve.ndim != 5 or tuple(vp.shape[:2]) != (1, 24) or tuple(ve.shape[:2]) != (1, 24):
            raise ValueError("Video prefix and extension must both be [1,24,T,H,W].")
        if vp.shape[3:] != ve.shape[3:]:
            raise ValueError("Video prefix and extension spatial latent dimensions differ.")
        if ap.ndim != 4 or ae.ndim != 4 or tuple(ap.shape[:3]) != (1, 32, 2) or tuple(ae.shape[:3]) != (1, 32, 2):
            raise ValueError("Audio prefix and extension must both be [1,32,2,T].")

        video = torch.cat((vp, ve), dim=2).contiguous()
        audio = torch.cat((ap, ae), dim=3).contiguous()
        print(
            "[H3 Latent Merge_prototype] Joined prefix and generated continuation: "
            f"video={tuple(video.shape)}, audio={tuple(audio.shape)}.",
            flush=True,
        )
        return ({"samples": video}, {"samples": audio})
