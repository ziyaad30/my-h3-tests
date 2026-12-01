"""B8: official 8-step LTX-2 distilled AV Euler sampler."""
from __future__ import annotations

import torch

from .output_probe import run_b7


DISTILLED_SIGMAS = (
    1.0, 0.99375, 0.9875, 0.98125, 0.975,
    0.909375, 0.725, 0.421875, 0.0,
)


def _initial_noise(template, generator, label, rank, channels):
    if not isinstance(template, dict) or "samples" not in template:
        raise TypeError(f"{label} must be a ComfyUI LATENT dictionary")
    source = template["samples"]
    if not isinstance(source, torch.Tensor) or source.ndim != rank:
        raise ValueError(f"{label}.samples must be rank {rank}")
    if source.shape[1] != channels:
        raise ValueError(f"{label}.samples must have {channels} channels")
    if not torch.isfinite(source).all():
        raise ValueError(f"{label}.samples contains NaN or Inf")
    noise = torch.randn(
        tuple(source.shape), generator=generator, device="cuda", dtype=torch.float32
    )
    return {**template, "samples": noise.to(dtype=source.dtype)}


def _euler_step(sample, denoised, sigma, sigma_next):
    if sigma <= 0.0:
        raise ValueError("Current sigma must be positive")
    if sample.shape != denoised.shape:
        raise ValueError(
            f"Model output {tuple(denoised.shape)} != sample {tuple(sample.shape)}"
        )
    x = sample.to(torch.float32)
    x0 = denoised.to(torch.float32)
    # Official LTX-2 EulerDiffusionStep; model output is denoised x0.
    result = x + ((x - x0) / float(sigma)) * (float(sigma_next) - float(sigma))
    if not torch.isfinite(result).all():
        raise RuntimeError("Euler update produced NaN or Inf")
    return result.to(sample.dtype)


def run_b8(checkpoint, video_template, audio_template, video_context, audio_context,
           attention_mask, seed, frame_rate, causal_temporal_positioning):
    if not torch.cuda.is_available():
        raise RuntimeError("B8 requires CUDA; CPU fallback is disabled")
    if video_template["samples"].shape[0] != audio_template["samples"].shape[0]:
        raise ValueError("Video and audio latent batch sizes must match")

    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(seed))
    video = _initial_noise(video_template, generator, "video_latent", 5, 128)
    audio = _initial_noise(audio_template, generator, "audio_latent", 4, 8)

    from comfy.utils import ProgressBar
    progress = ProgressBar(len(DISTILLED_SIGMAS) - 1)

    for index, (sigma, sigma_next) in enumerate(zip(DISTILLED_SIGMAS[:-1], DISTILLED_SIGMAS[1:])):
        video_prediction, audio_prediction, _ = run_b7(
            checkpoint, video, audio, video_context, audio_context, attention_mask,
            sigma, frame_rate, causal_temporal_positioning, quiet=True,
        )
        video = {
            **video,
            "samples": _euler_step(video["samples"], video_prediction["samples"], sigma, sigma_next),
        }
        audio = {
            **audio,
            "samples": _euler_step(audio["samples"], audio_prediction["samples"], sigma, sigma_next),
        }
        del video_prediction, audio_prediction
        torch.cuda.empty_cache()
        progress.update_absolute(index + 1)

    report = "\n".join((
        "TEST B8 | LTX-2 distilled AV Euler sampler",
        "SCHEDULE: official distilled 8-step sigma schedule",
        f"SEED: {int(seed)} | STEPS: {len(DISTILLED_SIGMAS) - 1}",
        f"VIDEO: {tuple(video['samples'].shape)} | AUDIO: {tuple(audio['samples'].shape)}",
        "RESULT: COMPLETE | VAE decode is next",
    ))
    print(
        f"[LTX-2 BETA B8] 8/8 steps | seed={int(seed)} "
        f"| video={tuple(video['samples'].shape)} | audio={tuple(audio['samples'].shape)}"
    )
    return video, audio, report


class LTX2AVDistilledSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .dense_probe import _gguf_file_choices
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {"required": {
            "checkpoint": (choices,),
            "video_latent_template": ("LATENT",),
            "audio_latent_template": ("LATENT",),
            "video_context": ("LTX2_VIDEO_CONTEXT",),
            "audio_context": ("LTX2_AUDIO_CONTEXT",),
            "attention_mask": ("LTX2_ATTENTION_MASK",),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "report")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Beta/Generation"
    OUTPUT_NODE = True

    def sample(self, checkpoint, video_latent_template, audio_latent_template,
               video_context, audio_context, attention_mask, seed, frame_rate,
               causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B8 could not find a GGUF checkpoint in diffusion_models.")
        video, audio, report = run_b8(
            checkpoint, video_latent_template, audio_latent_template,
            video_context, audio_context, attention_mask, seed, frame_rate,
            causal_temporal_positioning,
        )
        return {"ui": {"text": [report]}, "result": (video, audio, report)}
