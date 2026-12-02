"""B8: LTX-2 distilled AV Euler sampler with velocity-to-x0 conversion."""
from __future__ import annotations

import torch

from .output_probe import run_b7


# Official LTX-2 distilled reference schedule (8 denoising steps).
DISTILLED_SIGMAS = (
    1.0, 0.99375, 0.9875, 0.98125, 0.975,
    0.909375, 0.725, 0.421875, 0.0,
)


def _sigma_schedule(steps):
    steps = int(steps)
    if not 1 <= steps <= 50:
        raise ValueError("steps must be between 1 and 50")
    if steps == 8:
        return DISTILLED_SIGMAS

    # Resample the official distilled curve. Eight steps remains byte-for-byte
    # identical to the published schedule; other counts are derived schedules.
    segments = len(DISTILLED_SIGMAS) - 1
    values = []
    for i in range(steps + 1):
        position = (i / steps) * segments
        left = min(int(position), segments)
        right = min(left + 1, segments)
        fraction = position - left
        value = (
            DISTILLED_SIGMAS[left] * (1.0 - fraction)
            + DISTILLED_SIGMAS[right] * fraction
        )
        values.append(float(value))
    values[0] = DISTILLED_SIGMAS[0]
    values[-1] = DISTILLED_SIGMAS[-1]
    return tuple(values)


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


def _velocity_to_denoised(sample, velocity, sigma):
    """LTX-2 X0Model conversion: x0 = x_sigma - sigma * velocity."""
    if sigma < 0.0:
        raise ValueError("Sigma cannot be negative")
    if sample.shape != velocity.shape:
        raise ValueError(
            f"Model velocity {tuple(velocity.shape)} != sample {tuple(sample.shape)}"
        )
    x0 = (
        sample.to(torch.float32)
        - velocity.to(torch.float32) * float(sigma)
    ).to(sample.dtype)
    if not torch.isfinite(x0).all():
        raise RuntimeError("Velocity-to-denoised conversion produced NaN or Inf")
    return x0


def _euler_step(sample, denoised, sigma, sigma_next):
    if sigma <= 0.0:
        raise ValueError("Current sigma must be positive")
    if sample.shape != denoised.shape:
        raise ValueError(
            f"Denoised output {tuple(denoised.shape)} != sample {tuple(sample.shape)}"
        )
    # Official LTX-2 EulerDiffusionStep, operating on the denoised x0 estimate.
    x = sample.to(torch.float32)
    x0 = denoised.to(torch.float32)
    velocity = (x - x0) / float(sigma)
    result = x + velocity * (float(sigma_next) - float(sigma))
    if not torch.isfinite(result).all():
        raise RuntimeError("Euler update produced NaN or Inf")
    return result.to(sample.dtype)


def run_b8(checkpoint, video_template, audio_template, video_context, audio_context,
           attention_mask, seed, steps, frame_rate, causal_temporal_positioning, attention_backend="Auto"):
    if not torch.cuda.is_available():
        raise RuntimeError("B8 requires CUDA; CPU fallback is disabled")
    if video_template["samples"].shape[0] != audio_template["samples"].shape[0]:
        raise ValueError("Video and audio latent batch sizes must match")

    sigmas = _sigma_schedule(steps)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(seed))
    video = _initial_noise(video_template, generator, "video_latent", 5, 128)
    audio = _initial_noise(audio_template, generator, "audio_latent", 4, 8)

    from comfy.utils import ProgressBar
    total_blocks = 48
    progress = ProgressBar(total_blocks * int(steps))

    for index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        def update_block_progress(block_index):
            progress.update_absolute(index * total_blocks + (block_index + 1))

        video_velocity, audio_velocity, _ = run_b7(
            checkpoint, video, audio, video_context, audio_context, attention_mask,
            sigma, frame_rate, causal_temporal_positioning, quiet=True,
            progress_callback=update_block_progress, attention_backend=attention_backend,
        )

        # B7 returns the transformer's raw velocity prediction, not x0.
        video_x0 = _velocity_to_denoised(
            video["samples"], video_velocity["samples"], sigma
        )
        audio_x0 = _velocity_to_denoised(
            audio["samples"], audio_velocity["samples"], sigma
        )
        video = {
            **video,
            "samples": _euler_step(video["samples"], video_x0, sigma, sigma_next),
        }
        audio = {
            **audio,
            "samples": _euler_step(audio["samples"], audio_x0, sigma, sigma_next),
        }
        del video_velocity, audio_velocity, video_x0, audio_x0
        torch.cuda.empty_cache()

    schedule_label = (
        "OFFICIAL DISTILLED 8-STEP SIGMAS"
        if int(steps) == 8 else
        f"OFFICIAL DISTILLED SIGMA CURVE RESAMPLED TO {int(steps)} STEPS"
    )
    report = "\n".join((
        "TEST B8 | LTX-2 distilled AV Euler sampler",
        f"SCHEDULE: {schedule_label}",
        f"SEED: {int(seed)} | STEPS: {int(steps)}",
        "PREDICTION: transformer velocity -> X0 -> Euler",
        f"VIDEO: {tuple(video['samples'].shape)} | AUDIO: {tuple(audio['samples'].shape)}",
        "RESULT: COMPLETE | VAE decode pending",
    ))
    print(
        f"[LTX-2 BETA B8] {int(steps)}/{int(steps)} steps | seed={int(seed)} "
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
            "steps": ("INT", {"min": 1, "max": 50}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
            "attention_backend": (["Auto", "PyTorch SDPA", "xFormers"],),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "report")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Beta/Generation"
    OUTPUT_NODE = True

    def sample(self, checkpoint, video_latent_template, audio_latent_template,
               video_context, audio_context, attention_mask, seed, steps, frame_rate,
               causal_temporal_positioning, attention_backend):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B8 could not find a GGUF checkpoint in diffusion_models.")
        video, audio, report = run_b8(
            checkpoint, video_latent_template, audio_latent_template,
            video_context, audio_context, attention_mask, seed, steps, frame_rate,
            causal_temporal_positioning, attention_backend=attention_backend,
        )
        return {"ui": {"text": [report]}, "result": (video, audio, report)}
