"""B8 I2V: isolated LTX-2 distilled AV sampler with ComfyUI noise-mask support."""
from __future__ import annotations

import torch

from .output_probe import run_b7
from .sampler_probe import (
    _sigma_schedule,
    _initial_noise,
    _velocity_to_denoised,
    _euler_step,
)


def _prepare_video_mask(latent, samples):
    """Return a broadcastable ComfyUI noise mask (1=denoise, 0=preserve)."""
    raw_mask = latent.get("noise_mask")
    if raw_mask is None:
        return None
    if not isinstance(raw_mask, torch.Tensor):
        raise TypeError("video_latent.noise_mask must be a tensor")
    import comfy.utils
    mask = comfy.utils.reshape_mask(raw_mask, samples.shape)
    mask = mask.to(device=samples.device, dtype=torch.float32)
    try:
        torch.broadcast_shapes(tuple(mask.shape), tuple(samples.shape))
    except RuntimeError as exc:
        raise ValueError(
            f"video noise_mask shape {tuple(mask.shape)} cannot broadcast to "
            f"video samples {tuple(samples.shape)}"
        ) from exc
    if not torch.isfinite(mask).all():
        raise ValueError("video_latent.noise_mask contains NaN or Inf")
    if torch.any(mask < 0) or torch.any(mask > 1):
        raise ValueError("video_latent.noise_mask values must be in [0, 1]")
    return mask


def _video_mask_timestep_tokens(latent, sigma):
    """Mirror ComfyUI LTXAV.process_timestep: patchify(mask * sigma)."""
    raw_mask = latent.get("noise_mask")
    if raw_mask is None:
        return None
    samples = latent["samples"]
    import comfy.utils
    from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier
    one_channel_mask = comfy.utils.reshape_mask(
        raw_mask, (samples.shape[0], 1, *samples.shape[2:])
    ).to(device="cuda", dtype=torch.float32)
    tokens, _ = SymmetricPatchifier(1, start_end=True).patchify(one_channel_mask)
    return tokens.squeeze(-1) * float(sigma)


def run_b8_i2v(checkpoint, video_template, audio_template, video_context,
               audio_context, attention_mask, seed, steps, frame_rate,
               causal_temporal_positioning, cleanup_interval=1, attention_backend="Auto"):
    if not torch.cuda.is_available():
        raise RuntimeError("B8 I2V requires CUDA; CPU fallback is disabled")
    if not isinstance(video_template, dict) or "samples" not in video_template:
        raise TypeError("video_latent must be a ComfyUI LATENT dictionary")
    if not isinstance(audio_template, dict) or "samples" not in audio_template:
        raise TypeError("audio_latent must be a ComfyUI LATENT dictionary")
    if video_template["samples"].shape[0] != audio_template["samples"].shape[0]:
        raise ValueError("Video and audio latent batch sizes must match")

    sigmas = _sigma_schedule(steps)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(seed))

    video = _initial_noise(video_template, generator, "video_latent", 5, 128)
    audio = _initial_noise(audio_template, generator, "audio_latent", 4, 8)

    # Keep the encoded image latent and one fixed noise realization. ComfyUI's
    # LTXVImgToVideoInplace uses noise_mask=1-strength on conditioned frames:
    # 1 means editable; 0 means fully preserved.
    image_latent = video_template["samples"].to(device="cuda")
    video_mask = _prepare_video_mask(video_template, image_latent)
    image_conditioning = video_mask is not None
    mask_report = "none"
    if image_conditioning:
        mask_report = (
            f"shape={tuple(video_template['noise_mask'].shape)} "
            f"range={float(video_mask.min().item()):.3f}..{float(video_mask.max().item()):.3f}"
        )

    from comfy.utils import ProgressBar
    total_blocks = 48
    progress = ProgressBar(total_blocks * int(steps))
    # GPU-resident projected prompt contexts live only for this sampling run.
    prompt_cache = {}

    for index, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        if image_conditioning:
            preserve = 1.0 - video_mask
            model_video_samples = (
                video["samples"].to(torch.float32) * video_mask
                + image_latent.to(torch.float32) * preserve
            ).to(video["samples"].dtype)
            model_video = {**video, "samples": model_video_samples}
            video_timestep_values = _video_mask_timestep_tokens(video_template, sigma)
        else:
            model_video = video
            video_timestep_values = None

        def update_block_progress(block_index):
            progress.update_absolute(index * total_blocks + (block_index + 1))

        video_velocity, audio_velocity, _ = run_b7(
            checkpoint, model_video, audio, video_context, audio_context,
            attention_mask, sigma, frame_rate, causal_temporal_positioning,
            quiet=True, progress_callback=update_block_progress,
            video_timestep_values=video_timestep_values,
            prompt_cache=prompt_cache,
            cleanup_interval=cleanup_interval, attention_backend=attention_backend, attention_backend=attention_backend,
        )

        video_x0 = _velocity_to_denoised(
            model_video["samples"], video_velocity["samples"], sigma
        )
        audio_x0 = _velocity_to_denoised(
            audio["samples"], audio_velocity["samples"], sigma
        )

        if image_conditioning:
            video_x0 = (
                video_x0.to(torch.float32) * video_mask
                + image_latent.to(torch.float32) * (1.0 - video_mask)
            ).to(video_x0.dtype)

        video = {
            **video,
            "samples": _euler_step(
                video["samples"], video_x0, sigma, sigma_next
            ),
        }
        audio = {
            **audio,
            "samples": _euler_step(audio["samples"], audio_x0, sigma, sigma_next),
        }
        del model_video, video_velocity, audio_velocity, video_x0, audio_x0
        torch.cuda.empty_cache()

    projection_builds = int(prompt_cache.get("projection_builds", 0))
    prompt_cache.clear()
    print(
        f"[LTX-2 PERF-02] prompt_caption_projections={projection_builds} "
        f"| expected=1 | steps={int(steps)} | cache_scope=single_sampling_run"
    )

    schedule_label = (
        "OFFICIAL DISTILLED 8-STEP SIGMAS"
        if int(steps) == 8 else
        f"OFFICIAL DISTILLED SIGMA CURVE RESAMPLED TO {int(steps)} STEPS"
    )
    conditioning_label = (
        "COMFYUI NOISE MASK APPLIED" if image_conditioning
        else "NO IMAGE MASK | TEXT-TO-VIDEO"
    )
    report = "\n".join((
        "TEST B8 I2V | LTX-2 distilled AV Euler sampler",
        f"SCHEDULE: {schedule_label}",
        f"SEED: {int(seed)} | STEPS: {int(steps)}",
        f"IMAGE CONDITIONING: {conditioning_label} | MASK: {mask_report}",
        "MASK: ComfyUI LTXAV inpaint semantics; clean source input + per-token timestep mask",
        "PREDICTION: transformer velocity -> X0 -> Euler",
        f"VIDEO: {tuple(video['samples'].shape)} | AUDIO: {tuple(audio['samples'].shape)}",
        "RESULT: COMPLETE | VAE decode pending",
    ))
    print(
        f"[LTX-2 BETA B8 I2V] {int(steps)}/{int(steps)} steps | seed={int(seed)} "
        f"| image_mask={image_conditioning} | video={tuple(video['samples'].shape)} "
        f"| audio={tuple(audio['samples'].shape)}"
    )
    return video, audio, report


class LTX2AVDistilledImageToVideoSampler:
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
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "steps": ("INT", {"min": 1, "max": 50}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            "causal_temporal_positioning": ("BOOLEAN", {"default": False}),
            "cleanup_interval": ("INT", {"default": 1, "min": 1, "max": 48, "step": 1}),
            "attention_backend": (["Auto", "PyTorch SDPA", "xFormers"],),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "audio_latent", "report")
    FUNCTION = "sample"
    CATEGORY = "LTX-2 Beta/Generation"
    OUTPUT_NODE = True

    def sample(self, checkpoint, video_latent, audio_latent, video_context,
               audio_context, attention_mask, seed, steps, frame_rate,
               causal_temporal_positioning, cleanup_interval, attention_backend):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B8 I2V could not find a GGUF checkpoint in diffusion_models.")
        video, audio, report = run_b8_i2v(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, seed, steps, frame_rate, causal_temporal_positioning,
            cleanup_interval=cleanup_interval,
        )
        return {"ui": {"text": [report]}, "result": (video, audio, report)}
