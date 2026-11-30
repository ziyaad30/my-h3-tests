"""Dedicated MiniMax H3 Ref2V sampler using RES multistep denoising.

Consumes Ref2VA conditioning metadata (image-reference VAE latents and
per-token VIDEO/TEXT tags) without changing the shared FL2V samplers.
"""
import gc
import logging

import torch

log = logging.getLogger("MiniMax H3")

from .h3_engine import NUM_BLOCKS
from .h3_lora import H3TurboLoRA


def _check_interrupted():
    import comfy.model_management
    comfy.model_management.throw_exception_if_processing_interrupted()


class H3Ref2VSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "width": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 4096, "step": 32}),
                "frames": ("INT", {"default": 22, "min": 5, "max": 1000, "step": 17}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "trim_working_set": ("BOOLEAN", {"default": False}),
                "trim_interval_blocks": ("INT", {"default": 10, "min": 1, "max": 50}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "print_tensor_stats": ("BOOLEAN", {"default": False}),
                "print_block_progress": ("BOOLEAN", {"default": True}),
                "print_memory_stats": ("BOOLEAN", {"default": False}),
                "print_sampler_diagnostics": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3/Ref2V"
    TITLE = "H3 Ref2V Sampler (RES Multistep)"

    @torch.inference_mode()
    def sample(
        self, model, conditioning, width, height, frames, fps, steps,
        trim_working_set, trim_interval_blocks,
        video_shift, audio_shift, seed, print_tensor_stats,
        print_block_progress, print_memory_stats, print_sampler_diagnostics
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 sampling requires CUDA; no CUDA device is available.")

        from .h3_model_loader_prototype import H3ModelPatcher_prototype
        if not isinstance(model, H3ModelPatcher_prototype):
            raise TypeError(
                "H3 Sampler_prototype requires MODEL from H3 Model Loader_prototype "
                "or the final H3 LoRA Loader_prototype."
            )

        lora = getattr(model, "h3_lora", None)
        if lora is None:
            raise ValueError("H3 Ref2V Sampler requires an H3 Turbo LoRA connected through H3 LoRA Loader_prototype.")
        adapters = getattr(lora, "adapters", (lora,))
        if not adapters or any(not isinstance(adapter, H3TurboLoRA) for adapter in adapters):
            raise TypeError(
                "H3 Ref2V Sampler currently requires Turbo adapter(s). "
                "Mystic-V5 is not supported on this Ref2V path."
            )
        transformer = model.model
        handle = getattr(transformer, "handle", None)
        if (
            handle is None or handle.closed or handle.gguf is None
            or not callable(getattr(transformer, "sample", None))
        ):
            raise RuntimeError("H3 ModelPatcher does not contain an active H3 transformer runtime.")

        gguf = handle.gguf
        gguf_file_size = handle.file_size

        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("H3 width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("H3 frame count must be 5 + 17*n (for example 5, 22, 39).")
        if not torch.isfinite(torch.tensor(float(fps))).item() or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if steps < 1:
            raise ValueError("At least one denoising evaluation is required.")
        if video_shift <= 0 or audio_shift <= 0:
            raise ValueError("Video and audio shifts must both be positive.")
        if not 1 <= int(trim_interval_blocks) <= NUM_BLOCKS:
            raise ValueError(f"RAM trim interval must be between 1 and {NUM_BLOCKS} blocks.")

        if lora is None and steps < 20:
            log.warning(
                "No LoRA is connected and RES Multistep is experimental. For the base "
                "H3 checkpoint, use the standard H3 Sampler (Euler) with the reference "
                "50-step default; low-step RES output is not a validated base-model path."
            )

        from comfy.utils import ProgressBar
        progress = ProgressBar(steps * NUM_BLOCKS)

        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise TypeError("Expected non-empty ComfyUI CONDITIONING from H3 Conditioning.")
        entry = conditioning[0]
        if not isinstance(entry, (list, tuple)) or len(entry) < 1:
            raise TypeError("Malformed CONDITIONING entry; expected [tensor, metadata].")
        metadata = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        refs = metadata.get("minimax_refs")
        text_token_tags = metadata.get("minimax_token_tags")
        if not isinstance(refs, (list, tuple)) or not refs:
            raise ValueError(
                "H3 Ref2V Sampler requires at least one image reference in "
                "conditioning metadata (minimax_refs). Use H3 Ref2VA Conditioning."
            )
        if text_token_tags is None:
            raise ValueError(
                "H3 Ref2V Sampler requires minimax_token_tags from H3 Ref2VA Conditioning."
            )

        text_states = entry[0]
        if not isinstance(text_states, torch.Tensor) or text_states.ndim != 3:
            raise TypeError("H3 conditioning tensor must have shape [1, tokens, 5120].")
        if text_states.shape[0] != 1 or text_states.shape[2] != 5120:
            raise ValueError(
                f"Expected H3 conditioning [1, tokens, 5120], got {tuple(text_states.shape)}"
            )
        text_states = text_states[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if text_states.shape[0] < 1 or not bool(torch.isfinite(text_states).all().item()):
            raise ValueError("H3 text conditioning is empty or contains NaN/Inf.")
        text_token_tags = torch.as_tensor(
            text_token_tags, dtype=torch.long
        ).detach().cpu().reshape(-1).contiguous()
        if text_token_tags.numel() != text_states.shape[0]:
            raise ValueError(
                f"Ref2V modality-tag count {text_token_tags.numel()} does not "
                f"match conditioning token count {text_states.shape[0]}."
            )
        if not bool(torch.all(
            (text_token_tags == 0) | (text_token_tags == 1)
        ).item()):
            raise ValueError("Ref2V modality tags must contain only VIDEO=0 or TEXT=1.")

        refs = list(refs)
        for index, reference in enumerate(refs):
            if not isinstance(reference, dict) or reference.get("kind") != "image":
                raise TypeError(
                    f"Ref2V reference {index + 1} must be a dictionary with kind='image'."
                )
            latent = reference.get("latent")
            if not isinstance(latent, torch.Tensor) or latent.ndim != 5:
                raise TypeError(
                    f"Ref2V reference {index + 1} must contain a 5-D VAE latent [1,24,1,H,W]."
                )
            if (
                latent.shape[0] != 1 or latent.shape[1] != 24
                or latent.shape[2] != 1
                or latent.shape[3] % 2 or latent.shape[4] % 2
            ):
                raise ValueError(
                    f"Ref2V reference {index + 1} has invalid latent shape "
                    f"{tuple(latent.shape)}; expected [1,24,1,even H,even W]."
                )
            if not bool(torch.isfinite(latent).all().item()):
                raise ValueError(f"Ref2V reference {index + 1} contains NaN or Inf.")
            reference["latent"] = latent.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous()

        latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        latent_h = height // 16
        latent_w = width // 16
        # H3's audio stream is 40 latent time steps per second.
        audio_t = round(frames / float(fps) * 40.0)
        if latent_h % 2 or latent_w % 2:
            raise ValueError("H3 latent height and width must be even.")
        if audio_t <= 0:
            raise ValueError("Invalid H3 audio latent temporal length for this FPS/frame count.")

        def update_progress(completed, total):
            progress.update_absolute(completed, total)
            if (completed % 5 == 0 or completed == total) and log.isEnabledFor(logging.DEBUG):
                stats = gguf.memory_stats.snapshot()
                mib = 1024.0 * 1024.0
                log.debug(
                    "H3 streamed memory | peak tile=%.2f MiB | host staging=%.2f MiB "
                    "active (peak %.2f MiB) | GGUF mmap=%.1f MiB",
                    stats["peak_vram_bytes"] / mib,
                    stats["active_host_bytes"] / mib,
                    stats["peak_host_bytes"] / mib,
                    gguf_file_size / (1024 ** 2),
                )
            _check_interrupted()

        try:
            _check_interrupted()
            gguf.memory_stats.reset_peaks()
            import comfy.model_management
            comfy.model_management.load_models_gpu([model], memory_required=0)

            log.debug(
                "H3 Ref2V Sampler RES Multistep | %dx%d | %d frames at %g FPS | %d evaluations | "
                "video_shift=%g | audio_shift=%g | seed=%d | RAM trim=%s%s",
                width, height, frames, fps, steps, video_shift, audio_shift, seed,
                "on" if trim_working_set else "off",
                f" every {trim_interval_blocks} blocks" if trim_working_set else "",
            )
            video_latent, audio_latent, elapsed, _, _ = transformer.sample(
                text_states=text_states,
                keyframes=[],
                refs=refs,
                text_token_tags=text_token_tags,
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                steps=steps,
                seed=seed,
                lora=lora,
                fps=float(fps),
                video_shift=float(video_shift),
                audio_shift=float(audio_shift),
                trim_working_set=bool(trim_working_set),
                trim_interval_blocks=int(trim_interval_blocks),
                progress_callback=update_progress,
                sampler="res_multistep",
                print_tensor_stats=bool(print_tensor_stats),
                print_block_progress=bool(print_block_progress),
                print_memory_stats=bool(print_memory_stats),
                print_sampler_diagnostics=bool(print_sampler_diagnostics),
            )
            del text_states, refs, text_token_tags
            gc.collect()
            _check_interrupted()
            log.debug(
                "H3 Ref2V RES Multistep joint audio/video sampling completed in %.2fs.",
                elapsed,
            )
            return (
                {"samples": video_latent.detach().to(device="cpu", dtype=torch.float32).contiguous()},
                {"samples": audio_latent.detach().to(device="cpu", dtype=torch.float32).contiguous()},
            )
        finally:
            gc.collect()
