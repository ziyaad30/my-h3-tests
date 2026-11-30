"""ComfyUI node for streamed joint MiniMax H3 audio/video sampling."""
import gc

import torch

from .h3_engine import NUM_BLOCKS


def _check_interrupted():
    """Raise ComfyUI's native interruption exception when Cancel is requested."""
    import comfy.model_management

    comfy.model_management.throw_exception_if_processing_interrupted()


class H3Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "width": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 4096, "step": 32}),
                "frames": ("INT", {"default": 22, "min": 5, "max": 1000, "step": 17}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "lora": ("H3_LORA",),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3/Sampling"
    TITLE = "H3 Sampler"

    @torch.inference_mode()
    def sample(self, model, conditioning, width, height, frames, steps, seed, lora=None):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 sampling requires CUDA; no CUDA device is available.")
        from .h3_model_loader import H3ModelPatcher
        if not isinstance(model, H3ModelPatcher):
            raise TypeError(
                "H3 Sampler requires the H3 ModelPatcher output from H3 Model Loader."
            )
        # The patcher owns the runtime and GGUF mapping. Sampling always runs
        # through that exact managed transformer instance.
        transformer = model.model
        handle = getattr(transformer, "handle", None)
        if (
            handle is None
            or handle.closed
            or handle.gguf is None
            or not callable(getattr(transformer, "sample", None))
        ):
            raise RuntimeError(
                "H3 ModelPatcher does not contain an active H3 transformer runtime."
            )
        # Capture the GGUF separately: the progress callback outlives this
        # local handle reference while transformer.sample() is executing.
        gguf = handle.gguf
        gguf_file_size = handle.file_size

        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("H3 width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("H3 frame count must be 5 + 17*n (for example 5, 22, 39).")
        if steps < 1:
            raise ValueError("At least one denoising evaluation is required.")

        # Import inside execution so this module remains importable by static
        # tooling without initializing ComfyUI's runtime.
        from comfy.utils import ProgressBar

        total_blocks = steps * NUM_BLOCKS
        progress = ProgressBar(total_blocks)

        # H3Conditioning wraps the unprojected ClipProj tensor in standard ComfyUI CONDITIONING.
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise TypeError("Expected non-empty ComfyUI CONDITIONING from H3 Conditioning.")
        entry = conditioning[0]
        if not isinstance(entry, (list, tuple)) or len(entry) < 1:
            raise TypeError("Malformed CONDITIONING entry; expected [tensor, metadata].")
        metadata = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        text_token_tags = metadata.get("minimax_token_tags")
        refs = metadata.get("minimax_refs", [])
        if refs is None:
            refs = []
        if not isinstance(refs, (list, tuple)):
            raise TypeError("H3 minimax_refs metadata must be a list or tuple.")
        if refs and text_token_tags is None:
            raise ValueError("Ref2VA references require minimax_token_tags in conditioning metadata.")
        text_states = entry[0]
        if not isinstance(text_states, torch.Tensor) or text_states.ndim != 3:
            raise TypeError("H3 conditioning tensor must have shape [1, tokens, 5120].")
        if text_states.shape[0] != 1 or text_states.shape[2] != 5120:
            raise ValueError(f"Expected H3 conditioning [1, tokens, 5120], got {tuple(text_states.shape)}")
        text_states = text_states[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if text_states.shape[0] < 1 or not bool(torch.isfinite(text_states).all().item()):
            raise ValueError("H3 text conditioning is empty or contains NaN/Inf.")
        if text_token_tags is not None:
            text_token_tags = torch.as_tensor(
                text_token_tags, dtype=torch.long
            ).detach().cpu().reshape(-1).contiguous()
            if text_token_tags.numel() != text_states.shape[0]:
                raise ValueError(
                    f"H3 modality-tag count {text_token_tags.numel()} does not "
                    f"match conditioning token count {text_states.shape[0]}."
                )
            if not bool(torch.all(
                (text_token_tags == 0) | (text_token_tags == 1)
            ).item()):
                raise ValueError("H3 modality tags must contain only VIDEO=0 or TEXT=1.")

        latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        latent_h = height // 16
        latent_w = width // 16
        audio_t = round(frames / 24.0 * 40.0)
        if latent_h % 2 or latent_w % 2:
            raise ValueError("H3 latent height and width must be even.")
        if audio_t <= 0:
            raise ValueError("Invalid H3 audio latent temporal length.")

        def update_progress(completed, total):
            # Update first so the UI reflects the just-finished block, then
            # raise ComfyUI's own interruption exception if Cancel was pressed.
            progress.update_absolute(completed, total)

            # ModelPatcher.loaded_size() reports the transformer's reserved
            # working-set estimate. StreamMemoryStats reports actual live tiles.
            if completed % 5 == 0 or completed == total:
                stats = gguf.memory_stats.snapshot()
                mib = 1024.0 * 1024.0
                managed_size = model.model_size()
                loaded_vram = model.loaded_size()
                offloaded_vram = max(0, managed_size - loaded_vram)
                print(
                    "[H3 ComfyUI Model Management] "
                    f"transformer working-set reservation: "
                    f"{loaded_vram / mib:.2f} MiB accounted / "
                    f"{offloaded_vram / mib:.2f} MiB unaccounted; "
                    f"peak streamed tile: {stats['peak_vram_bytes'] / mib:.2f} MiB; "
                    f"host staging: {stats['active_host_bytes'] / mib:.2f} MiB active "
                    f"(peak {stats['peak_host_bytes'] / mib:.2f} MiB); "
                    f"GGUF mmap: {gguf_file_size / (1024 ** 2):.1f} MiB",
                    flush=True,
                )
            _check_interrupted()

        try:
            _check_interrupted()

            # Reset per-sample high-water marks, then register the H3
            # transformer ModelPatcher with ComfyUI's model manager.
            gguf.memory_stats.reset_peaks()
            import comfy.model_management
            comfy.model_management.load_models_gpu([model], memory_required=0)

            print(
                f"[H3 Sampler] {width}x{height}, {frames} frames, "
                f"{steps} evaluations, seed={seed}",
                flush=True,
            )
            del handle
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
                progress_callback=update_progress,
            )
            del text_states
            gc.collect()
            _check_interrupted()
            print(
                f"[H3 Sampler] Joint audio/video sampling completed in {elapsed:.2f}s.",
                flush=True,
            )
            # Standard ComfyUI LATENT payloads. Keeping the two modalities
            # separate makes each output directly consumable by compatible
            # video/audio latent decoder nodes.
            return (
                {
                    "samples": video_latent.detach().to(
                        device="cpu", dtype=torch.float32
                    ).contiguous(),
                },
                {
                    "samples": audio_latent.detach().to(
                        device="cpu", dtype=torch.float32
                    ).contiguous(),
                },
            )
        finally:
            # The managed transformer owns engine cleanup and its execution lock.
            gc.collect()
            torch.cuda.empty_cache()
