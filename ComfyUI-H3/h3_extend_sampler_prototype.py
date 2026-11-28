"""Experimental joint audio/video continuation sampler with fixed latent context."""
import gc
import math
import torch

from .h3_engine import NUM_BLOCKS


def _check_interrupted():
    import comfy.model_management
    comfy.model_management.throw_exception_if_processing_interrupted()


class H3ExtendSampler_prototype:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "video_context": ("LATENT",),
                "audio_context": ("LATENT",),
                "width": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 4096, "step": 32}),
                "frames": ("INT", {"default": 22, "min": 5, "max": 1000, "step": 17}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "steps": ("INT", {"default": 7, "min": 1, "max": 100}),
                "trim_working_set": ("BOOLEAN", {"default": False}),
                "trim_interval_blocks": ("INT", {"default": 10, "min": 1, "max": 50}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "print_tensor_stats": ("BOOLEAN", {"default": False}),
                "print_block_progress": ("BOOLEAN", {"default": True}),
                "print_memory_stats": ("BOOLEAN", {"default": False}),
                "print_sampler_diagnostics": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_extension", "audio_extension")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3/Prototype"
    TITLE = "H3 Extend Sampler_prototype (Experimental)"

    @torch.inference_mode()
    def sample(
        self, model, conditioning, video_context, audio_context,
        width, height, frames, fps, steps, trim_working_set,
        trim_interval_blocks, video_shift, audio_shift, seed,
        print_tensor_stats, print_block_progress, print_memory_stats,
        print_sampler_diagnostics,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 extension sampling requires CUDA.")
        from .h3_model_loader_prototype import H3ModelPatcher_prototype
        if not isinstance(model, H3ModelPatcher_prototype):
            raise TypeError("H3 Extend Sampler_prototype requires the prototype H3 MODEL/LoRA chain.")
        transformer = model.model
        if not callable(getattr(transformer, "sample", None)):
            raise RuntimeError("The supplied MODEL does not contain the H3 transformer runtime.")
        handle = getattr(transformer, "handle", None)
        if handle is None or handle.closed or handle.gguf is None:
            raise RuntimeError("The H3 transformer checkpoint is closed.")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("H3 frame count must be 5 + 17*n (5, 22, 39, ...).")
        if not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError("FPS must be positive and finite.")
        if steps < 1 or video_shift <= 0 or audio_shift <= 0:
            raise ValueError("Steps and both sigma shifts must be positive.")
        if not 1 <= int(trim_interval_blocks) <= NUM_BLOCKS:
            raise ValueError(f"RAM trim interval must be between 1 and {NUM_BLOCKS}.")

        def latent_samples(value, label, rank, leading):
            if not isinstance(value, dict) or "samples" not in value:
                raise TypeError(f"{label} must be a ComfyUI LATENT dictionary.")
            tensor = value["samples"]
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != rank:
                raise TypeError(f"{label} has an invalid tensor/rank.")
            if tuple(tensor.shape[:len(leading)]) != tuple(leading):
                raise ValueError(f"{label} must begin with shape {tuple(leading)}.")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"{label} contains NaN/Inf.")
            return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()

        video_ctx = latent_samples(video_context, "video_context", 5, (1, 24))
        audio_ctx = latent_samples(audio_context, "audio_context", 4, (1, 32, 2))
        if video_ctx.shape[2] < 1 or tuple(video_ctx.shape[-2:]) != (height // 16, width // 16):
            raise ValueError("Video context spatial size must match width/height and contain at least one temporal latent.")
        if audio_ctx.shape[3] < 1:
            raise ValueError("Audio context must contain at least one temporal latent.")
        if video_ctx.shape[-2] % 2 or video_ctx.shape[-1] % 2:
            raise ValueError("Video context spatial latent dimensions must be even.")
        video_frame_offset = int(video_context.get("h3_video_frame_offset", 0))
        video_time_offset = float(video_context.get("h3_video_time_offset", 0.0))
        audio_frame_offset = int(audio_context.get("h3_audio_frame_offset", 0))
        if video_frame_offset < 0 or audio_frame_offset < 0 or not math.isfinite(video_time_offset):
            raise ValueError("Context timeline metadata is invalid.")

        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise TypeError("Expected non-empty H3 CONDITIONING.")
        entry = conditioning[0]
        if not isinstance(entry, (list, tuple)) or not entry:
            raise TypeError("Malformed H3 CONDITIONING entry.")
        text_states = entry[0]
        if not isinstance(text_states, torch.Tensor) or text_states.ndim != 3:
            raise TypeError("H3 conditioning must have shape [1,tokens,5120].")
        if text_states.shape[0] != 1 or text_states.shape[2] != 5120 or text_states.shape[1] < 1:
            raise ValueError(f"Unexpected H3 conditioning shape: {tuple(text_states.shape)}.")
        text_states = text_states[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(text_states).all().item()):
            raise ValueError("H3 conditioning contains NaN/Inf.")

        latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        latent_h, latent_w = height // 16, width // 16
        audio_t = round(frames / float(fps) * 40.0)
        if latent_h % 2 or latent_w % 2 or audio_t < 1:
            raise ValueError("Requested extension dimensions produce invalid H3 latent shapes.")

        from comfy.utils import ProgressBar
        progress = ProgressBar(steps * NUM_BLOCKS)
        gguf = handle.gguf

        def update_progress(completed, total):
            progress.update_absolute(completed, total)
            if completed % 5 == 0 or completed == total:
                _check_interrupted()
        text_states = None
        video_ctx = None
        audio_ctx = None
        try:
            _check_interrupted()
            gguf.memory_stats.reset_peaks()
            import comfy.model_management
            comfy.model_management.load_models_gpu([model], memory_required=0)
            print(
                f"[H3 Extend Sampler_prototype] Generating {frames} continuation frames "
                f"at {fps:g} FPS; context video={tuple(video_ctx.shape)}, "
                f"audio={tuple(audio_ctx.shape)}; {steps} RES evaluations; seed={seed}.",
                flush=True,
            )
            video_out, audio_out, elapsed, _, _ = transformer.sample(
                text_states=text_states,
                keyframes=[],
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                steps=steps,
                seed=seed,
                lora=getattr(model, "h3_lora", None),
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
                video_context=video_ctx,
                audio_context=audio_ctx,
                video_frame_offset=video_frame_offset,
                audio_frame_offset=audio_frame_offset,
                video_time_offset=video_time_offset,
            )
            _check_interrupted()
            if tuple(video_out.shape) != (1, 24, latent_t, latent_h, latent_w):
                raise RuntimeError(f"Unexpected extension video output shape: {tuple(video_out.shape)}.")
            if tuple(audio_out.shape) != (1, 32, 2, audio_t):
                raise RuntimeError(f"Unexpected extension audio output shape: {tuple(audio_out.shape)}.")
            print(f"[H3 Extend Sampler_prototype] Joint continuation completed in {elapsed:.2f}s.", flush=True)
            return (
                {"samples": video_out.detach().to(device="cpu", dtype=torch.float32).contiguous()},
                {"samples": audio_out.detach().to(device="cpu", dtype=torch.float32).contiguous()},
            )
        finally:
            text_states = None
            video_ctx = None
            audio_ctx = None
            gc.collect()
