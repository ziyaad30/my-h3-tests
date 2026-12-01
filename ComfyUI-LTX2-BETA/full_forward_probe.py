"""B6: complete 48-block streamed LTX-2 AV forward probe."""
from __future__ import annotations

from .av_latent_probe import run_b51


class LTX2FullAVForwardProbe:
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

    def run(self, checkpoint, video_latent, audio_latent, video_context,
            audio_context, attention_mask, timestep, frame_rate,
            causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B6 could not find a GGUF checkpoint in diffusion_models.")
        report = run_b51(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, 0, 48, 1, timestep, frame_rate,
            causal_temporal_positioning,
        )
        report = report.replace(
            "TEST B5.1 | real latent patchify + checkpoint AdaLN + streamed AV blocks",
            "TEST B6 | complete 48-block streamed AV transformer forward",
        )
        report = report.replace(
            "BLOCK RANGE: 0..47 | executed=48/48",
            "BLOCK RANGE: 0..47 | executed=48/48 | COMPLETE CHECKPOINT TRANSFORMER",
        )
        report = report.replace(
            "RESULT: EXECUTED | target-GPU numerical validation pending",
            "RESULT: EXECUTED | full-forward numerical validation and decoded generation pending",
        )
        report = report.replace("TOTAL B5.1 TIME:", "TOTAL B6 TIME:")
        report = report.replace(
            "SCOPE: real ComfyUI LATENT inputs and checkpoint patchify/AdaLN/caption/block weights; no sampler, final output projection, VAE decode or generation.",
            "SCOPE: all 48 real checkpoint AV transformer blocks, real ComfyUI latent inputs, caption projections and checkpoint AdaLN. Final output projection, sampler schedule, VAE decode and generated video are not included.",
        )
        print("[LTX-2 BETA B6] complete 48-block streamed AV forward executed")
        return {"ui": {"text": [report]}, "result": (report,)}
