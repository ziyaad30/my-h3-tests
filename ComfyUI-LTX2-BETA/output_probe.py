"""B7: LTX-2 AV final output heads and latent unpatchification."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from .av_block import GGUFBlockWeights, _dense_array


VIDEO_DIM = 4096
AUDIO_DIM = 2048
LATENT_CHANNELS = 128
AUDIO_CHANNELS = 8
AUDIO_FREQ = 16


def _output_embedding(weights, prefix, timestep, batch, width):
    from comfy.ldm.lightricks.model import get_timestep_embedding

    if isinstance(timestep, torch.Tensor):
        ts = timestep.to(device="cuda", dtype=torch.float32).reshape(batch, -1) * 1000.0
    else:
        ts = torch.full((batch, 1), float(timestep) * 1000.0, device="cuda", dtype=torch.float32)
    emb = get_timestep_embedding(
        ts.reshape(-1), 256, flip_sin_to_cos=True, downscale_freq_shift=0.0, scale=1.0
    ).to(device="cuda", dtype=torch.float32)
    hidden = weights.global_linear(
        f"{prefix}.emb.timestep_embedder.linear_1.weight", emb, 256, width
    )
    hidden = F.silu(hidden)
    hidden = weights.global_linear(
        f"{prefix}.emb.timestep_embedder.linear_2.weight", hidden, width, width
    )
    # AdaLayerNormSingle returns the raw TimestepEmbedding output here;
    # its separate SiLU is applied only before the modulation linear layer.
    return hidden.reshape(batch, -1, width)


def _output_table(reader, name, width):
    values, dims, _ = _dense_array(reader, name)
    if dims != (width, 2):
        raise ValueError(f"{name}: expected GGUF dimensions [{width}, 2], got {list(dims)}")
    return values.reshape(2, width).to(device="cuda", dtype=torch.float32)


def _final_stream(weights, hidden, prefix, table_name, projection_name, width, timestep):
    embedding = _output_embedding(weights, prefix, timestep, hidden.shape[0], width)
    table = _output_table(weights.reader, table_name, width)
    shift = table[0].view(1, 1, width) + embedding
    scale = table[1].view(1, 1, width) + embedding
    normalized = F.layer_norm(hidden, (width,), eps=1e-6)
    modulated = normalized * (1.0 + scale) + shift
    prediction = weights.global_linear(projection_name, modulated, width, LATENT_CHANNELS)
    if not torch.isfinite(prediction).all():
        raise RuntimeError(f"{projection_name} produced NaN or Inf")
    return prediction


def run_b7(checkpoint, video_latent, audio_latent, video_context, audio_context,
           attention_mask, timestep, frame_rate, causal_temporal_positioning, quiet=False,
           progress_callback=None, video_timestep_values=None, prompt_cache=None,
           cleanup_interval=1, collect_diagnostics=True):
    from .av_latent_probe import run_b51

    outputs = {}
    stage_times = {}

    def finish(reader, video_hidden, audio_hidden, normalized_timestep, video_input, audio_input):
        started = time.perf_counter()
        weights = GGUFBlockWeights(reader, 47)
        with torch.inference_mode():
            video_tokens = _final_stream(
                weights, video_hidden, "adaln_single", "scale_shift_table",
                "proj_out.weight", VIDEO_DIM,
                (video_timestep_values if video_timestep_values is not None else normalized_timestep),
            )
        stage_times["video_ms"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        with torch.inference_mode():
            audio_tokens = _final_stream(
                weights, audio_hidden, "audio_adaln_single", "audio_scale_shift_table",
                "audio_proj_out.weight", AUDIO_DIM, normalized_timestep,
            )
        stage_times["audio_ms"] = (time.perf_counter() - started) * 1000.0

        video_samples = video_input["samples"]
        audio_samples = audio_input["samples"]
        if video_tokens.shape[1] != video_samples.shape[2] * video_samples.shape[3] * video_samples.shape[4]:
            raise ValueError("Video output token count does not match the original latent grid")
        from comfy.ldm.lightricks.symmetric_patchifier import AudioPatchifier, SymmetricPatchifier
        video_patchifier = SymmetricPatchifier(1, start_end=True)
        video_velocity = video_patchifier.unpatchify(
            latents=video_tokens,
            output_height=video_samples.shape[3],
            output_width=video_samples.shape[4],
            output_num_frames=video_samples.shape[2],
            out_channels=LATENT_CHANNELS,
        )
        audio_patchifier = AudioPatchifier(1, start_end=True)
        audio_velocity = audio_patchifier.unpatchify(
            audio_tokens, channels=AUDIO_CHANNELS, freq=AUDIO_FREQ
        )

        if tuple(video_velocity.shape) != tuple(video_samples.shape):
            raise ValueError(
                f"Video unpatchify shape {tuple(video_velocity.shape)} != latent {tuple(video_samples.shape)}"
            )
        if tuple(audio_velocity.shape) != tuple(audio_samples.shape):
            raise ValueError(
                f"Audio unpatchify shape {tuple(audio_velocity.shape)} != latent {tuple(audio_samples.shape)}"
            )
        if not torch.isfinite(video_velocity).all() or not torch.isfinite(audio_velocity).all():
            raise RuntimeError("Final AV output contains NaN or Inf")

        outputs["video"] = {**video_input, "samples": video_velocity.to(video_samples.dtype)}
        outputs["audio"] = {**audio_input, "samples": audio_velocity.to(audio_samples.dtype)}
        del weights, video_tokens, audio_tokens, video_hidden, audio_hidden
        torch.cuda.empty_cache()

    run_b51(
        checkpoint, video_latent, audio_latent, video_context, audio_context,
        attention_mask, 0, 48, cleanup_interval, timestep, frame_rate,
        causal_temporal_positioning, final_output_callback=finish,
        progress_callback=progress_callback, video_timestep_values=video_timestep_values,
        prompt_cache=prompt_cache, collect_diagnostics=collect_diagnostics,
    )
    report = "\n".join([
        "TEST B7 | final AV output projections + latent unpatchification",
        "TRANSFORMER: 48/48 streamed blocks",
        f"VIDEO: {tuple(outputs['video']['samples'].shape)} | finite=True",
        f"AUDIO: {tuple(outputs['audio']['samples'].shape)} | finite=True",
        f"OUTPUT HEADS: video={stage_times['video_ms']:.1f} ms | audio={stage_times['audio_ms']:.1f} ms",
        "RESULT: EXECUTED | sampler and VAE decode remain next",
    ])
    if not quiet:
        print(
            f"[LTX-2 BETA B7] 48 blocks | video={tuple(outputs['video']['samples'].shape)} "
            f"| audio={tuple(outputs['audio']['samples'].shape)} | finite=True"
        )
    return outputs["video"], outputs["audio"], report


class LTX2AVFinalOutputProbe:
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

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("video_velocity", "audio_velocity", "report")
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Generation"
    OUTPUT_NODE = True

    def run(self, checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning):
        if checkpoint.startswith("<no GGUF"):
            raise RuntimeError("B7 could not find a GGUF checkpoint in diffusion_models.")
        video, audio, report = run_b7(
            checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, timestep, frame_rate, causal_temporal_positioning,
        )
        return {"ui": {"text": [report]}, "result": (video, audio, report)}
