"""B5.1: real LTXAV latent patchify, checkpoint AdaLN and streamed blocks."""
from __future__ import annotations
import gc, os, time
import torch
import torch.nn.functional as F
from .av_block import AUDIO_DIM, CAPTION_DIM, VIDEO_DIM, GGUFBlockWeights, _resolve_gguf, _rope
from .gguf_reader import GGUFReader


def _format_elapsed_ms(milliseconds):
    total_ms = max(0, int(round(milliseconds)))
    minutes, remainder = divmod(total_ms, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def _samples(latent, label, rank, channels):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise TypeError(f"{label} must be a ComfyUI LATENT dictionary with samples")
    x = latent["samples"]
    if not isinstance(x, torch.Tensor) or x.ndim != rank or x.shape[1] != channels:
        raise ValueError(f"{label}.samples must be rank {rank} with {channels} channels")
    if not torch.isfinite(x).all():
        raise ValueError(f"{label}.samples contains NaN or Inf")
    return x


def _adaln(weights, prefix, t, width, count, multiplier=1000.0):
    from comfy.ldm.lightricks.model import get_timestep_embedding
    b = t.shape[0]
    t = t.reshape(b, -1) * multiplier
    emb = get_timestep_embedding(t.flatten(), 256, flip_sin_to_cos=True,
                                 downscale_freq_shift=0.0, scale=1.0).to("cuda", torch.float32)
    h = weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_1.weight", emb, 256, width)
    h = F.silu(h)
    h = weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_2.weight", h, width, width)
    h = F.silu(h)
    y = weights.global_linear(f"{prefix}.linear.weight", h, width, count * width)
    del emb, h
    return y.reshape(b, -1, count, width)


def _expand(x, n):
    # Keep scalar/per-sample timesteps compressed. The block's AdaLN additions
    # broadcast across tokens, matching ComfyUI CompressedTimestep behaviour.
    if x.shape[1] not in (1, n):
        raise ValueError(f"AdaLN timestep count {x.shape[1]} cannot cover {n} tokens")
    return x.contiguous()


def _make_modulation(w, b, nv, na, t, video_timestep_values=None):
    if video_timestep_values is None:
        tv = torch.full((b, 1), float(t), device="cuda", dtype=torch.float32)
    else:
        tv = video_timestep_values.to(device="cuda", dtype=torch.float32).reshape(b, -1)
        if tv.shape[1] != nv:
            raise ValueError(f"Video timestep mask has {tv.shape[1]} tokens; expected {nv}")
    ta = torch.full((b, 1), float(t), device="cuda", dtype=torch.float32)
    video_gate_t = ta
    audio_gate_t = tv.max(dim=1, keepdim=True).values
    m = {
        "video_timestep": _adaln(w, "adaln_single", tv, VIDEO_DIM, 6),
        "audio_timestep": _adaln(w, "audio_adaln_single", ta, AUDIO_DIM, 6),
        "video_cross_scale_shift": _adaln(w, "av_ca_video_scale_shift_adaln_single", tv, VIDEO_DIM, 4),
        "audio_cross_scale_shift": _adaln(w, "av_ca_audio_scale_shift_adaln_single", ta, AUDIO_DIM, 4),
        "video_cross_gate": _adaln(w, "av_ca_a2v_gate_adaln_single", video_gate_t, VIDEO_DIM, 1, 1.0),
        "audio_cross_gate": _adaln(w, "av_ca_v2a_gate_adaln_single", audio_gate_t, AUDIO_DIM, 1, 1.0),
    }
    for key, n in (("video_timestep",nv),("video_cross_scale_shift",nv),("video_cross_gate",nv),
                   ("audio_timestep",na),("audio_cross_scale_shift",na),("audio_cross_gate",na)):
        m[key] = _expand(m[key], n)
    return m


def _patchify(v, a, causal):
    from comfy.ldm.lightricks.symmetric_patchifier import AudioPatchifier, SymmetricPatchifier, latent_to_pixel_coords
    vp = SymmetricPatchifier(1, start_end=True)
    vt, vc = vp.patchify(v)
    vc = latent_to_pixel_coords(vc, (8,32,32), causal_fix=bool(causal))
    ap = AudioPatchifier(1, start_end=True)
    at, ac = ap.patchify(a)
    return vt, at, vc, ac


def run_b51(checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, block_start, block_count, blocks_per_chunk,
            timestep, frame_rate, causal_temporal_positioning,
            reference_block=None, reference_capture=None,
            video_ffn_reference_capture=None, final_output_callback=None,
            progress_callback=None, video_timestep_values=None, prompt_cache=None, attention_backend="Auto",
            collect_diagnostics=True):
    if not torch.cuda.is_available():
        raise RuntimeError("B5.1 requires CUDA; CPU fallback is disabled")
    if not (0 <= block_start < 48 and 1 <= block_count <= 48 and block_start + block_count <= 48):
        raise ValueError("Block range must fit inside 0..47")
    if not 1 <= blocks_per_chunk <= 48 or not 0.0 <= timestep <= 1.0 or frame_rate <= 0:
        raise ValueError("Invalid cache interval, normalized timestep [0,1], or frame rate")

    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    vlat = _samples(video_latent, "video_latent", 5, 128)
    alat = _samples(audio_latent, "audio_latent", 4, 8)
    if alat.shape[-1] != 16 or alat.shape[0] != vlat.shape[0]:
        raise ValueError(f"Audio latent must be [B,8,T,16] with matching batch; got {tuple(alat.shape)}")
    b = vlat.shape[0]
    if video_context.ndim != 3 or audio_context.shape != video_context.shape or video_context.shape[-1] != CAPTION_DIM:
        raise ValueError("Connector contexts must have matching [B,T,3840] shapes")
    if video_context.shape[0] != b or attention_mask.shape != video_context.shape[:2] or attention_mask.dtype != torch.bool:
        raise ValueError("Connector context batch or attention mask shape mismatch")

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    vt, at, vc, ac = _patchify(vlat, alat, causal_temporal_positioning)
    vt, at = vt.to("cuda", torch.float32).contiguous(), at.to("cuda", torch.float32).contiguous()
    vc, ac = vc.to("cuda", torch.float32), ac.to("cuda", torch.float32)
    nv, na = vt.shape[1], at.shape[1]
    if vt.shape[-1] != 128 or at.shape[-1] != 128:
        raise ValueError(f"Expected 128-wide patches, got video={vt.shape[-1]} audio={at.shape[-1]}")

    # One GGUF matrix at a time; only the currently executing block is resident.
    first = GGUFBlockWeights(reader, block_start, attention_backend=attention_backend)
    ffn_shape_report = "; ".join(
        f"{name}: proj GGUF {list(shapes[0])}, out GGUF {list(shapes[1])}"
        for name, shapes in sorted(first.ffn_shapes.items())
    )
    video = first.global_linear("patchify_proj.weight", vt, 128, VIDEO_DIM)
    audio = first.global_linear("audio_patchify_proj.weight", at, 128, AUDIO_DIM)
    # Prompt projections are invariant across denoising steps. The sampler passes
    # a run-local cache; diagnostic callers omit it and retain the original behavior.
    cached_text = prompt_cache is not None and "video_context" in prompt_cache
    if cached_text:
        vctx = prompt_cache["video_context"]
        actx = prompt_cache["audio_context"]
        expected_video = (b, video_context.shape[1], VIDEO_DIM)
        expected_audio = (b, audio_context.shape[1], AUDIO_DIM)
        if tuple(vctx.shape) != expected_video or tuple(actx.shape) != expected_audio:
            raise ValueError("Cached projected prompt context shape does not match current conditioning")
        if vctx.device.type != "cuda" or actx.device.type != "cuda":
            raise ValueError("Cached projected prompt contexts must remain on CUDA")
    else:
        vctx = video_context.to("cuda", torch.float32).contiguous()
        actx = audio_context.to("cuda", torch.float32).contiguous()
        vctx = first.global_linear("caption_projection.linear_1.weight", vctx, CAPTION_DIM, VIDEO_DIM)
        vctx = F.gelu(vctx, approximate="tanh")
        vctx = first.global_linear("caption_projection.linear_2.weight", vctx, VIDEO_DIM, VIDEO_DIM)
        actx = first.global_linear("audio_caption_projection.linear_1.weight", actx, CAPTION_DIM, AUDIO_DIM)
        actx = F.gelu(actx, approximate="tanh")
        actx = first.global_linear("audio_caption_projection.linear_2.weight", actx, AUDIO_DIM, AUDIO_DIM)
        if prompt_cache is not None:
            prompt_cache["video_context"] = vctx
            prompt_cache["audio_context"] = actx
            prompt_cache["projection_builds"] = prompt_cache.get("projection_builds", 0) + 1
    mask = attention_mask.to("cuda").view(b,1,1,-1).contiguous()
    modulation = _make_modulation(first, b, nv, na, timestep, video_timestep_values)

    backend_label = "PyTorch SDPA" if attention_backend == "Auto" else attention_backend
    print(f"[LTX-2 PERF-06] transformer_attention={backend_label}")

    # Coordinates are the actual start/end coordinates returned by ComfyUI patchifiers.
    vpe = _rope(vc, VIDEO_DIM, 32, [20,2048,2048])
    ape = _rope(ac, AUDIO_DIM, 32, [20])
    vcross = _rope(vc[:,0:1] / float(frame_rate), 64, 32, [20])
    across = _rope(ac, 64, 32, [20])
    del vt, at, vlat, alat
    torch.cuda.empty_cache()

    # Release the setup wrapper before transformer execution. It retains the GGUF reader,
    # but no longer needs to keep the setup-stage block object alive.
    del first
    vo, ao = video, audio
    from comfy.utils import ProgressBar
    counts, clear_count, block_ids = {}, 0, []
    block_rms = []
    audio_stage_rms = []
    block_load_ms = 0.0
    block_forward_ms = 0.0
    block_cleanup_ms = 0.0
    pbar = ProgressBar(block_count) if progress_callback is None else None
    with torch.inference_mode():
        for i in range(block_count):
            idx = block_start + i
            load_started = time.perf_counter()
            bw = GGUFBlockWeights(reader, idx, attention_backend=attention_backend)
            block_load_ms += (time.perf_counter() - load_started) * 1000.0
            forward_started = time.perf_counter()
            stage_trace = {"trace_video_ffn": idx >= 45} if collect_diagnostics else None
            capture = reference_capture if reference_capture is not None and idx == reference_block else None
            video_capture = (
                video_ffn_reference_capture
                if video_ffn_reference_capture is not None and idx == reference_block
                else None
            )
            vo, ao = bw.forward(
                vo, ao, vctx, actx, mask, vpe, ape, vcross, across,
                modulation=modulation, stage_trace=stage_trace,
                ffn_reference_capture=capture,
                video_ffn_reference_capture=video_capture,
            )
            block_forward_ms += (time.perf_counter() - forward_started) * 1000.0
            if collect_diagnostics:
                audio_stage_rms.append((idx, stage_trace))
            for kind, count in bw.quant_counts.items():
                counts[kind] = counts.get(kind, 0) + count
            block_ids.append(idx)
            if collect_diagnostics:
                block_rms.append((
                    idx,
                    vo.float().square().mean().sqrt().item(),
                    ao.float().square().mean().sqrt().item(),
                ))
            if progress_callback is None:
                pbar.update_absolute(i + 1)
            else:
                progress_callback(idx)
            del bw
            if (i + 1) % blocks_per_chunk == 0 or i + 1 == block_count:
                cleanup_started = time.perf_counter()
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                block_cleanup_ms += (time.perf_counter() - cleanup_started) * 1000.0
                clear_count += 1

    torch.cuda.synchronize()
    if not torch.isfinite(vo).all() or not torch.isfinite(ao).all():
        raise RuntimeError("Streamed AV forward produced NaN or Inf")
    if final_output_callback is not None:
        final_output_callback(reader, vo, ao, timestep, video_latent, audio_latent)
    elapsed = (time.perf_counter()-started)*1000
    peak = torch.cuda.max_memory_allocated()/(1024**2)
    quant = ", ".join(f"{k}={v}" for k,v in sorted(counts.items()))
    report = "\n".join([
        "TEST B5.1 | real latent patchify + checkpoint AdaLN + streamed AV blocks",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"BLOCK RANGE: {block_ids[0]}..{block_ids[-1]} | executed={len(block_ids)}/48",
        f"STREAMING: one block loaded at a time | CUDA cache clear every {blocks_per_chunk} block(s) | clears={clear_count}",
        f"VIDEO LATENT: {tuple(video_latent['samples'].shape)} -> {nv}x128 -> {tuple(vo.shape)}",
        f"AUDIO LATENT: {tuple(audio_latent['samples'].shape)} -> {na}x128 -> {tuple(ao.shape)}",
        f"TEXT: video={tuple(vctx.shape)} | audio={tuple(actx.shape)} | mask={tuple(attention_mask.shape)}",
        f"TIMESTEP: {timestep:.6g} normalized | LTX multiplier=1000 | AdaLN 6+6; AV cross 4+1+4+1",
        f"RoPE: actual latent-derived start/end coordinates | FPS={frame_rate:g} | causal={bool(causal_temporal_positioning)}",
        f"REAL PROJECTIONS: {sum(counts.values())} | formats: {quant}",
        f"FFN GGUF SHAPES (input, output): {ffn_shape_report}",
        "PER-BLOCK RMS TRACE (block | video | audio):",
        *[f"  {idx:02d} | {vrms:.7g} | {arms:.7g}" for idx, vrms, arms in block_rms],
        "AUDIO SUB-STAGE RMS (block | after self-attn | after text-attn | after video-to-audio | after FFN):",
        *[
            f"  {idx:02d} | " + " | ".join(f"{trace.get(key, float('nan')):.7g}" for key in ("audio_self", "audio_text", "audio_v2a", "audio_ffn"))
            for idx, trace in audio_stage_rms
        ],
        "FFN DETAIL RMS (audio blocks 4-5; video blocks 45-47):",
        *[
            f"  {idx:02d} | " + " | ".join(
                f"{key}={trace[key]:.7g}" for key in (
                    "audio_ffn_residual_in", "audio_ffn_norm_adaln",
                    "audio_ff_input", "audio_ff_project", "audio_ff_gelu",
                    "audio_ff_output", "audio_ffn_gate",
                    "audio_ffn_gated_update", "audio_ffn_residual_out"
                ) if key in trace
            )
            for idx, trace in audio_stage_rms if idx in (4, 5)
        ],
        *[
            f"  VIDEO {idx:02d} | " + " | ".join(
                f"{key}={trace[key]:.7g}" for key in (
                    "video_ffn_residual_in", "video_ffn_norm_adaln",
                    "ff_input", "ff_project", "ff_gelu", "ff_output",
                    "video_ffn_gate", "video_ffn_gated_update",
                    "video_ffn_residual_out"
                ) if key in trace
            )
            for idx, trace in audio_stage_rms if idx in (45, 46, 47)
        ],
        f"VIDEO OUTPUT: {tuple(vo.shape)} | finite=True | RMS={vo.square().mean().sqrt().item():.7g}" if collect_diagnostics else f"VIDEO OUTPUT: {tuple(vo.shape)} | finite=True | RMS=not-collected",
        f"AUDIO OUTPUT: {tuple(ao.shape)} | finite=True | RMS={ao.square().mean().sqrt().item():.7g}" if collect_diagnostics else f"AUDIO OUTPUT: {tuple(ao.shape)} | finite=True | RMS=not-collected",
        f"PROFILE B0 | block-load={block_load_ms:.1f} ms | forward-enqueue={block_forward_ms:.1f} ms | sync+GC+cache={block_cleanup_ms:.1f} ms",
        f"TOTAL B5.1 TIME: {elapsed:.3f} ms | CUDA PEAK ALLOCATED: {peak:.1f} MiB",
        "RESULT: EXECUTED | target-GPU numerical validation pending",
        "SCOPE: real ComfyUI LATENT inputs and checkpoint patchify/AdaLN/caption/block weights; no sampler, final output projection, VAE decode or generation.",
    ])
    print(f"[LTX-2 PERF B0] blocks={len(block_ids)} | load={block_load_ms:.0f}ms | forward-enqueue={block_forward_ms:.0f}ms | sync+GC+cache={block_cleanup_ms:.0f}ms | cleanup_interval={blocks_per_chunk} | clears={clear_count} | diagnostics={'on' if collect_diagnostics else 'off'} | total={elapsed:.0f}ms ({_format_elapsed_ms(elapsed)}) | test=PERF-06")
    del reader, vctx, actx, mask, modulation, vo, ao, vpe, ape, vcross, across
    gc.collect()
    torch.cuda.empty_cache()
    return report


class LTX2AVLatentBlockProbe:
    @classmethod
    def INPUT_TYPES(cls):
        from .dense_probe import _gguf_file_choices
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {"required": {
            "checkpoint": (choices,), "video_latent": ("LATENT",), "audio_latent": ("LATENT",),
            "video_context": ("LTX2_VIDEO_CONTEXT",), "audio_context": ("LTX2_AUDIO_CONTEXT",),
            "attention_mask": ("LTX2_ATTENTION_MASK",),
            "block_start": ("INT", {"default":10,"min":0,"max":47}),
            "block_count": ("INT", {"default":1,"min":1,"max":48}),
            "blocks_per_chunk": ("INT", {"default":1,"min":1,"max":48}),
            "timestep": ("FLOAT", {"default":0.5,"min":0.0,"max":1.0,"step":0.01}),
            "frame_rate": ("FLOAT", {"default":24.0,"min":1.0,"max":120.0,"step":1.0}),
            "causal_temporal_positioning": ("BOOLEAN", {"default":False}),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, checkpoint, video_latent, audio_latent, video_context, audio_context,
            attention_mask, block_start, block_count, blocks_per_chunk, timestep,
            frame_rate, causal_temporal_positioning):
        report = run_b51(checkpoint, video_latent, audio_latent, video_context, audio_context,
                         attention_mask, block_start, block_count, blocks_per_chunk,
                         timestep, frame_rate, causal_temporal_positioning)
        return {"ui":{"text":[report]},"result":(report,)}
