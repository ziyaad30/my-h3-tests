"""On-demand single-block profiler for the active MiniMax H3 FL2VA runtime."""

from __future__ import annotations

import gc
import logging
import time

import numpy as np
import torch

from .h3_adaln import AUDIO, TEXT, VIDEO, StreamingAdaLN
from .h3_engine import HIDDEN_SIZE, build_packed_layout
import inspect

from .h3_transformer_ops import CUDA_MIN_ROW_TILE, H3TransformerBlock, read_checkpoint_vector

log = logging.getLogger("MiniMax H3")


class H3PerformanceProfiler:
    """Profile one real checkpoint-backed H3 block with synthetic FL2VA inputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "text_tokens": ("INT", {"default": 151, "min": 1, "max": 2048}),
                "latent_t": ("INT", {"default": 22, "min": 1, "max": 128}),
                "latent_h": ("INT", {"default": 16, "min": 2, "max": 256, "step": 2}),
                "latent_w": ("INT", {"default": 28, "min": 2, "max": 256, "step": 2}),
                "audio_t": ("INT", {"default": 122, "min": 1, "max": 4096}),
                "block_index": ("INT", {"default": 0, "min": 0, "max": 49}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "profile"
    CATEGORY = "MiniMax H3/Diagnostics"
    TITLE = "H3 Performance Profiler (Single Block)"
    OUTPUT_NODE = True

    @torch.inference_mode()
    def profile(
        self,
        model,
        text_tokens,
        latent_t,
        latent_h,
        latent_w,
        audio_t,
        block_index,
        seed,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 profiling requires CUDA, but CUDA is unavailable.")

        transformer = getattr(model, "model", None)
        handle = getattr(transformer, "handle", None)
        blocks = getattr(transformer, "blocks", None)
        if (
            handle is None
            or handle.closed
            or handle.gguf is None
            or blocks is None
            or len(blocks) != 50
        ):
            raise TypeError(
                "Connect the MODEL output from H3 Model Loader_prototype "
                "or H3 Model Loader. The model must contain the active "
                "50-block H3 checkpoint runtime."
            )

        if not 0 <= int(block_index) < len(blocks):
            raise ValueError("block_index must be between 0 and 49.")
        if int(latent_h) % 2 or int(latent_w) % 2:
            raise ValueError("latent_h and latent_w must both be even numbers.")

        import comfy.model_management

        device = comfy.model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError(f"H3 profiling needs a CUDA device; ComfyUI selected {device}.")

        # Reuse ComfyUI's existing patcher and mapped checkpoint. Never open a
        # second GGUF mapping or create another copy of the 50-block runtime.
        comfy.model_management.load_models_gpu([model], memory_required=0)

        with handle.execution_lock:
            if handle.closed or handle.gguf is None:
                raise RuntimeError("The H3 checkpoint was closed before profiling began.")

            layout = build_packed_layout(
                text_length=int(text_tokens),
                latent_t=int(latent_t),
                latent_h=int(latent_h),
                latent_w=int(latent_w),
                audio_t=int(audio_t),
                keyframes=[],
            )
            sequence_length = int(layout["seq_len"])

            # Match the active FL2VA packed stream's modality and timestep
            # indexing. Activations are synthetic; AdaLN and RoPE parameters
            # are read from the real checkpoint.
            token_tags = np.empty(sequence_length, dtype=np.int64)
            timestep_indices = np.empty(sequence_length, dtype=np.int64)
            for start, end, kind in layout["segments"]:
                if kind == "text":
                    tag, timestep_index = TEXT, 0
                elif kind == "audio":
                    tag, timestep_index = AUDIO, 1
                elif kind in ("cond", "video"):
                    tag, timestep_index = VIDEO, 0
                else:
                    raise RuntimeError(f"Unsupported FL2VA segment kind: {kind}")
                token_tags[start:end] = tag
                timestep_indices[start:end] = timestep_index

            adaln = StreamingAdaLN(handle.gguf, row_tile=512)
            modulation_table, adaln_indices = adaln.project_block(
                block_index=int(block_index),
                timesteps=np.asarray([0.5, 0.6], dtype=np.float32),
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                device="cpu",
            )
            position_ids = layout["position_ids"].to(dtype=torch.float32)
            inv_freq = read_checkpoint_vector(handle.gguf, "rope.inv_freq").float()

            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            hidden_states = torch.randn(
                (sequence_length, HIDDEN_SIZE),
                generator=generator,
                dtype=torch.float32,
                device="cpu",
            )

            block = blocks[int(block_index)]
            previous_lora = block.lora
            block.lora = None
            runtime_tile_state_before = {
                "block_device": str(block.device),
                "block_row_tile": int(block.row_tile),
                "projections": {
                    label: {
                        "row_tile": int(projection.row_tile),
                        "requested_row_tile": int(projection.requested_row_tile),
                        "device": str(projection.device),
                    }
                    for label, projection in (
                        ("QKV", block.qkv_proj),
                        ("Output", block.out_proj),
                        ("MLP FC1", block.fc1),
                        ("MLP FC2", block.fc2),
                    )
                },
            }
            block.to(device=device)
            runtime_tile_state_after_move = {
                "block_device": str(block.device),
                "block_row_tile": int(block.row_tile),
                "projections": {
                    label: {
                        "row_tile": int(projection.row_tile),
                        "requested_row_tile": int(projection.requested_row_tile),
                        "device": str(projection.device),
                    }
                    for label, projection in (
                        ("QKV", block.qkv_proj),
                        ("Output", block.out_proj),
                        ("MLP FC1", block.fc1),
                        ("MLP FC2", block.fc2),
                    )
                },
            }
            try:
                # Warm up this exact sequence shape so first-use Triton JIT
                # compilation is not mixed into the measured profile.
                _ = block(
                    hidden_states,
                    modulation_table,
                    adaln_indices,
                    position_ids,
                    inv_freq,
                )
                del _
                torch.cuda.synchronize(device)
                gc.collect()
                torch.cuda.reset_peak_memory_stats(device)

                # Capture the actual CUDA-side projection settings before the
                # block is moved back to CPU in the cleanup path below.
                active_projection_tiles = {
                    label: {
                        "row_tile": int(projection.row_tile),
                        "requested_row_tile": int(projection.requested_row_tile),
                        "token_tile": int(projection.token_tile),
                        "device": str(projection.device),
                    }
                    for label, projection in (
                        ("QKV", block.qkv_proj),
                        ("Output", block.out_proj),
                        ("MLP FC1", block.fc1),
                        ("MLP FC2", block.fc2),
                    )
                }

                from . import h3_transformer_ops as ops_module

                # Label the four streamed checkpoint projections and the
                # active attention implementation so their inclusive CPU/CUDA
                # times can be separated in the profiler output.
                projection_labels = (
                    ("H3/QKV projection", block.qkv_proj),
                    ("H3/Attention output projection", block.out_proj),
                    ("H3/MLP FC1 projection", block.fc1),
                    ("H3/MLP FC2 projection", block.fc2),
                )
                original_forwards = []

                def make_profiled_forward(original_forward, label):
                    def profiled_forward(*args, **kwargs):
                        with torch.profiler.record_function(label):
                            return original_forward(*args, **kwargs)
                    return profiled_forward

                for label, projection in projection_labels:
                    original = projection.forward
                    original_forwards.append((projection, original))
                    projection.forward = make_profiled_forward(original, label)

                from . import h3_stream_linear as stream_module
                stream_module.H3_STREAM_PROFILE_ENABLED = True

                original_attention = ops_module.streamed_attention

                def profiled_attention(*args, **kwargs):
                    with torch.profiler.record_function("H3/Attention"):
                        return original_attention(*args, **kwargs)

                ops_module.streamed_attention = profiled_attention
                try:
                    activities = [
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                    start_time = time.perf_counter()
                    with torch.profiler.profile(
                        activities=activities,
                        record_shapes=False,
                        profile_memory=False,
                        with_stack=False,
                    ) as profiler:
                        _ = block(
                            hidden_states,
                            modulation_table,
                            adaln_indices,
                            position_ids,
                            inv_freq,
                        )
                        del _
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - start_time
                finally:
                    ops_module.streamed_attention = original_attention
                    stream_module.H3_STREAM_PROFILE_ENABLED = False
                    for projection, original in original_forwards:
                        projection.forward = original

                # Read the actual record_function events rather than relying on
                # key_averages aggregation. This keeps the labelled range
                # timings aligned with the individual profiler records.
                range_events = {}
                for event in profiler.events():
                    if event.name in {
                        label for label, _projection in projection_labels
                    } | {
                        "H3/Attention",
                        "H3/Weight mmap read",
                        "H3/Q3K host staging",
                        "H3/Q3K H2D transfer",
                        "H3/Q3K Triton decode kernel",
                        "H3/Projection GEMM",
                    }:
                        range_events.setdefault(event.name, []).append(event)

                def event_cuda_time_us(event):
                    # PyTorch 2.9 uses device_time_total for accelerator
                    # time. Avoid touching the deprecated cuda_time_total
                    # property, which emits a FutureWarning.
                    value = getattr(event, "device_time_total", 0.0)
                    return float(value or 0.0)

                stage_lines = []
                for label, _projection in projection_labels:
                    matching = range_events.get(label, [])
                    if not matching:
                        stage_lines.append(f"{label}: no profiler event recorded")
                        continue
                    cpu_us = sum(float(event.cpu_time_total or 0.0) for event in matching)
                    cuda_us = sum(event_cuda_time_us(event) for event in matching)
                    stage_lines.append(
                        f"{label}: CPU total={cpu_us / 1000.0:.2f} ms; "
                        f"CUDA total={cuda_us / 1000.0:.2f} ms"
                    )
                matching_attention = range_events.get("H3/Attention", [])
                if matching_attention:
                    cpu_us = sum(float(event.cpu_time_total or 0.0) for event in matching_attention)
                    cuda_us = sum(event_cuda_time_us(event) for event in matching_attention)
                    stage_lines.append(
                        f"H3/Attention: CPU total={cpu_us / 1000.0:.2f} ms; "
                        f"CUDA total={cuda_us / 1000.0:.2f} ms"
                    )
                else:
                    stage_lines.append("H3/Attention: no profiler event recorded")
                for label in (
                    "H3/Weight mmap read",
                    "H3/Q3K host staging",
                    "H3/Q3K H2D transfer",
                    "H3/Q3K Triton decode kernel",
                    "H3/Projection GEMM",
                ):
                    matching = range_events.get(label, [])
                    if not matching:
                        stage_lines.append(f"{label}: no profiler event recorded")
                        continue
                    cpu_us = sum(float(event.cpu_time_total or 0.0) for event in matching)
                    cuda_us = sum(event_cuda_time_us(event) for event in matching)
                    stage_lines.append(
                        f"{label}: CPU total={cpu_us / 1000.0:.2f} ms; "
                        f"CUDA total={cuda_us / 1000.0:.2f} ms; "
                        f"calls={len(matching)}"
                    )
                stage_table = "\n".join(stage_lines)

                cpu_table = profiler.key_averages().table(
                    sort_by="self_cpu_time_total",
                    row_limit=18,
                )
                try:
                    cuda_table = profiler.key_averages().table(
                        sort_by="self_cuda_time_total",
                        row_limit=12,
                    )
                except Exception as exc:
                    cuda_table = f"CUDA operator summary unavailable: {exc}"

                peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            finally:
                block.lora = previous_lora
                block.to(device="cpu")
                del hidden_states, modulation_table, adaln_indices, position_ids, inv_freq
                gc.collect()

        report = (
            "H3 SINGLE-BLOCK PERFORMANCE PROFILE\n"
            "=====================================\n"
            f"Checkpoint: {handle.path}\n"
            f"Block: {int(block_index) + 1}/50\n"
            f"FL2VA packed sequence: {sequence_length:,} tokens\n"
            f"Layout: text={int(text_tokens):,}, video latent="
            f"{int(latent_t)}x{int(latent_h)}x{int(latent_w)}, "
            f"audio latent={int(audio_t)} steps\n"
            "Profiler diagnostic build: H3-STREAM-DIAG-2026-11-29-C\n"
            f"Profiler source: {__file__}\n"
            f"Transformer block class source: {inspect.getsourcefile(H3TransformerBlock)}\n"
            f"Imported CUDA_MIN_ROW_TILE: {int(CUDA_MIN_ROW_TILE)}\n"
            f"Block tile state before profiler .to(cuda): {runtime_tile_state_before}\n"
            f"Block tile state after profiler .to(cuda): {runtime_tile_state_after_move}\n"

            "Active CUDA projection tiles: "
            + ", ".join(
                f"{name}={values['row_tile']} rows "
                f"(requested={values['requested_row_tile']}, "
                f"token_tile={values['token_tile']}, device={values['device']})"
                for name, values in active_projection_tiles.items()
            )
            + "\n"
            f"Profiled block wall time (instrumented): {elapsed:.3f} s\n"
            f"Peak CUDA allocated during measured pass: {peak_mib:.1f} MiB\n\n"
            "MAJOR H3 STAGES (inclusive profiler ranges)\n"
            "-------------------------------------------\n"
            f"{stage_table}\n\n"
            "TOP CPU OPERATORS (PyTorch profiler)\n"
            "------------------------------------\n"
            f"{cpu_table}\n\n"
            "TOP CUDA OPERATORS (PyTorch profiler)\n"
            "-------------------------------------\n"
            f"{cuda_table}\n\n"
            "Notes: one actual checkpoint-backed H3 transformer block was run; "
            "the activation values were synthetic, while FL2VA token layout, "
            "checkpoint AdaLN projection, RoPE frequencies, quantized weights, "
            "and the active attention dispatch were real. Stage timings include CPU-side "
            "projection/decode work and CUDA work inside each labelled range. "
            "The measured time is profiler-instrumented and is not a full-sampler "
            "speed estimate. "
            "No video was generated."
        )
        log.info("%s", report)
        return {"ui": {"text": [report]}, "result": (report,)}
