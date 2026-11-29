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

# Increment this identifier for every profiler revision pushed for user testing.
VERSION_TEST_NUMBER = "H3-VERSION-TEST-2026-11-29-005"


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
    TITLE = "H3 Projection Tile Repeatability Benchmark (Single Block)"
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
            from . import h3_transformer_ops as ops_module
            from . import h3_stream_linear as stream_module

            original_ops_tile = ops_module.CUDA_MIN_ROW_TILE
            original_stream_tile = stream_module.CUDA_MIN_ROW_TILE
            original_requests = {
                projection: int(projection.requested_row_tile)
                for projection in (
                    block.qkv_proj, block.out_proj, block.fc1, block.fc2
                )
            }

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

            stream_module.H3_STREAM_PROFILE_ENABLED = True
            original_attention = ops_module.streamed_attention

            def profiled_attention(*args, **kwargs):
                with torch.profiler.record_function("H3/Attention"):
                    return original_attention(*args, **kwargs)

            ops_module.streamed_attention = profiled_attention
            tile_results = []

            try:
                # Compare 128, 192, and 256 across five measured passes each.
                # Rotate candidate order to reduce order and thermal bias.
                # 512 remains excluded because prior testing showed a clear
                # regression. Each pass gets its own warm-up.
                candidate_order = (128, 192, 256, 192, 256, 128, 256, 128, 192, 256, 192, 128, 128, 256, 192)
                for pass_index, candidate_tile in enumerate(candidate_order, start=1):
                    ops_module.CUDA_MIN_ROW_TILE = candidate_tile
                    stream_module.CUDA_MIN_ROW_TILE = candidate_tile
                    block.to(device=device)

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

                    # Warm up each tile independently so allocator effects and
                    # first-use kernel setup are not charged to its measurement.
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

                    range_averages = {
                        event.key: event
                        for event in profiler.key_averages()
                    }

                    def get_range(label):
                        event = range_averages.get(label)
                        if event is None:
                            return (0.0, 0.0, 0)
                        cpu_ms = float(event.cpu_time_total or 0.0) / 1000.0
                        cuda_ms = float(
                            getattr(event, "device_time_total", 0.0) or 0.0
                        ) / 1000.0
                        return (cpu_ms, cuda_ms, int(event.count))

                    stage_names = (
                        "H3/QKV projection",
                        "H3/Attention output projection",
                        "H3/MLP FC1 projection",
                        "H3/MLP FC2 projection",
                        "H3/Attention",
                        "H3/Weight mmap read",
                        "H3/Q3K host staging",
                        "H3/Q3K H2D transfer",
                        "H3/Q3K Triton decode kernel",
                        "H3/Projection GEMM",
                    )
                    stage_lines = []
                    stage_values = {}
                    for label in stage_names:
                        cpu_ms, cuda_ms, calls = get_range(label)
                        stage_values[label] = {
                            "cpu_ms": cpu_ms,
                            "cuda_ms": cuda_ms,
                            "calls": calls,
                        }
                        stage_lines.append(
                            f"{label}: CPU total={cpu_ms:.2f} ms; "
                            f"CUDA total={cuda_ms:.2f} ms; calls={calls}"
                        )

                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    cuda_table = profiler.key_averages().table(
                        sort_by="self_cuda_time_total",
                        row_limit=8,
                    )
                    cpu_table = profiler.key_averages().table(
                        sort_by="self_cpu_time_total",
                        row_limit=8,
                    )
                    tile_results.append({
                        "tile": candidate_tile,
                        "pass": pass_index,
                        "elapsed": elapsed,
                        "peak_mib": peak_mib,
                        "stages": stage_values,
                        "stage_table": "\n".join(stage_lines),
                        "cuda_table": cuda_table,
                        "cpu_table": cpu_table,
                        "active_tiles": active_projection_tiles,
                    })

                    # Return the block to CPU between candidates. Restore its
                    # original requested tile so this diagnostic cannot leave
                    # the cached model configured to the final test candidate.
                    block.to(device="cpu")
                    for projection, requested in original_requests.items():
                        projection.requested_row_tile = requested
                        projection.row_tile = requested
                    gc.collect()
            finally:
                ops_module.streamed_attention = original_attention
                ops_module.CUDA_MIN_ROW_TILE = original_ops_tile
                stream_module.CUDA_MIN_ROW_TILE = original_stream_tile
                stream_module.H3_STREAM_PROFILE_ENABLED = False
                for projection, original in original_forwards:
                    projection.forward = original
                block.lora = previous_lora
                block.to(device="cpu")
                for projection, requested in original_requests.items():
                    projection.requested_row_tile = requested
                    projection.row_tile = requested
                del hidden_states, modulation_table, adaln_indices, position_ids, inv_freq
                gc.collect()

            baseline = next(result for result in tile_results if result["tile"] == 128)
            candidate_tiles = (128, 192, 256)
            grouped_results = {
                tile: [result for result in tile_results if result["tile"] == tile]
                for tile in candidate_tiles
            }

            def median_value(results, getter):
                return float(np.median([getter(result) for result in results]))

            summary_lines = [
                "Pass | Row tile | Wall time | GEMM CUDA | Attention CUDA | Host staging CPU | Peak VRAM"
            ]
            for result in tile_results:
                stages = result["stages"]
                summary_lines.append(
                    f"{result['pass']:>4} | {result['tile']:>8} | "
                    f"{result['elapsed']:.3f} s | "
                    f"{stages['H3/Projection GEMM']['cuda_ms']:.2f} ms | "
                    f"{stages['H3/Attention']['cuda_ms']:.2f} ms | "
                    f"{stages['H3/Q3K host staging']['cpu_ms']:.2f} ms | "
                    f"{result['peak_mib']:.1f} MiB"
                )
            summary_lines.append("")
            summary_lines.append("Median across five measured passes per tile:")
            summary_lines.append(
                "Row tile | Median wall time | Median GEMM CUDA | Median attention CUDA | "
                "Median host staging CPU | Median peak VRAM"
            )
            for tile, results in grouped_results.items():
                summary_lines.append(
                    f"{tile:>8} | "
                    f"{median_value(results, lambda r: r['elapsed']):.3f} s | "
                    f"{median_value(results, lambda r: r['stages']['H3/Projection GEMM']['cuda_ms']):.2f} ms | "
                    f"{median_value(results, lambda r: r['stages']['H3/Attention']['cuda_ms']):.2f} ms | "
                    f"{median_value(results, lambda r: r['stages']['H3/Q3K host staging']['cpu_ms']):.2f} ms | "
                    f"{median_value(results, lambda r: r['peak_mib']):.1f} MiB"
                )
            tile_benchmark_table = "\n".join(summary_lines)
            stage_table = "\n\n".join(
                f"ROW TILE {tile} (first measured pass)\n{results[0]['stage_table']}"
                for tile, results in grouped_results.items()
            )
            cuda_table = "\n\n".join(
                f"ROW TILE {tile} (first measured pass)\n{results[0]['cuda_table']}"
                for tile, results in grouped_results.items()
            )
            cpu_table = baseline["cpu_table"]
            elapsed = median_value(grouped_results[128], lambda r: r["elapsed"])
            peak_mib = median_value(grouped_results[128], lambda r: r["peak_mib"])
            active_projection_tiles = baseline["active_tiles"]
            runtime_tile_state_after_move = {
                "block_device": "cpu (restored after each pass)",
                "baseline_row_tile": 128,
                "tested_row_tiles": list(candidate_tiles),
                "measured_passes_per_tile": 5,
            }
        report = (
            "H3 PROJECTION ROW-TILE BENCHMARK\n"
            "=====================================\n"
            f"Checkpoint: {handle.path}\n"
            f"Block: {int(block_index) + 1}/50\n"
            f"FL2VA packed sequence: {sequence_length:,} tokens\n"
            f"Layout: text={int(text_tokens):,}, video latent="
            f"{int(latent_t)}x{int(latent_h)}x{int(latent_w)}, "
            f"audio latent={int(audio_t)} steps\n"
            "Profiler diagnostic build: H3-STREAM-DIAG-2026-11-29-H\n"
            f"Version test number: {VERSION_TEST_NUMBER}\n"
            f"Profiler source: {__file__}\n"
            f"Transformer block class source: {inspect.getsourcefile(H3TransformerBlock)}\n"
            f"Imported CUDA_MIN_ROW_TILE: {int(CUDA_MIN_ROW_TILE)}\n"
            f"Original block tile state: {runtime_tile_state_before}\n"
            f"Tile state after benchmark: {runtime_tile_state_after_move}\n"
            "Tested row tiles: 128, 192, 256 (one warm-up and five measured passes each; rotated order)\n"
            "ROW-TILE COMPARISON\n"
            "-------------------\n"
            f"{tile_benchmark_table}\n\n"
            "MAJOR H3 STAGES (inclusive profiler ranges)\n"
            "-------------------------------------------\n"
            f"{stage_table}\n\n"
            "TOP CPU OPERATORS (128-row baseline)\n"
            "------------------------------------\n"
            f"{cpu_table}\n\n"
            "TOP CUDA OPERATORS (per row tile)\n"
            "-------------------------------------\n"
            f"{cuda_table}\n\n"
            "Notes: one actual checkpoint-backed H3 transformer block was benchmarked at each row tile; "
            "the activation values were synthetic, while FL2VA token layout, "
            "checkpoint AdaLN projection, RoPE frequencies, quantized weights, "
            "and the active attention dispatch were real. Stage timings include CPU-side "
            "projection/decode work and CUDA work inside each labelled range. "
            "Each candidate uses identical synthetic activations and real checkpoint weights. "
            "The measured times are profiler-instrumented and are not full-sampler "
            "speed estimates. The model block is restored to its original CPU tile setting. "
            "No video was generated."
        )
        log.info("%s", report)
        return {"ui": {"text": [report]}, "result": (report,)}
