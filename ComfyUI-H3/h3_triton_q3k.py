"""Triton Q3_K block dequantization for streamed H3 projections.

This kernel replaces the many small PyTorch bit-unpacking operations with
one Triton launch per streamed row tile. The FP32 matrix multiplication
remains in PyTorch, preserving the existing projection arithmetic.
"""
from __future__ import annotations

import numpy as np
import torch
from contextlib import nullcontext


def _q3k_profile_range(name):
    try:
        from . import h3_stream_linear
        return h3_stream_linear._stream_profile_range(name)
    except (ImportError, AttributeError):
        return nullcontext()

try:
    import triton
    import triton.language as tl
except ImportError as exc:
    triton = None
    tl = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


if triton is not None:
    @triton.jit
    def _q3k_decode_kernel(P, O, BLOCKS: tl.constexpr):
        block = tl.program_id(0)
        i = tl.arange(0, 256)

        # GGML Q3_K stores two high-bit planes and four 2-bit groups
        # for each of two 128-value chunks.
        chunk = i // 128
        within_chunk = i % 128
        group = within_chunk // 32
        within_group = within_chunk % 32
        half = within_group // 16
        lane = within_group % 16

        q_offset = 32 + chunk * 32 + half * 16 + lane
        q_byte = tl.load(P + block * 110 + q_offset)
        low = (q_byte.to(tl.int32) >> (group * 2)) & 3

        h_offset = half * 16 + lane
        h_byte = tl.load(P + block * 110 + h_offset).to(tl.int32)
        high_mask = 1 << (chunk * 4 + group)
        high_present = (h_byte & high_mask) != 0
        quant = low - tl.where(high_present, 0, 4)

        scale_index = chunk * 8 + group * 2 + half
        scale_byte_index = tl.where(
            scale_index < 8,
            scale_index,
            scale_index - 8,
        )
        scale_byte = tl.load(
            P + block * 110 + 96 + scale_byte_index
        ).to(tl.int32)
        low_scale = tl.where(
            scale_index < 8,
            scale_byte & 15,
            scale_byte >> 4,
        )
        high_scale_byte = tl.load(
            P + block * 110 + 104 + (scale_index % 4)
        ).to(tl.int32)
        high_scale = (
            high_scale_byte >> (2 * (scale_index // 4))
        ) & 3
        scale = (low_scale | (high_scale << 4)) - 32

        d_ptr = (P + block * 110 + 108).to(tl.pointer_type(tl.float16))
        d = tl.load(d_ptr).to(tl.float32)
        value = d * scale.to(tl.float32) * quant.to(tl.float32)
        tl.store(O + block * 256 + i, value)


def decode_q3k_triton(raw, row_count, input_width, device):
    """Decode a streamed Q3_K tile to FP32 on the requested CUDA device."""
    if triton is None:
        raise RuntimeError(
            "Triton Q3_K decode requested, but Triton is unavailable."
        ) from _IMPORT_ERROR
    if torch.device(device).type != "cuda":
        raise ValueError("Triton Q3_K decode requires a CUDA device.")
    if input_width % 256:
        raise ValueError(f"Q3_K input width must be divisible by 256: {input_width}")

    block_count = row_count * (input_width // 256)
    # Pageable host memory makes each small H2D transfer block the CPU
    # until CUDA has consumed it. Pin this tile and enqueue the transfer
    # asynchronously; the decode kernel is launched on the same current
    # stream, so stream ordering guarantees the bytes are ready before use.
    with _q3k_profile_range("H3/Q3K host staging"):
        packed_cpu = torch.from_numpy(
            np.frombuffer(raw, dtype=np.uint8).copy()
        ).pin_memory()
    with _q3k_profile_range("H3/Q3K H2D transfer"):
        packed = packed_cpu.to(device=device, non_blocking=True)
    expected = block_count * 110
    if packed.numel() != expected:
        raise ValueError(f"Q3_K tile byte count mismatch: {packed.numel()} != {expected}")

    output = torch.empty(
        (block_count * 256,),
        device=device,
        dtype=torch.float32,
    )
    with _q3k_profile_range("H3/Q3K Triton decode kernel"):
        _q3k_decode_kernel[(block_count,)](packed, output, block_count, num_warps=4)

    # Keep the pinned source alive with the decoded tile until its consumer
    # releases the output. This avoids recycling host storage before the
    # asynchronous H2D copy has completed.
    output._h3_pinned_source = packed_cpu
    return output.reshape(row_count, input_width)
