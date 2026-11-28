"""Optional fused FP32 online attention for Turing GPUs.

This module is imported only when H3_TRITON_ATTENTION=1. The original
PyTorch streamed-attention implementation remains the default and fallback.
The kernel keeps the same query/key tile sizes and online-softmax algorithm,
but performs the key loop inside one Triton launch per (query tile, head).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError as exc:
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = exc
else:
    _TRITON_IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def _h3_online_attention_kernel(
        Q, K, V, O,
        T: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        query_block = tl.program_id(0)
        head = tl.program_id(1)

        query_rows = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
        key_rows = tl.arange(0, BLOCK_N)
        channels = tl.arange(0, BLOCK_D)

        q_ptrs = (
            Q
            + query_rows[:, None] * stride_qt
            + head * stride_qh
            + channels[None, :] * stride_qd
        )
        q_block = tl.load(
            q_ptrs,
            mask=(query_rows[:, None] < T) & (channels[None, :] < D),
            other=0.0,
        )

        running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        running_sum = tl.zeros((BLOCK_M,), tl.float32)
        running_output = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

        for key_start in range(0, T, BLOCK_N):
            key_indices = key_start + key_rows

            k_ptrs = (
                K
                + key_indices[None, :] * stride_kt
                + head * stride_kh
                + channels[:, None] * stride_kd
            )
            k_block = tl.load(
                k_ptrs,
                mask=(key_indices[None, :] < T) & (channels[:, None] < D),
                other=0.0,
            )

            scores = tl.dot(
                q_block,
                k_block,
                input_precision="ieee",
            ) * scale
            scores = tl.where(key_indices[None, :] < T, scores, float("-inf"))

            chunk_max = tl.max(scores, axis=1)
            new_max = tl.maximum(running_max, chunk_max)
            old_scale = tl.exp(running_max - new_max)

            probabilities = tl.exp(scores - new_max[:, None])
            chunk_sum = tl.sum(probabilities, axis=1)

            v_ptrs = (
                V
                + key_indices[:, None] * stride_vt
                + head * stride_vh
                + channels[None, :] * stride_vd
            )
            v_block = tl.load(
                v_ptrs,
                mask=(key_indices[:, None] < T) & (channels[None, :] < D),
                other=0.0,
            )

            weighted_values = tl.dot(
                probabilities,
                v_block,
                input_precision="ieee",
            )

            running_output = (
                running_output * old_scale[:, None] + weighted_values
            )
            running_sum = running_sum * old_scale + chunk_sum
            running_max = new_max

        result = running_output / tl.maximum(
            running_sum[:, None],
            1.1754943508222875e-38,
        )

        output_ptrs = (
            O
            + query_rows[:, None] * (H * D)
            + head * D
            + channels[None, :]
        )
        tl.store(
            output_ptrs,
            result,
            mask=(query_rows[:, None] < T) & (channels[None, :] < D),
        )


def triton_attention(q, k, v, query_chunk=16, key_chunk=128):
    """Run fused FP32 online attention on a supported Turing CUDA device."""
    if triton is None:
        raise RuntimeError(
            "H3_TRITON_ATTENTION=1, but Triton could not be imported. "
            "Install a Triton build compatible with this ComfyUI/PyTorch "
            "environment, or unset H3_TRITON_ATTENTION."
        ) from _TRITON_IMPORT_ERROR

    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise RuntimeError("Fused H3 attention requires Q, K and V on the same CUDA device.")
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Q, K and V must have matching [tokens, heads, head_dim] shapes.")

    tokens, heads, dim = q.shape
    if tokens < 1:
        raise ValueError("Attention received zero tokens.")
    if dim != 128 or query_chunk != 16 or key_chunk != 128:
        raise RuntimeError(
            "The experimental Triton kernel currently supports only "
            "head_dim=128, query_chunk=16 and key_chunk=128."
        )

    capability = torch.cuda.get_device_capability(q.device)
    if capability != (7, 5):
        raise RuntimeError(
            f"The experimental kernel is gated to Turing sm75; got sm{capability[0]}{capability[1]}."
        )

    version = tuple(int(part) for part in triton.__version__.split("+")[0].split(".")[:2])
    if version != (3, 2):
        raise RuntimeError(
            f"Triton {triton.__version__} is not enabled for this sm75 experiment. "
            "Use a Triton 3.2.x build for Turing, or unset H3_TRITON_ATTENTION."
        )

    # The reference path always performs attention arithmetic in FP32.
    q32 = q.float()
    k32 = k.float()
    v32 = v.float()
    output = torch.empty(
        (tokens, heads, dim),
        device=q.device,
        dtype=torch.float32,
    )

    _h3_online_attention_kernel[
        (triton.cdiv(tokens, 16), heads)
    ](
        q32, k32, v32, output,
        tokens, heads, dim,
        q32.stride(0), q32.stride(1), q32.stride(2),
        k32.stride(0), k32.stride(1), k32.stride(2),
        v32.stride(0), v32.stride(1), v32.stride(2),
        1.0 / math.sqrt(dim),
        BLOCK_M=16,
        BLOCK_N=128,
        BLOCK_D=128,
        num_warps=4,
        num_stages=1,
    )
    return output
