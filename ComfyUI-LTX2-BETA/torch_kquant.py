"""Pure-PyTorch CUDA Q3_K/Q5_K linear backend (no Triton kernels)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _half_from_bits(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    bits = lo.to(torch.int32) | (hi.to(torch.int32) << 8)
    return bits.to(torch.uint16).view(torch.float16).to(torch.float32)


def _decode_rows(packed: torch.Tensor, row_start: int, row_end: int,
                 blocks_per_row: int, quant_kind: int) -> torch.Tensor:
    """Decode only [row_start:row_end] into an FP32 CUDA tile."""
    block_bytes = 110 if quant_kind == 11 else 176
    rows = packed.view(-1, blocks_per_row, block_bytes)[row_start:row_end]
    device = packed.device
    lane = torch.arange(256, device=device, dtype=torch.int64)
    if quant_kind == 11:  # Q3_K
        group, sublane = lane // 16, lane % 16
        ql = rows[:, :, 32 + (group // 8) * 32 + (group % 2) * 16 + sublane].to(torch.int32)
        ql = (ql >> (((group // 2) % 4) * 2)) & 3
        qh = rows[:, :, sublane + (group % 2) * 16].to(torch.int32)
        qh = ((qh >> (group // 2)) & 1) ^ 1
        low = rows[:, :, 96 + (group % 8)].to(torch.int32)
        high = rows[:, :, 104 + (group % 4)].to(torch.int32)
        scale = ((low >> ((group // 8) * 4)) & 15) | (((high >> ((group // 4) * 2)) & 3) << 4)
        scale = scale - 32
        d = _half_from_bits(rows[:, :, 108], rows[:, :, 109])
        decoded = d[:, :, None] * scale.to(torch.float32)[None, None, :] * (
            ql - (qh << 2)
        ).to(torch.float32)
    elif quant_kind == 13:  # Q5_K
        group, sublane = lane // 32, lane % 32
        ql = rows[:, :, 48 + (group // 2) * 32 + sublane].to(torch.int32)
        ql = (ql >> ((group % 2) * 4)) & 15
        qh = rows[:, :, 16 + sublane].to(torch.int32)
        q = ql | (((qh >> group) & 1) << 4)
        ds = rows[:, :, 4 + (group % 4)].to(torch.int32)
        ms = rows[:, :, 8 + (group % 4)].to(torch.int32)
        mix = rows[:, :, 12 + (group % 4)].to(torch.int32)
        scale = torch.where(group < 4, ds & 63, (mix & 15) | ((ds >> 2) & 48))
        minimum = torch.where(group < 4, ms & 63, (mix >> 4) | ((ms >> 2) & 48))
        d = _half_from_bits(rows[:, :, 0], rows[:, :, 1])
        dmin = _half_from_bits(rows[:, :, 2], rows[:, :, 3])
        decoded = (
            d[:, :, None] * scale.to(torch.float32)[None, None, :] * q.to(torch.float32)
            - dmin[:, :, None] * minimum.to(torch.float32)[None, None, :]
        )
    else:
        raise ValueError(f"Unsupported K-quant kind: {quant_kind}")
    return decoded.reshape(row_end - row_start, blocks_per_row * 256).contiguous()


def torch_kquant_linear(packed_weights: torch.Tensor, input_matrix: torch.Tensor,
                        output_matrix: torch.Tensor, rows: int, columns: int,
                        blocks_per_row: int, quant_kind: int, block_bytes: int,
                        row_chunk: int = 16) -> torch.Tensor:
    """Packed quantized linear using PyTorch CUDA ops; never materializes a full matrix."""
    if not (packed_weights.is_cuda and packed_weights.dtype == torch.uint8 and packed_weights.ndim == 1):
        raise TypeError("Packed weights must be a flat CUDA uint8 tensor")
    if not (input_matrix.is_cuda and input_matrix.dtype == torch.float32 and input_matrix.ndim == 2):
        raise TypeError("Input must be a CUDA float32 token matrix")
    if not (output_matrix.is_cuda and output_matrix.dtype == torch.float32 and output_matrix.ndim == 2):
        raise TypeError("Output must be a CUDA float32 token matrix")
    if columns != blocks_per_row * 256 or input_matrix.shape[1] != columns:
        raise ValueError("K-quant input width does not match its block layout")
    if output_matrix.shape != (input_matrix.shape[0], rows):
        raise ValueError("K-quant output shape mismatch")
    expected_bytes = rows * blocks_per_row * block_bytes
    if packed_weights.numel() != expected_bytes:
        raise ValueError(f"Packed byte count {packed_weights.numel()} != expected {expected_bytes}")
    if row_chunk < 1:
        raise ValueError("row_chunk must be positive")

    # Decode and multiply a small output-row tile at a time. Peak dequantized
    # weight storage is row_chunk * input_width * 4 bytes, not the full matrix.
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        weight_tile = _decode_rows(packed_weights, start, end, blocks_per_row, quant_kind)
        output_matrix[:, start:end] = F.linear(input_matrix, weight_tile)
        del weight_tile
    return output_matrix
