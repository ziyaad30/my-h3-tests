"""Test 016: fused Q3_K/Q5_K decode and matrix-vector multiplication with Triton."""
from __future__ import annotations

import os

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader

# Keep Triton optional at package-import time. JIT kernels must be module globals.
try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _ltx2_fused_kquant_matvec(
        weights_ptr,
        vector_ptr,
        output_ptr,
        columns: _tl.constexpr,
        blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr,
        block_bytes: _tl.constexpr,
        TILE: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        col = _tl.arange(0, TILE)
        block_index = col // 256
        in_block = col % 256
        row_base = row * blocks_per_row * block_bytes
        block_base = row_base + block_index * block_bytes

        if quant_kind == 11:  # Q3_K
            group = in_block // 16
            lane = in_block % 16

            ql_byte = _tl.load(
                weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3

            hmask_byte = _tl.load(
                weights_ptr + block_base + lane + (group % 2) * 16
            ).to(_tl.int32)
            qh = ((hmask_byte >> (group // 2)) & 1) ^ 1

            low_byte = _tl.load(
                weights_ptr + block_base + 96 + (group % 8)
            ).to(_tl.int32)
            high_byte = _tl.load(
                weights_ptr + block_base + 104 + (group % 4)
            ).to(_tl.int32)
            low_scale = (low_byte >> ((group // 8) * 4)) & 15
            high_scale = (high_byte >> ((group // 4) * 2)) & 3
            scale = (low_scale | (high_scale << 4)) - 32

            d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
            d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
            d_bits = d_lo | (d_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)

        else:  # Q5_K
            group = in_block // 32
            lane = in_block % 32

            ql_byte = _tl.load(
                weights_ptr + block_base + 48 + (group // 2) * 32 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> ((group % 2) * 4)) & 15

            qh_byte = _tl.load(
                weights_ptr + block_base + 16 + lane
            ).to(_tl.int32)
            qh = (qh_byte >> group) & 1
            q = ql | (qh << 4)

            dscale_byte = _tl.load(
                weights_ptr + block_base + 4 + (group % 4)
            ).to(_tl.int32)
            mscale_byte = _tl.load(
                weights_ptr + block_base + 8 + (group % 4)
            ).to(_tl.int32)
            mixed_byte = _tl.load(
                weights_ptr + block_base + 12 + (group % 4)
            ).to(_tl.int32)
            direct_scale = dscale_byte & 63
            direct_min = mscale_byte & 63
            packed_scale = (mixed_byte & 15) | ((dscale_byte >> 2) & 48)
            packed_min = (mixed_byte >> 4) | ((mscale_byte >> 2) & 48)
            scale = _tl.where(group < 4, direct_scale, packed_scale)
            minimum = _tl.where(group < 4, direct_min, packed_min)

            d0_lo = _tl.load(weights_ptr + block_base).to(_tl.int32)
            d0_hi = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
            dm_lo = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
            dm_hi = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
            d_bits = d0_lo | (d0_hi << 8)
            dm_bits = dm_lo | (dm_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            dmin = dm_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)

        x = _tl.load(vector_ptr + col)
        product = decoded * x
        result = _tl.sum(product, axis=0)
        _tl.store(output_ptr + row, result)

    @_triton.jit
    def _ltx2_fused_kquant_matvec_batch(
        weights_ptr,
        input_ptr,
        output_ptr,
        columns: _tl.constexpr,
        blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr,
        block_bytes: _tl.constexpr,
        rows: _tl.constexpr,
        TILE: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        batch_index = _tl.program_id(1)
        col = _tl.arange(0, TILE)
        block_index = col // 256
        in_block = col % 256
        row_base = row * blocks_per_row * block_bytes
        block_base = row_base + block_index * block_bytes

        if quant_kind == 11:  # Q3_K
            group = in_block // 16
            lane = in_block % 16

            ql_byte = _tl.load(
                weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3

            hmask_byte = _tl.load(
                weights_ptr + block_base + lane + (group % 2) * 16
            ).to(_tl.int32)
            qh = ((hmask_byte >> (group // 2)) & 1) ^ 1

            low_byte = _tl.load(
                weights_ptr + block_base + 96 + (group % 8)
            ).to(_tl.int32)
            high_byte = _tl.load(
                weights_ptr + block_base + 104 + (group % 4)
            ).to(_tl.int32)
            low_scale = (low_byte >> ((group // 8) * 4)) & 15
            high_scale = (high_byte >> ((group // 4) * 2)) & 3
            scale = (low_scale | (high_scale << 4)) - 32

            d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
            d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
            d_bits = d_lo | (d_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)

        else:  # Q5_K
            group = in_block // 32
            lane = in_block % 32

            ql_byte = _tl.load(
                weights_ptr + block_base + 48 + (group // 2) * 32 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> ((group % 2) * 4)) & 15

            qh_byte = _tl.load(
                weights_ptr + block_base + 16 + lane
            ).to(_tl.int32)
            qh = (qh_byte >> group) & 1
            q = ql | (qh << 4)

            dscale_byte = _tl.load(
                weights_ptr + block_base + 4 + (group % 4)
            ).to(_tl.int32)
            mscale_byte = _tl.load(
                weights_ptr + block_base + 8 + (group % 4)
            ).to(_tl.int32)
            mixed_byte = _tl.load(
                weights_ptr + block_base + 12 + (group % 4)
            ).to(_tl.int32)
            direct_scale = dscale_byte & 63
            direct_min = mscale_byte & 63
            packed_scale = (mixed_byte & 15) | ((dscale_byte >> 2) & 48)
            packed_min = (mixed_byte >> 4) | ((mscale_byte >> 2) & 48)
            scale = _tl.where(group < 4, direct_scale, packed_scale)
            minimum = _tl.where(group < 4, direct_min, packed_min)

            d0_lo = _tl.load(weights_ptr + block_base).to(_tl.int32)
            d0_hi = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
            dm_lo = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
            dm_hi = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
            d_bits = d0_lo | (d0_hi << 8)
            dm_bits = dm_lo | (dm_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            dmin = dm_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)

        x = _tl.load(input_ptr + batch_index * columns + col)
        product = decoded * x
        result = _tl.sum(product, axis=0)
        _tl.store(output_ptr + batch_index * rows + row, result)



    @_triton.jit
    def _ltx2_fused_kquant_tiled_batch(
        weights_ptr, input_ptr, output_ptr,
        columns: _tl.constexpr, blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr, block_bytes: _tl.constexpr,
        rows: _tl.constexpr, token_count: _tl.constexpr,
        TILE_TOKENS: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        tokens = _tl.program_id(1) * TILE_TOKENS + _tl.arange(0, TILE_TOKENS)
        lane = _tl.arange(0, 256)
        accum = _tl.full((TILE_TOKENS,), 0.0, _tl.float32)
        row_base = row * blocks_per_row * block_bytes
        for block_index in range(blocks_per_row):
            block_base = row_base + block_index * block_bytes
            if quant_kind == 11:
                group = lane // 16
                sublane = lane % 16
                ql_byte = _tl.load(weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + sublane).to(_tl.int32)
                ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3
                hmask_byte = _tl.load(weights_ptr + block_base + sublane + (group % 2) * 16).to(_tl.int32)
                qh = ((hmask_byte >> (group // 2)) & 1) ^ 1
                low_byte = _tl.load(weights_ptr + block_base + 96 + (group % 8)).to(_tl.int32)
                high_byte = _tl.load(weights_ptr + block_base + 104 + (group % 4)).to(_tl.int32)
                scale = ((low_byte >> ((group // 8) * 4)) & 15) | (((high_byte >> ((group // 4) * 2)) & 3) << 4)
                scale = scale - 32
                d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
                d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
                d = (d_lo | (d_hi << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)
            else:
                group = lane // 32
                sublane = lane % 32
                ql_byte = _tl.load(weights_ptr + block_base + 48 + (group // 2) * 32 + sublane).to(_tl.int32)
                ql = (ql_byte >> ((group % 2) * 4)) & 15
                qh_byte = _tl.load(weights_ptr + block_base + 16 + sublane).to(_tl.int32)
                q = ql | (((qh_byte >> group) & 1) << 4)
                ds = _tl.load(weights_ptr + block_base + 4 + (group % 4)).to(_tl.int32)
                ms = _tl.load(weights_ptr + block_base + 8 + (group % 4)).to(_tl.int32)
                mix = _tl.load(weights_ptr + block_base + 12 + (group % 4)).to(_tl.int32)
                scale = _tl.where(group < 4, ds & 63, (mix & 15) | ((ds >> 2) & 48))
                minimum = _tl.where(group < 4, ms & 63, (mix >> 4) | ((ms >> 2) & 48))
                d0 = _tl.load(weights_ptr + block_base).to(_tl.int32)
                d1 = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
                m0 = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
                m1 = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
                d = (d0 | (d1 << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                dmin = (m0 | (m1 << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)
            x = _tl.load(
                input_ptr + tokens[:, None] * columns + block_index * 256 + lane[None, :],
                mask=tokens[:, None] < token_count, other=0.0,
            )
            accum += _tl.sum(x * decoded[None, :], axis=1)
        _tl.store(output_ptr + tokens * rows + row, accum, mask=tokens < token_count)

    _LTX2_FUSED_KQUANT_KERNEL = _ltx2_fused_kquant_matvec
    _LTX2_FUSED_KQUANT_BATCH_KERNEL = _ltx2_fused_kquant_matvec_batch
    _LTX2_FUSED_KQUANT_TILED_KERNEL = _ltx2_fused_kquant_tiled_batch
except Exception:
    _LTX2_FUSED_KQUANT_KERNEL = None
    _LTX2_FUSED_KQUANT_BATCH_KERNEL = None
    _LTX2_FUSED_KQUANT_TILED_KERNEL = None


def _fused_kquant_matvec_report(reader, sample_type, reference_chunk_blocks=4096):
    """Compare a fused Triton K-quant matvec with independent gguf-py CPU results."""
    import numpy as np

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "Test 016 requires PyTorch: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Test 016 requires CUDA; CPU fallback is disabled.")
    if _LTX2_FUSED_KQUANT_KERNEL is None:
        raise RuntimeError(
            "Test 016 could not define its Triton JIT kernel. "
            "Check that Triton imports successfully in this ComfyUI environment."
        )

    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 016 requires the independent gguf-py package (gguf.quants): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": (11, 110, Q3_K),
        "Q5_K": (13, 176, Q5_K),
    }
    quant_kind, block_bytes, reference_decoder = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == quant_kind
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")

    name, dims, ggml_type, relative_offset = candidates[0]
    if len(dims) != 2:
        raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}")

    # GGUF file order is [input_features, output_features].
    columns, rows = int(dims[0]), int(dims[1])
    if columns <= 0 or columns & (columns - 1):
        raise ValueError(
            f"Test 016 currently requires a power-of-two input width; got {columns}"
        )
    if columns % 256:
        raise ValueError(f"Input width {columns} is not divisible by 256")

    blocks_per_row = columns // 256
    total_blocks = rows * blocks_per_row
    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    if payload_size != total_blocks * block_bytes:
        raise ValueError(
            f"Payload size mismatch: {payload_size} != {total_blocks} * {block_bytes}"
        )
    if reference_chunk_blocks < blocks_per_row or reference_chunk_blocks % blocks_per_row:
        raise ValueError("Reference chunk size must contain complete matrix rows")

    # The encoded matrix is small (one 4096 x 4096 K-quant projection), so transfer
    # only its packed bytes. No decoded FP32 matrix is created on the GPU.
    with open(reader.path, "rb") as f:
        f.seek(absolute_offset)
        encoded = f.read(payload_size)
    if len(encoded) != payload_size:
        raise ValueError(
            f"Short tensor read: expected {payload_size} bytes, got {len(encoded)}"
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    packed_gpu = torch.from_numpy(
        np.frombuffer(encoded, dtype=np.uint8).copy()
    ).to(device=device)
    indices = np.arange(columns, dtype=np.float32)
    input_vector = np.sin(indices * np.float32(0.013)) + np.cos(
        indices * np.float32(0.007)
    )
    vector_gpu = torch.from_numpy(input_vector.copy()).to(device=device)
    output_gpu = torch.empty(rows, device=device, dtype=torch.float32)

    _LTX2_FUSED_KQUANT_KERNEL[(rows,)](
        packed_gpu,
        vector_gpu,
        output_gpu,
        columns,
        blocks_per_row,
        quant_kind,
        block_bytes,
        columns,
        num_warps=8,
    )
    torch.cuda.synchronize(device)
    fused_output = output_gpu.cpu().numpy()

    # Independent reference: gguf-py decodes each encoded chunk; NumPy computes
    # the reference matvec. The reference never uses the local Triton decoder.
    reference_output = np.empty(rows, dtype=np.float32)
    with open(reader.path, "rb") as f:
        for first_block in range(0, total_blocks, reference_chunk_blocks):
            count = min(reference_chunk_blocks, total_blocks - first_block)
            if count % blocks_per_row:
                raise ValueError("Final reference chunk is not row-aligned")
            f.seek(absolute_offset + first_block * block_bytes)
            chunk = f.read(count * block_bytes)
            if len(chunk) != count * block_bytes:
                raise ValueError(
                    f"Short reference read at block {first_block}: "
                    f"expected {count * block_bytes}, got {len(chunk)}"
                )
            raw = np.frombuffer(chunk, dtype=np.uint8).reshape(count, block_bytes)
            decoded = reference_decoder.dequantize_blocks(raw).reshape(
                -1, columns
            ).astype(np.float32, copy=False)
            chunk_output = decoded @ input_vector
            first_row = first_block // blocks_per_row
            reference_output[first_row:first_row + decoded.shape[0]] = chunk_output

    if not np.isfinite(fused_output).all() or not np.isfinite(reference_output).all():
        raise ValueError("Fused or reference output contains NaN or infinity")
    delta = np.abs(fused_output - reference_output)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(fused_output != reference_output))
    passed = bool(np.allclose(fused_output, reference_output, rtol=1e-4, atol=1e-4))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 016 | fused Triton packed K-quant matrix-vector comparison",
        f"QUANTIZATION: {sample_type}",
        f"CUDA DEVICE: {gpu_name}",
        f"COMPUTE CAPABILITY: {capability[0]}.{capability[1]}",
        f"PYTORCH VERSION: {torch.__version__}",
        f"TRITON VERSION: {_triton.__version__}",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"LOGICAL MATRIX: {rows} output rows x {columns} input columns",
        f"QUANTIZATION BLOCKS: {total_blocks}",
        f"PACKED WEIGHTS TRANSFERRED: {payload_size} bytes",
        "DECODED FP32 MATRIX ALLOCATED ON GPU: NO",
        f"OUTPUT VALUES: {rows}",
        f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL OUTPUT VALUES: {mismatch_count}/{rows}",
        "COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4",
        "COMPARISON: " + ("PASS" if passed else "FAIL"),
        "",
        "VALIDATION SCOPE:",
        "  Triton reads packed K-quant bytes on the GPU, decodes each row's",
        "  quantization blocks, and accumulates the matrix-vector product without",
        "  materializing a decoded FP32 weight matrix on the GPU.",
        "  The reference independently decodes bounded chunks with gguf-py and",
        "  computes the matvec with NumPy on the CPU. This does not test a full",
        "  transformer block or model inference.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2FusedKQuantTritonMatVec(LTX2GGUFInspect):
    RETURN_NAMES = ("fused_kquant_triton_matvec",)
    FUNCTION = "compare_fused_kquant_triton_matvec"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_fused_kquant_triton_matvec(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _fused_kquant_matvec_report(reader, sample_type)
        print(f"[LTX-2 TEST 016] {sample_type} fused Triton K-quant matvec completed")
        return {"ui": {"text": [report]}, "result": (report,)}



def _fused_kquant_linear(packed_weights, input_matrix, output_matrix, rows, columns, blocks_per_row, quant_kind, block_bytes):
    """Apply packed Q3_K/Q5_K weights to [tokens, in_features] with Triton."""
    if _LTX2_FUSED_KQUANT_BATCH_KERNEL is None:
        raise RuntimeError("Triton packed K-quant batched kernel is unavailable.")
    if input_matrix.ndim != 2 or output_matrix.ndim != 2:
        raise ValueError("Input and output must be two-dimensional token matrices.")
    if input_matrix.shape[1] != columns:
        raise ValueError(f"Expected {columns} input features, got {input_matrix.shape[1]}")
    if output_matrix.shape != (input_matrix.shape[0], rows):
        raise ValueError(
            f"Expected output shape {(input_matrix.shape[0], rows)}, got {tuple(output_matrix.shape)}"
        )
    token_count = int(input_matrix.shape[0])
    if token_count < 1:
        raise ValueError("At least one token vector is required.")
    _LTX2_FUSED_KQUANT_BATCH_KERNEL[(rows, token_count)](
        packed_weights, input_matrix, output_matrix, columns, blocks_per_row,
        quant_kind, block_bytes, rows, columns, num_warps=8,
    )
    return output_matrix



def _fused_kquant_tiled_linear(packed_weights, input_matrix, output_matrix, rows, columns, blocks_per_row, quant_kind, block_bytes, tile_tokens=4):
    """Reuse one decoded 256-value weight block across a tile of token vectors."""
    if _LTX2_FUSED_KQUANT_TILED_KERNEL is None:
        raise RuntimeError("Triton tiled packed K-quant kernel is unavailable.")
    if input_matrix.ndim != 2 or output_matrix.ndim != 2:
        raise ValueError("Input and output must be two-dimensional token matrices.")
    token_count = int(input_matrix.shape[0])
    if token_count < 1 or input_matrix.shape[1] != columns:
        raise ValueError("Invalid tiled linear input shape.")
    if tuple(output_matrix.shape) != (token_count, rows):
        raise ValueError("Invalid tiled linear output shape.")
    if tile_tokens not in (1, 2, 4, 8):
        raise ValueError("tile_tokens must be 1, 2, 4, or 8.")
    grid = (rows, _triton.cdiv(token_count, tile_tokens))
    _LTX2_FUSED_KQUANT_TILED_KERNEL[grid](
        packed_weights, input_matrix, output_matrix, columns, blocks_per_row,
        quant_kind, block_bytes, rows, token_count, tile_tokens, num_warps=4,
    )
    return output_matrix


def _fused_kquant_batched_matmul_report(reader, sample_type, batch_size=4, reference_chunk_blocks=4096, tiled=False):
    """Compare fused Triton packed-weight batched linear output with gguf-py."""
    import numpy as np

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "Test 017 requires PyTorch: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Test 017 requires CUDA; CPU fallback is disabled.")
    if tiled and _LTX2_FUSED_KQUANT_TILED_KERNEL is None:
        raise RuntimeError("Test 019 Triton tiled JIT kernel is unavailable.")
    if not tiled and _LTX2_FUSED_KQUANT_BATCH_KERNEL is None:
        raise RuntimeError("Test 017 Triton batched JIT kernel is unavailable.")

    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 017 requires the independent gguf-py package (gguf.quants): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {"Q3_K": (11, 110, Q3_K), "Q5_K": (13, 176, Q5_K)}
    quant_kind, block_bytes, reference_decoder = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == quant_kind
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    name, dims, ggml_type, relative_offset = candidates[0]
    if len(dims) != 2:
        raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}")

    columns, rows = int(dims[0]), int(dims[1])
    if columns <= 0 or columns & (columns - 1) or columns % 256:
        raise ValueError(f"Unsupported input width for Test 017: {columns}")
    blocks_per_row = columns // 256
    total_blocks = rows * blocks_per_row
    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    if payload_size != total_blocks * block_bytes:
        raise ValueError(f"Payload size mismatch: {payload_size} != {total_blocks * block_bytes}")
    if reference_chunk_blocks < blocks_per_row or reference_chunk_blocks % blocks_per_row:
        raise ValueError("Reference chunk size must contain complete matrix rows")

    with open(reader.path, "rb") as f:
        f.seek(absolute_offset)
        encoded = f.read(payload_size)
    if len(encoded) != payload_size:
        raise ValueError(f"Short tensor read: expected {payload_size}, got {len(encoded)}")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    packed_gpu = torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy()).to(device=device)

    indices = np.arange(columns, dtype=np.float32)
    input_matrix = np.stack([
        np.sin(indices * np.float32(0.013 + batch_index * 0.001))
        + np.cos(indices * np.float32(0.007 + batch_index * 0.0007))
        for batch_index in range(batch_size)
    ]).astype(np.float32, copy=False)
    input_gpu = torch.from_numpy(input_matrix.copy()).to(device=device)
    output_gpu = torch.empty((batch_size, rows), device=device, dtype=torch.float32)

    if tiled:
        _fused_kquant_tiled_linear(
            packed_gpu, input_gpu, output_gpu, rows, columns, blocks_per_row,
            quant_kind, block_bytes, tile_tokens=4,
        )
    else:
        _fused_kquant_linear(
            packed_gpu, input_gpu, output_gpu, rows, columns, blocks_per_row,
            quant_kind, block_bytes,
        )
    torch.cuda.synchronize(device)
    fused_output = output_gpu.cpu().numpy()

    reference_output = np.empty((batch_size, rows), dtype=np.float32)
    with open(reader.path, "rb") as f:
        for first_block in range(0, total_blocks, reference_chunk_blocks):
            count = min(reference_chunk_blocks, total_blocks - first_block)
            if count % blocks_per_row:
                raise ValueError("Final reference chunk is not row-aligned")
            f.seek(absolute_offset + first_block * block_bytes)
            chunk = f.read(count * block_bytes)
            if len(chunk) != count * block_bytes:
                raise ValueError(f"Short reference read at block {first_block}")
            raw = np.frombuffer(chunk, dtype=np.uint8).reshape(count, block_bytes)
            decoded = reference_decoder.dequantize_blocks(raw).reshape(
                -1, columns
            ).astype(np.float32, copy=False)
            chunk_output = input_matrix @ decoded.T
            first_row = first_block // blocks_per_row
            reference_output[:, first_row:first_row + decoded.shape[0]] = chunk_output

    if not np.isfinite(fused_output).all() or not np.isfinite(reference_output).all():
        raise ValueError("Batched fused or reference output contains NaN or infinity")
    delta = np.abs(fused_output - reference_output)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(fused_output != reference_output))
    passed = bool(np.allclose(fused_output, reference_output, rtol=1e-4, atol=1e-4))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        ("TEST 019 | tiled Triton packed K-quant batched linear comparison" if tiled else "TEST 017 | fused Triton packed K-quant batched linear comparison"),
        f"QUANTIZATION: {sample_type}",
        f"CUDA DEVICE: {gpu_name}",
        f"COMPUTE CAPABILITY: {capability[0]}.{capability[1]}",
        f"PYTORCH VERSION: {torch.__version__}",
        f"TRITON VERSION: {_triton.__version__}",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"LOGICAL WEIGHT MATRIX: {rows} output features x {columns} input features",
        f"INPUT MATRIX: {batch_size} token vectors x {columns} features",
        f"OUTPUT MATRIX: {batch_size} token vectors x {rows} features",
        f"QUANTIZATION BLOCKS: {total_blocks}",
        f"PACKED WEIGHTS TRANSFERRED: {payload_size} bytes",
        "DECODED FP32 WEIGHT MATRIX ALLOCATED ON GPU: NO",
        f"OUTPUT VALUES: {batch_size * rows}",
        f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL OUTPUT VALUES: {mismatch_count}/{batch_size * rows}",
        "COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4",
        "COMPARISON: " + ("PASS" if passed else "FAIL"),
        "",
        "VALIDATION SCOPE:",
        ("  Triton decodes each packed Q3_K/Q5_K weight block once per token tile." if tiled else "  Triton decodes packed Q3_K/Q5_K weights for multiple input vectors."),
        ("  The decoded 256-value block is shared across the token vectors in" if tiled else "  The operation uses one batched launch, without creating a decoded"),
        ("  that tile, without creating a decoded FP32 weight matrix on the GPU." if tiled else "  FP32 weight matrix on the GPU."),
        "  The independent reference uses gguf-py chunk decoding and NumPy",
        "  matrix multiplication on CPU. This tests a linear operation, not",
        "  a transformer block or full model inference.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


def _benchmark_kquant_kernel(torch, launch, device, warmup=10, iterations=50, rounds=5):
    """Measure GPU execution with CUDA events; return per-call milliseconds."""
    for _ in range(warmup):
        launch()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            launch()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return sorted(samples)[len(samples) // 2]


def _fused_kquant_benchmark_report(reader, sample_type):
    """Compare Test 017 and Test 019 GPU kernel latency on identical inputs."""
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Test 020 requires CUDA; CPU fallback is disabled.")
    if _LTX2_FUSED_KQUANT_BATCH_KERNEL is None or _LTX2_FUSED_KQUANT_TILED_KERNEL is None:
        raise RuntimeError("Test 020 requires both the Test 017 and Test 019 Triton kernels.")

    choices = {"Q3_K": (11, 110), "Q5_K": (13, 176)}
    if sample_type not in choices:
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    quant_kind, block_bytes = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == quant_kind
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    name, dims, ggml_type, relative_offset = candidates[0]
    if len(dims) != 2:
        raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}")
    columns, rows = int(dims[0]), int(dims[1])
    if columns <= 0 or columns & (columns - 1) or columns % 256:
        raise ValueError(f"Unsupported input width for Test 020: {columns}")
    blocks_per_row = columns // 256
    payload_size = reader.tensor_nbytes(dims, ggml_type)
    total_blocks = rows * blocks_per_row
    absolute_offset = reader.data_offset + int(relative_offset)
    if payload_size != total_blocks * block_bytes:
        raise ValueError("Tensor payload size does not match its quantization block layout.")
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    with open(reader.path, "rb") as f:
        f.seek(absolute_offset)
        encoded = f.read(payload_size)
    if len(encoded) != payload_size:
        raise ValueError(f"Short tensor read: expected {payload_size}, got {len(encoded)}")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    packed_gpu = torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy()).to(device=device)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 020 | Test 017 vs Test 019 Triton kernel benchmark",
        f"QUANTIZATION: {sample_type}",
        f"CUDA DEVICE: {gpu_name}",
        f"COMPUTE CAPABILITY: {capability[0]}.{capability[1]}",
        f"PYTORCH VERSION: {torch.__version__}",
        f"TRITON VERSION: {_triton.__version__}",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"LOGICAL WEIGHT MATRIX: {rows} output features x {columns} input features",
        f"PACKED WEIGHTS RESIDENT ON GPU: {payload_size} bytes",
        "TIMING METHOD: CUDA events; GPU execution only; no CPU reference or file I/O in timed region",
        "WARMUP LAUNCHES PER KERNEL: 10",
        "TIMED LAUNCHES PER ROUND: 50",
        "ROUNDS PER KERNEL: 5; reported latency is the median round time per launch",
        "",
    ]
    for batch_size in (1, 4, 8, 16):
        indices = np.arange(columns, dtype=np.float32)
        matrix = np.stack([
            np.sin(indices * np.float32(0.013 + i * 0.001))
            + np.cos(indices * np.float32(0.007 + i * 0.0007))
            for i in range(batch_size)
        ]).astype(np.float32, copy=False)
        input_gpu = torch.from_numpy(matrix.copy()).to(device=device)
        output_gpu = torch.empty((batch_size, rows), device=device, dtype=torch.float32)

        def baseline():
            _fused_kquant_linear(
                packed_gpu, input_gpu, output_gpu, rows, columns, blocks_per_row,
                quant_kind, block_bytes,
            )

        def tiled():
            _fused_kquant_tiled_linear(
                packed_gpu, input_gpu, output_gpu, rows, columns, blocks_per_row,
                quant_kind, block_bytes, tile_tokens=4,
            )

        # Compile both kernels and warm up before collecting any measurements.
        for _ in range(10):
            baseline()
            tiled()
        torch.cuda.synchronize(device)

        # Alternate measurement order to reduce systematic clock/order bias.
        baseline_times, tiled_times = [], []
        for round_index in range(5):
            if round_index % 2 == 0:
                baseline_times.append(_benchmark_kquant_kernel(torch, baseline, device, warmup=0, iterations=50, rounds=1))
                tiled_times.append(_benchmark_kquant_kernel(torch, tiled, device, warmup=0, iterations=50, rounds=1))
            else:
                tiled_times.append(_benchmark_kquant_kernel(torch, tiled, device, warmup=0, iterations=50, rounds=1))
                baseline_times.append(_benchmark_kquant_kernel(torch, baseline, device, warmup=0, iterations=50, rounds=1))
        baseline_ms = float(np.median(baseline_times))
        tiled_ms = float(np.median(tiled_times))
        speedup = baseline_ms / tiled_ms if tiled_ms > 0 else float("inf")
        baseline_tps = batch_size * 1000.0 / baseline_ms
        tiled_tps = batch_size * 1000.0 / tiled_ms
        lines.extend([
            f"TOKEN COUNT: {batch_size}",
            f"TEST 017 BASELINE MEDIAN: {baseline_ms:.6f} ms | {baseline_tps:.2f} tokens/s",
            f"TEST 019 TILED MEDIAN: {tiled_ms:.6f} ms | {tiled_tps:.2f} tokens/s",
            f"TILED SPEEDUP: {speedup:.4f}x",
            "",
        ])
    lines.extend([
        "BENCHMARK SCOPE:",
        "  Both kernels use the same packed weight buffer, input values, output shape,",
        "  GPU, and launch-count protocol. Packed-weight upload, input creation, CPU",
        "  reference decoding, and host file I/O are excluded from timed regions.",
        "  Results measure this isolated linear operation only, not transformer-layer",
        "  throughput or end-to-end model inference.",
    ])
    return "\n".join(lines)


class LTX2FusedKQuantTritonBenchmark(LTX2GGUFInspect):
    RETURN_NAMES = ("fused_kquant_triton_benchmark",)
    FUNCTION = "benchmark_fused_kquant_triton"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def benchmark_fused_kquant_triton(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _fused_kquant_benchmark_report(reader, sample_type)
        print(f"[LTX-2 TEST 020] {sample_type} Test 017 vs Test 019 benchmark completed")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2FusedKQuantTritonBatchedLinear(LTX2GGUFInspect):
    RETURN_NAMES = ("fused_kquant_triton_batched_linear",)
    FUNCTION = "compare_fused_kquant_triton_batched_linear"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_fused_kquant_triton_batched_linear(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _fused_kquant_batched_matmul_report(reader, sample_type)
        print(f"[LTX-2 TEST 017] {sample_type} fused Triton batched linear comparison completed")
        return {"ui": {"text": [report]}, "result": (report,)}


def _fused_kquant_token_sweep_report(reader, sample_type):
    """Validate the reusable packed linear primitive over increasing token counts."""
    batch_sizes = (1, 4, 8, 16)
    reports = []
    for batch_size in batch_sizes:
        report = _fused_kquant_batched_matmul_report(reader, sample_type, batch_size=batch_size)
        report = report.replace(
            "TEST 017 | fused Triton packed K-quant batched linear comparison",
            "TEST 018 | reusable Triton packed K-quant linear token sweep",
            1,
        )
        reports.append(report)
    return "\n\n".join(reports)


class LTX2FusedKQuantTritonTokenSweep(LTX2GGUFInspect):
    RETURN_NAMES = ("fused_kquant_triton_token_sweep",)
    FUNCTION = "compare_fused_kquant_triton_token_sweep"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_fused_kquant_triton_token_sweep(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _fused_kquant_token_sweep_report(reader, sample_type)
        print(f"[LTX-2 TEST 018] {sample_type} reusable Triton linear token sweep completed")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2FusedKQuantTritonTiledLinear(LTX2GGUFInspect):
    RETURN_NAMES = ("fused_kquant_triton_tiled_linear",)
    FUNCTION = "compare_fused_kquant_triton_tiled_linear"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_fused_kquant_triton_tiled_linear(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        reports = [
            _fused_kquant_batched_matmul_report(reader, sample_type, batch_size=n, tiled=True)
            for n in (1, 4, 8, 16)
        ]
        report = "\n\n".join(reports)
        print(f"[LTX-2 TEST 019] {sample_type} tiled Triton linear token sweep completed")
        return {"ui": {"text": [report]}, "result": (report,)}
