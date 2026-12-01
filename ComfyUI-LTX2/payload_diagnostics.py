"""Bounded tensor payload and K-quant diagnostics (Tests 008–011)."""
from __future__ import annotations

import os
import struct

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf, reader_type_name
from .gguf_inspect import GGUFReader


def _tensor_payload_probe_report(reader, sample_type):
    """Read a short, bounded payload prefix from one representative checkpoint tensor."""
    choices = {
        "F32 norm": ("transformer_blocks.0.attn1.q_norm.weight", 0),
        "BF16 timestep projection": ("adaln_single.emb.timestep_embedder.linear_1.weight", 30),
        "Q3_K attention projection": ("attn1.to_q.weight", 11),
        "Q5_K attention projection": ("attn1.to_q.weight", 13),
    }
    suffix, wanted_type = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(
            f"No tensor found for {sample_type} (path selector {suffix}, "
            f"type {reader_type_name(wanted_type)})"
        )
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=32)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 008 | {sample_type}",
        "SOURCE: bounded read from the GGUF tensor payload; no full tensor allocation.",
        f"DATA SECTION OFFSET: {reader.data_offset}",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"QUANT TYPE: {reader_type_name(payload['ggml_type'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"CALCULATED PAYLOAD SIZE: {payload['payload_size']} bytes",
        f"SAMPLED BYTES: {len(payload['sample'])}",
        f"FIRST BYTES (hex): {payload['sample'].hex(' ')}",
    ]
    if payload["ggml_type"] == 0 and len(payload["sample"]) >= 16:
        values = struct.unpack("<4f", payload["sample"][:16])
        lines.append("FIRST F32 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
    elif payload["ggml_type"] == 30 and len(payload["sample"]) >= 8:
        values = []
        for i in range(0, 8, 2):
            bits = struct.unpack("<H", payload["sample"][i:i + 2])[0] << 16
            values.append(struct.unpack("<f", struct.pack("<I", bits))[0])
        lines.append("FIRST BF16 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  Confirms the computed GGUF data-section location, tensor offset, encoded size,",
        "  and bounded payload read for this tensor type.",
        "  Q3_K/Q5_K bytes are not dequantized; this test does not validate numerical",
        "  matrix multiplication or load the full checkpoint.",
    ])
    return "\n".join(lines)





class LTX2TensorPayloadProbe(LTX2GGUFInspect):
    RETURN_NAMES = ("tensor_payload_probe",)
    FUNCTION = "probe_tensor_payload"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = ([
            "F32 norm",
            "BF16 timestep projection",
            "Q3_K attention projection",
            "Q5_K attention projection",
        ],)
        return base

    def probe_tensor_payload(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _tensor_payload_probe_report(reader, sample_type)
        print(f"[LTX-2 TEST 008] {sample_type} payload sample read")
        print(f"[LTX-2 TEST 008] data offset {reader.data_offset} | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}



def _tensor_payload_sweep_report(reader):
    """Read bounded prefixes from one representative tensor of each supported format."""
    choices = (
        ("F32 norm", "transformer_blocks.0.attn1.q_norm.weight", 0),
        ("BF16 timestep projection", "adaln_single.emb.timestep_embedder.linear_1.weight", 30),
        ("Q3_K attention projection", "attn1.to_q.weight", 11),
        ("Q5_K attention projection", "attn1.to_q.weight", 13),
    )
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 009 | four-format bounded payload sweep",
        "SOURCE: GGUF tensor payload prefixes; maximum 32 bytes per tensor.",
        f"DATA SECTION OFFSET: {reader.data_offset}",
        f"FILE SIZE: {reader.file_size}",
        "",
    ]
    failures = []
    for label, suffix, wanted_type in choices:
        candidates = [
            item for item in reader.tensors
            if (item[0] == suffix or item[0].endswith("." + suffix))
            and item[2] == wanted_type
        ]
        if not candidates:
            failures.append(f"{label}: no matching tensor ({suffix}, type {reader_type_name(wanted_type)})")
            lines.append(f"[FAIL] {label}: no matching tensor")
            continue
        tensor = candidates[0]
        try:
            payload = reader.read_tensor_sample(tensor[0], max_bytes=32)
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            lines.append(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
            continue

        lines.extend([
            f"[PASS] {label}",
            f"  TENSOR: {payload['name']}",
            f"  GGUF DIMENSIONS: {list(payload['dims'])}",
            f"  QUANT TYPE: {reader_type_name(payload['ggml_type'])}",
            f"  RELATIVE OFFSET: {payload['relative_offset']}",
            f"  ABSOLUTE OFFSET: {payload['absolute_offset']}",
            f"  PAYLOAD SIZE: {payload['payload_size']} bytes",
            f"  SAMPLED BYTES: {len(payload['sample'])}",
            f"  FIRST BYTES (hex): {payload['sample'].hex(' ')}",
        ])
        sample = payload["sample"]
        if wanted_type == 0 and len(sample) >= 16:
            values = struct.unpack("<4f", sample[:16])
            lines.append("  FIRST F32 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
        elif wanted_type == 30 and len(sample) >= 8:
            values = []
            for i in range(0, 8, 2):
                bits = struct.unpack("<H", sample[i:i + 2])[0] << 16
                values.append(struct.unpack("<f", struct.pack("<I", bits))[0])
            lines.append("  FIRST BF16 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
        lines.append("")

    lines.extend([
        "SWEEP RESULT: " + ("PASS (4/4 bounded reads)" if not failures else
                            f"FAIL ({4 - len(failures)}/4 bounded reads)"),
        "SCOPE: verifies tensor selection, payload-size calculation, file bounds, and",
        "       bounded reads for these four formats. K-quant bytes are not dequantized;",
        "       no full tensor allocation or matrix multiplication is performed.",
    ])
    if failures:
        lines.append("FAILURES:")
        lines.extend("  " + item for item in failures)
    return "\n".join(lines)


class LTX2TensorPayloadSweep(LTX2GGUFInspect):
    RETURN_NAMES = ("tensor_payload_sweep",)
    FUNCTION = "probe_tensor_payloads"
    CATEGORY = "LTX-2/Diagnostics"

    def probe_tensor_payloads(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _tensor_payload_sweep_report(reader)
        passed = report.count("[PASS]")
        print(f"[LTX-2 TEST 009] bounded payload sweep: {passed}/4")
        print(f"[LTX-2 TEST 009] data offset {reader.data_offset} | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}




def _dequantize_q3k_block(block):
    """Decode one 256-value Q3_K block using the GGML reference layout."""
    import numpy as np

    if len(block) != 110:
        raise ValueError(f"Q3_K block must be 110 bytes, got {len(block)}")
    raw = np.frombuffer(block, dtype=np.uint8).reshape(1, 110)
    hmask = raw[:, :32]
    qs = raw[:, 32:96]
    packed_scales = raw[:, 96:108]
    d = np.frombuffer(block[108:110], dtype=np.float16).astype(np.float32)

    low = packed_scales[:, :8].reshape(1, 1, 8)
    low = (low >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(1, 16)
    high = packed_scales[:, 8:].reshape(1, 1, 4)
    high = (high >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(1, 16)
    scales = ((low & 0x0F) | ((high & 0x03) << 4)).astype(np.int8) - np.int8(32)
    dl = (d.reshape(1, 1) * scales.astype(np.float32)).reshape(1, 16, 1)

    ql = qs.reshape(1, -1, 1, 32) >> np.array(
        [0, 2, 4, 6], dtype=np.uint8
    ).reshape(1, 1, 4, 1)
    qh = hmask.reshape(1, -1, 1, 32) >> np.array(
        list(range(8)), dtype=np.uint8
    ).reshape(1, 1, 8, 1)
    ql = (ql.reshape(1, 16, 16) & np.uint8(3)).astype(np.int8)
    qh = qh.reshape(1, 16, 16) & np.uint8(1)
    qh = qh ^ np.uint8(1)
    q = (ql - (qh << np.uint8(2)).astype(np.int8)).astype(np.float32)
    return (dl * q).reshape(256)


def _dequantize_q5k_block(block):
    """Decode one 256-value Q5_K block using the GGML reference layout."""
    import numpy as np

    if len(block) != 176:
        raise ValueError(f"Q5_K block must be 176 bytes, got {len(block)}")
    raw = np.frombuffer(block, dtype=np.uint8).reshape(1, 176)
    d = np.frombuffer(block[0:2], dtype=np.float16).astype(np.float32)
    dmin = np.frombuffer(block[2:4], dtype=np.float16).astype(np.float32)
    scales = raw[:, 4:16].reshape(1, 3, 4)
    qh = raw[:, 16:48]
    qs = raw[:, 48:176]

    dscale, mscale, mixed = np.split(scales, 3, axis=-2)
    sc = np.concatenate(
        [dscale & 0x3F, (mixed & 0x0F) | ((dscale >> 2) & 0x30)], axis=-1
    ).reshape(1, 8)
    mn = np.concatenate(
        [mscale & 0x3F, (mixed >> 4) | ((mscale >> 2) & 0x30)], axis=-1
    ).reshape(1, 8)

    scaled_d = (d.reshape(1, 1) * sc.astype(np.float32)).reshape(1, 8, 1)
    scaled_m = (dmin.reshape(1, 1) * mn.astype(np.float32)).reshape(1, 8, 1)
    ql = qs.reshape(1, -1, 1, 32) >> np.array(
        [0, 4], dtype=np.uint8
    ).reshape(1, 1, 2, 1)
    qh_bits = qh.reshape(1, -1, 1, 32) >> np.array(
        list(range(8)), dtype=np.uint8
    ).reshape(1, 1, 8, 1)
    ql = (ql.reshape(1, 8, 32) & np.uint8(0x0F))
    qh_bits = (qh_bits.reshape(1, 8, 32) & np.uint8(1))
    q = (ql | (qh_bits << np.uint8(4))).astype(np.float32)
    return (scaled_d * q - scaled_m).reshape(256)


def _kquant_dequant_probe_report(reader, sample_type):
    choices = {
        "Q3_K": ("attn1.to_q.weight", 11, 110, _dequantize_q3k_block),
        "Q5_K": ("attn1.to_q.weight", 13, 176, _dequantize_q5k_block),
    }
    suffix, wanted_type, block_bytes, decoder = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=block_bytes)
    values = decoder(payload["sample"])
    import numpy as np
    if values.shape != (256,):
        raise ValueError(f"Decoder returned unexpected shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Dequantized block contains NaN or infinity")

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 010 | {sample_type} single-block dequantization",
        "REFERENCE LAYOUT: ggml-org/llama.cpp gguf-py/gguf/quants.py",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"QUANT BLOCK BYTES: {block_bytes}",
        f"DEQUANTIZED VALUES: {values.size}",
        "FIRST 16 VALUES: " + ", ".join(f"{float(v):.8g}" for v in values[:16]),
        f"MIN: {float(values.min()):.8g}",
        f"MAX: {float(values.max()):.8g}",
        f"MEAN: {float(values.mean()):.8g}",
        f"FINITE VALUES: {int(np.isfinite(values).sum())}/256",
        "",
        "VALIDATION SCOPE:",
        "  Decodes one complete 256-value quantization block using the GGML packed",
        "  layout and scale equations. This is not yet a comparison against a separately",
        "  executed GGML decoder, a matrix multiplication, or a full tensor load.",
    ]
    return "\n".join(lines)


class LTX2KQuantDequantProbe(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_dequant_probe",)
    FUNCTION = "probe_kquant_dequant"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def probe_kquant_dequant(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_dequant_probe_report(reader, sample_type)
        print(f"[LTX-2 TEST 010] {sample_type} one-block dequantization completed")
        print(f"[LTX-2 TEST 010] 256 values | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}


def _kquant_reference_compare_report(reader, sample_type):
    """Compare the local block decoder against the separately installed gguf-py decoder."""
    import numpy as np
    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 011 requires the independent gguf-py package (gguf.quants). "
            "It was not importable in this ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": ("attn1.to_q.weight", 11, 110, _dequantize_q3k_block, Q3_K),
        "Q5_K": ("attn1.to_q.weight", 13, 176, _dequantize_q5k_block, Q5_K),
    }
    suffix, wanted_type, block_bytes, local_decoder, reference_decoder = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=block_bytes)
    local_values = local_decoder(payload["sample"]).astype(np.float32, copy=False)
    reference_input = np.frombuffer(payload["sample"], dtype=np.uint8).reshape(1, block_bytes)
    reference_values = reference_decoder.dequantize_blocks(reference_input).reshape(-1).astype(np.float32, copy=False)
    if local_values.shape != (256,) or reference_values.shape != (256,):
        raise ValueError(
            f"Unexpected decoder shapes: local={local_values.shape}, "
            f"reference={reference_values.shape}"
        )
    if not np.isfinite(local_values).all() or not np.isfinite(reference_values).all():
        raise ValueError("At least one decoder produced NaN or infinity")

    delta = np.abs(local_values - reference_values)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(local_values != reference_values))
    passed = bool(np.allclose(local_values, reference_values, rtol=1e-6, atol=1e-7))
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 011 | {sample_type} independent decoder comparison",
        "REFERENCE: installed gguf-py package, gguf.quants",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"LOCAL DECODER VALUES: {local_values.size}",
        f"REFERENCE DECODER VALUES: {reference_values.size}",
        f"MAX ABSOLUTE DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL FLOAT VALUES: {mismatch_count}/256",
        f"LOCAL FIRST 16: " + ", ".join(f"{float(v):.8g}" for v in local_values[:16]),
        f"REFERENCE FIRST 16: " + ", ".join(f"{float(v):.8g}" for v in reference_values[:16]),
        f"COMPARISON: {'PASS' if passed else 'FAIL'}",
        "",
        "VALIDATION SCOPE:",
        "  Compares the local decoder against the separately executed gguf-py",
        "  reference decoder for the same complete 256-value payload block.",
        "  This does not validate a full tensor decode, matrix multiplication,",
        "  transformer operation, or model inference.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


def _kquant_full_tensor_compare_report(reader, sample_type, chunk_blocks=256):
    """Compare every quantization block in one full matrix, using bounded chunks."""
    import numpy as np
    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 012 requires the independent gguf-py package (gguf.quants). "
            "It was not importable in this ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": (11, 110, _dequantize_q3k_block, Q3_K),
        "Q5_K": (13, 176, _dequantize_q5k_block, Q5_K),
    }
    wanted_type, block_bytes, local_decoder, reference_decoder = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    tensor = candidates[0]
    name, dims, ggml_type, relative_offset = tensor
    elements = 1
    for dim in dims:
        elements *= int(dim)
    if elements % 256:
        raise ValueError(f"Tensor element count {elements} is not divisible by 256")
    total_blocks = elements // 256
    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    if payload_size != total_blocks * block_bytes:
        raise ValueError(
            f"Payload size mismatch: {payload_size} != {total_blocks} * {block_bytes}"
        )

    max_abs = 0.0
    mismatch_count = 0
    finite_count = 0
    compared_values = 0
    with open(reader.path, "rb") as f:
        for first_block in range(0, total_blocks, chunk_blocks):
            count = min(chunk_blocks, total_blocks - first_block)
            f.seek(absolute_offset + first_block * block_bytes)
            encoded = f.read(count * block_bytes)
            if len(encoded) != count * block_bytes:
                raise ValueError(
                    f"Short tensor read at block {first_block}: "
                    f"expected {count * block_bytes}, got {len(encoded)}"
                )

            local_values = np.concatenate([
                local_decoder(encoded[i * block_bytes:(i + 1) * block_bytes])
                for i in range(count)
            ]).astype(np.float32, copy=False)
            reference_input = np.frombuffer(encoded, dtype=np.uint8).reshape(count, block_bytes)
            reference_values = reference_decoder.dequantize_blocks(
                reference_input
            ).reshape(-1).astype(np.float32, copy=False)

            if local_values.shape != (count * 256,) or reference_values.shape != (count * 256,):
                raise ValueError(
                    f"Unexpected chunk output shape at block {first_block}: "
                    f"local={local_values.shape}, reference={reference_values.shape}"
                )
            local_finite = np.isfinite(local_values)
            reference_finite = np.isfinite(reference_values)
            finite_count += int(local_values.size)
            if not local_finite.all() or not reference_finite.all():
                raise ValueError(f"Non-finite decoded value in chunk starting at block {first_block}")

            delta = np.abs(local_values - reference_values)
            if delta.size:
                max_abs = max(max_abs, float(delta.max()))
            mismatch_count += int(np.count_nonzero(local_values != reference_values))
            compared_values += int(local_values.size)

    passed = mismatch_count == 0 and max_abs == 0.0 and finite_count == elements
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 012 | {sample_type} full-tensor independent decoder comparison",
        "REFERENCE: installed gguf-py package, gguf.quants",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"RELATIVE TENSOR OFFSET: {relative_offset}",
        f"ABSOLUTE FILE OFFSET: {absolute_offset}",
        f"ENCODED PAYLOAD SIZE: {payload_size} bytes",
        f"QUANTIZATION BLOCKS: {total_blocks}",
        f"CHUNK SIZE: {chunk_blocks} blocks ({chunk_blocks * block_bytes} encoded bytes maximum)",
        f"VALUES COMPARED: {compared_values}",
        f"FINITE VALUES: {finite_count}/{elements}",
        f"MAX ABSOLUTE DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL FLOAT VALUES: {mismatch_count}/{compared_values}",
        f"COMPARISON: {'PASS' if passed else 'FAIL'}",
        "",
        "VALIDATION SCOPE:",
        "  Compares every decoded value in this complete tensor against the",
        "  separately executed gguf-py reference decoder, processing encoded",
        "  payloads in bounded chunks. No full checkpoint or matrix multiply",
        "  is performed; this does not validate transformer execution.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


def _kquant_streaming_matvec_report(reader, sample_type, chunk_blocks=256):
    """Compare chunk-streamed local-decode matvec with full gguf-py reference matvec."""
    import numpy as np
    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 013 requires the independent gguf-py package (gguf.quants). "
            "It was not importable in this ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": (11, 110, _dequantize_q3k_block, Q3_K),
        "Q5_K": (13, 176, _dequantize_q5k_block, Q5_K),
    }
    wanted_type, block_bytes, local_decoder, reference_decoder = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    name, dims, ggml_type, relative_offset = candidates[0]

    # GGUF stores dimensions in file order; Linear weights are [out_features, in_features].
    if len(dims) != 2:
        raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}")
    columns, rows = int(dims[0]), int(dims[1])
    if columns % 256:
        raise ValueError(f"Input width {columns} is not divisible by 256")
    blocks_per_row = columns // 256
    total_blocks = rows * blocks_per_row
    if chunk_blocks < blocks_per_row or chunk_blocks % blocks_per_row:
        raise ValueError(
            f"Chunk size must be a multiple of {blocks_per_row} blocks "
            "so chunks end on matrix-row boundaries"
        )

    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    if payload_size != total_blocks * block_bytes:
        raise ValueError(
            f"Payload size mismatch: {payload_size} != {total_blocks} * {block_bytes}"
        )

    # Deterministic non-constant input vector; repeatable across runs and formats.
    indices = np.arange(columns, dtype=np.float32)
    input_vector = np.sin(indices * np.float32(0.013)) + np.cos(
        indices * np.float32(0.007)
    )
    local_output = np.empty(rows, dtype=np.float32)
    chunk_rows = chunk_blocks // blocks_per_row

    with open(reader.path, "rb") as f:
        for first_block in range(0, total_blocks, chunk_blocks):
            count = min(chunk_blocks, total_blocks - first_block)
            if count % blocks_per_row:
                raise ValueError("Final chunk does not end on a complete matrix row")
            f.seek(absolute_offset + first_block * block_bytes)
            encoded = f.read(count * block_bytes)
            if len(encoded) != count * block_bytes:
                raise ValueError(
                    f"Short tensor read at block {first_block}: "
                    f"expected {count * block_bytes}, got {len(encoded)}"
                )
            local_values = np.concatenate([
                local_decoder(encoded[i * block_bytes:(i + 1) * block_bytes])
                for i in range(count)
            ]).astype(np.float32, copy=False)
            matrix_chunk = local_values.reshape(-1, columns)
            first_row = first_block // blocks_per_row
            row_count = matrix_chunk.shape[0]
            local_output[first_row:first_row + row_count] = matrix_chunk @ input_vector

    # Independent reference: decode the entire encoded matrix with gguf-py,
    # then perform one reference matrix-vector product.
    with open(reader.path, "rb") as f:
        f.seek(absolute_offset)
        encoded_tensor = f.read(payload_size)
    if len(encoded_tensor) != payload_size:
        raise ValueError(
            f"Short full-tensor reference read: expected {payload_size}, got {len(encoded_tensor)}"
        )
    reference_input = np.frombuffer(encoded_tensor, dtype=np.uint8).reshape(
        total_blocks, block_bytes
    )
    reference_values = reference_decoder.dequantize_blocks(
        reference_input
    ).reshape(rows, columns).astype(np.float32, copy=False)
    reference_output = reference_values @ input_vector

    if not np.isfinite(local_output).all() or not np.isfinite(reference_output).all():
        raise ValueError("Matrix-vector output contains NaN or infinity")
    delta = np.abs(local_output - reference_output)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(local_output != reference_output))
    passed = bool(np.allclose(local_output, reference_output, rtol=1e-5, atol=1e-5))

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 013 | {sample_type} streamed matrix-vector reference comparison",
        "REFERENCE: full-matrix gguf-py dequantization followed by NumPy matrix-vector product",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"LOGICAL MATRIX: {rows} output rows x {columns} input columns",
        f"QUANTIZATION BLOCKS: {total_blocks}",
        f"STREAM CHUNK: {chunk_blocks} blocks ({chunk_rows} matrix rows)",
        f"INPUT VECTOR: deterministic sin/cos vector, {input_vector.size} values",
        f"OUTPUT VALUES: {local_output.size}",
        f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL OUTPUT VALUES: {mismatch_count}/{rows}",
        "COMPARISON: " + ("PASS" if passed else "FAIL"),
        "",
        "VALIDATION SCOPE:",
        "  Compares a row-aligned, chunk-streamed local Q3_K/Q5_K decode and",
        "  matrix-vector product against an independently gguf-py-decoded full",
        "  matrix and reference matrix-vector product. This is CPU/NumPy validation;",
        "  it does not validate a custom GPU kernel or transformer execution.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\\n".join(lines)


def _kquant_cuda_matvec_report(reader, sample_type, chunk_blocks=4096):
    """Run local-decoded matrix chunks through CUDA and compare to gguf-py CPU output."""
    import numpy as np
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "Test 014 requires PyTorch in the ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Test 014 requires an available CUDA GPU; CPU fallback is disabled.")

    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 014 requires the independent gguf-py package (gguf.quants): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": (11, 110, _dequantize_q3k_block, Q3_K),
        "Q5_K": (13, 176, _dequantize_q5k_block, Q5_K),
    }
    wanted_type, block_bytes, local_decoder, reference_decoder = choices[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    name, dims, ggml_type, relative_offset = candidates[0]

    # GGUF file order is [input_features, output_features].
    if len(dims) != 2:
        raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}")
    columns, rows = int(dims[0]), int(dims[1])
    if columns % 256:
        raise ValueError(f"Input width {columns} is not divisible by 256")
    blocks_per_row = columns // 256
    total_blocks = rows * blocks_per_row
    if chunk_blocks < blocks_per_row or chunk_blocks % blocks_per_row:
        raise ValueError(
            f"Chunk size must be a multiple of {blocks_per_row} blocks "
            "so chunks end on matrix-row boundaries"
        )

    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
    if payload_size != total_blocks * block_bytes:
        raise ValueError(
            f"Payload size mismatch: {payload_size} != {total_blocks} * {block_bytes}"
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    indices = np.arange(columns, dtype=np.float32)
    input_vector = np.sin(indices * np.float32(0.013)) + np.cos(
        indices * np.float32(0.007)
    )
    vector_gpu = torch.from_numpy(input_vector.copy()).to(device=device, dtype=torch.float32)
    gpu_output = np.empty(rows, dtype=np.float32)
    reference_output = np.empty(rows, dtype=np.float32)
    chunk_rows = chunk_blocks // blocks_per_row
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with open(reader.path, "rb") as f, torch.inference_mode():
            for first_block in range(0, total_blocks, chunk_blocks):
                count = min(chunk_blocks, total_blocks - first_block)
                if count % blocks_per_row:
                    raise ValueError("Final chunk does not end on a complete matrix row")
                f.seek(absolute_offset + first_block * block_bytes)
                encoded = f.read(count * block_bytes)
                if len(encoded) != count * block_bytes:
                    raise ValueError(
                        f"Short tensor read at block {first_block}: "
                        f"expected {count * block_bytes}, got {len(encoded)}"
                    )

                local_values = np.concatenate([
                    local_decoder(encoded[i * block_bytes:(i + 1) * block_bytes])
                    for i in range(count)
                ]).astype(np.float32, copy=False)
                local_matrix = np.ascontiguousarray(local_values.reshape(-1, columns))
                matrix_gpu = torch.from_numpy(local_matrix).to(
                    device=device, dtype=torch.float32
                )
                gpu_chunk_output = torch.mv(matrix_gpu, vector_gpu)
                gpu_chunk_output = gpu_chunk_output.cpu().numpy()

                reference_input = np.frombuffer(encoded, dtype=np.uint8).reshape(
                    count, block_bytes
                )
                reference_values = reference_decoder.dequantize_blocks(
                    reference_input
                ).reshape(-1).astype(np.float32, copy=False)
                reference_matrix = reference_values.reshape(-1, columns)
                reference_chunk_output = reference_matrix @ input_vector

                first_row = first_block // blocks_per_row
                row_count = local_matrix.shape[0]
                gpu_output[first_row:first_row + row_count] = gpu_chunk_output
                reference_output[first_row:first_row + row_count] = reference_chunk_output
                del matrix_gpu

        torch.cuda.synchronize(device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    if not np.isfinite(gpu_output).all() or not np.isfinite(reference_output).all():
        raise ValueError("GPU or reference matrix-vector output contains NaN or infinity")
    delta = np.abs(gpu_output - reference_output)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(gpu_output != reference_output))
    passed = bool(np.allclose(gpu_output, reference_output, rtol=1e-4, atol=1e-4))
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 014 | {sample_type} CUDA chunked matrix-vector comparison",
        f"CUDA DEVICE: {gpu_name}",
        "REFERENCE: independent gguf-py chunk decode followed by NumPy CPU matrix-vector product",
        f"TENSOR: {name}",
        f"GGUF DIMENSIONS: {list(dims)}",
        f"LOGICAL MATRIX: {rows} output rows x {columns} input columns",
        f"QUANTIZATION BLOCKS: {total_blocks}",
        f"CHUNK SIZE: {chunk_blocks} blocks ({chunk_rows} matrix rows)",
        f"MAXIMUM DECODED GPU MATRIX CHUNK: {chunk_rows * columns * 4} bytes",
        f"OUTPUT VALUES: {rows}",
        f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL OUTPUT VALUES: {mismatch_count}/{rows}",
        f"COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4",
        "COMPARISON: " + ("PASS" if passed else "FAIL"),
        "",
        "VALIDATION SCOPE:",
        "  The local Q3_K/Q5_K decoder produces each matrix chunk, PyTorch performs",
        "  the matrix-vector product on CUDA, and the result is compared with an",
        "  independent gguf-py decode plus NumPy CPU matrix-vector product.",
        "  This validates staged CUDA matvec, not a fused quantized CUDA kernel",
        "  or transformer execution.",
    ]
    if not passed:
        raise ValueError("\n".join(lines))
    return "\n".join(lines)


class LTX2KQuantCUDAMatVec(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_cuda_matvec",)
    FUNCTION = "compare_kquant_cuda_matvec"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_kquant_cuda_matvec(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_cuda_matvec_report(reader, sample_type)
        print(f"[LTX-2 TEST 014] {sample_type} CUDA chunked matrix-vector comparison completed")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2KQuantStreamingMatVec(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_streaming_matvec",)
    FUNCTION = "compare_kquant_streaming_matvec"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_kquant_streaming_matvec(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_streaming_matvec_report(reader, sample_type)
        print(f"[LTX-2 TEST 013] {sample_type} streamed matrix-vector comparison completed")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2KQuantFullTensorCompare(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_full_tensor_comparison",)
    FUNCTION = "compare_kquant_full_tensor"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_kquant_full_tensor(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_full_tensor_compare_report(reader, sample_type)
        print(f"[LTX-2 TEST 012] {sample_type} full tensor matched independent gguf-py decoder")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2KQuantReferenceCompare(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_reference_comparison",)
    FUNCTION = "compare_kquant_reference"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_kquant_reference(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_reference_compare_report(reader, sample_type)
        print(f"[LTX-2 TEST 011] {sample_type} matched independent gguf-py decoder")
        print("[LTX-2 TEST 011] 256 values compared")
        return {"ui": {"text": [report]}, "result": (report,)}





def _triton_cuda_capability_report(reader):
    """Verify that Triton is installed and can execute a CUDA kernel."""
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "Test 015 requires PyTorch in the ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Test 015 requires CUDA; CPU fallback is disabled.")

    try:
        import triton
        # The JIT kernel is defined at module scope below. Triton resolves
        # language symbols from the function's global namespace, not this
        # helper's local import scope.
        if _LTX2_TRITON_KERNEL is None:
            raise RuntimeError("Triton JIT kernel was not defined.")
    except Exception as exc:
        raise RuntimeError(
            "Test 015 requires a working Triton installation in the ComfyUI "
            "Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    gpu_name = torch.cuda.get_device_name(device)
    count = 4096
    input_tensor = torch.arange(count, device=device, dtype=torch.float32)
    output_tensor = torch.empty_like(input_tensor)

    try:
        _LTX2_TRITON_KERNEL[(triton.cdiv(count, 256),)](
            input_tensor, output_tensor, count, 256
        )
        torch.cuda.synchronize(device)
    except Exception as exc:
        raise RuntimeError(
            "Triton imported successfully but failed to compile or launch its CUDA "
            f"smoke kernel on {gpu_name} (compute capability {capability[0]}.{capability[1]}): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    expected = input_tensor * 2.0 + 1.0
    mismatch_count = int(torch.count_nonzero(output_tensor != expected).item())
    if mismatch_count:
        raise ValueError(
            f"Triton smoke kernel produced {mismatch_count}/{count} incorrect values"
        )

    return "\\n".join([
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 015 | Triton CUDA kernel capability",
        f"CUDA DEVICE: {gpu_name}",
        f"COMPUTE CAPABILITY: {capability[0]}.{capability[1]}",
        f"DEVICE MEMORY: {properties.total_memory} bytes",
        f"PYTORCH VERSION: {torch.__version__}",
        f"TRITON VERSION: {triton.__version__}",
        f"TEST ELEMENTS: {count}",
        "KERNEL: y = (x * 2) + 1",
        f"NON-IDENTICAL OUTPUT VALUES: {mismatch_count}/{count}",
        "CUDA KERNEL COMPILE/LAUNCH: PASS",
        "RESULT: PASS",
        "",
        "VALIDATION SCOPE:",
        "  Confirms Triton can compile and execute a CUDA kernel on this device.",
        "  This is a runtime capability check only; it does not yet test packed",
        "  Q3_K/Q5_K decoding, fused matrix-vector multiplication, or inference.",
    ])


# Triton JIT kernels must be declared in module scope so their JIT compiler
# can resolve imported symbols from the function's global namespace. Triton
# remains optional: ComfyUI can import the node module without Triton installed.
try:
    import triton as _ltx2_triton
    import triton.language as _ltx2_tl

    @_ltx2_triton.jit
    def _ltx2_triton_smoke_kernel(x_ptr, y_ptr, n_elements: _ltx2_tl.constexpr,
                                  block_size: _ltx2_tl.constexpr):
        offsets = _ltx2_tl.program_id(0) * block_size + _ltx2_tl.arange(0, block_size)
        mask = offsets < n_elements
        values = _ltx2_tl.load(x_ptr + offsets, mask=mask, other=0.0)
        _ltx2_tl.store(y_ptr + offsets, values * 2.0 + 1.0, mask=mask)

    _LTX2_TRITON_KERNEL = _ltx2_triton_smoke_kernel
except Exception:
    _LTX2_TRITON_KERNEL = None



class LTX2TritonCUDACapability(LTX2GGUFInspect):
    RETURN_NAMES = ("triton_cuda_capability",)
    FUNCTION = "probe_triton_cuda_capability"
    CATEGORY = "LTX-2/Diagnostics"

    def probe_triton_cuda_capability(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _triton_cuda_capability_report(reader)
        print("[LTX-2 TEST 015] Triton CUDA kernel capability check passed")
        return {"ui": {"text": [report]}, "result": (report,)}
