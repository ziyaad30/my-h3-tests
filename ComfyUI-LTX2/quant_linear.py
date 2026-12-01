"""Reusable packed Q3_K/Q5_K linear layer and its ComfyUI integration check."""
from __future__ import annotations

import os

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .triton_kquant import (
    _fused_kquant_linear,
    _fused_kquant_tiled_linear,
)


class LTX2KQuantLinear:
    """GPU-resident packed K-quant linear projection.

    Input and output activations are CUDA float32 matrices shaped
    [tokens, in_features] and [tokens, out_features]. The packed GGUF
    weights remain quantized on the GPU; no expanded weight matrix is
    materialized. One-token calls use Test 017; batches of four or more
    use Test 019 based on the GTX 1650 benchmark.
    """

    _FORMATS = {
        "Q3_K": (11, 110),
        "Q5_K": (13, 176),
    }

    def __init__(self, packed_weights, in_features, out_features, quant_type):
        import torch

        if quant_type not in self._FORMATS:
            raise ValueError(f"Unsupported quantization type: {quant_type}")
        if not torch.cuda.is_available():
            raise RuntimeError("LTX2KQuantLinear requires CUDA; CPU fallback is disabled.")
        if not isinstance(packed_weights, torch.Tensor):
            raise TypeError("packed_weights must be a PyTorch tensor.")
        if packed_weights.device.type != "cuda" or packed_weights.dtype != torch.uint8:
            raise TypeError("packed_weights must be a CUDA uint8 tensor.")
        if packed_weights.ndim != 1:
            raise ValueError("packed_weights must be a flat byte tensor.")

        self.quant_type = quant_type
        self.quant_kind, self.block_bytes = self._FORMATS[quant_type]
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features <= 0 or self.out_features <= 0 or self.in_features % 256:
            raise ValueError("Feature dimensions must be positive and input width divisible by 256.")
        self.blocks_per_row = self.in_features // 256
        expected_bytes = self.out_features * self.blocks_per_row * self.block_bytes
        if packed_weights.numel() != expected_bytes:
            raise ValueError(
                f"Packed weight size mismatch: expected {expected_bytes} bytes, "
                f"received {packed_weights.numel()}."
            )
        self.packed_weights = packed_weights.contiguous()

    @classmethod
    def from_gguf(cls, reader, tensor_name, device=None):
        """Read and upload one complete Q3_K/Q5_K matrix from a GGUF file."""
        import numpy as np
        import torch

        matches = [item for item in reader.tensors if item[0] == tensor_name]
        if len(matches) != 1:
            raise KeyError(
                f"Expected exactly one GGUF tensor named {tensor_name!r}; found {len(matches)}."
            )
        name, dims, ggml_type, relative_offset = matches[0]
        type_names = {11: "Q3_K", 13: "Q5_K"}
        if ggml_type not in type_names:
            raise ValueError(
                f"{name} uses GGML type {ggml_type}; only Q3_K and Q5_K are supported."
            )
        if len(dims) != 2:
            raise ValueError(f"Expected a 2D projection matrix, got dimensions {list(dims)}.")

        # GGUF stores dimensions in file order: [input_features, output_features].
        in_features, out_features = int(dims[0]), int(dims[1])
        quant_type = type_names[ggml_type]
        block_bytes = cls._FORMATS[quant_type][1]
        payload_size = reader.tensor_nbytes(dims, ggml_type)
        expected_size = out_features * (in_features // 256) * block_bytes
        if in_features % 256 or payload_size != expected_size:
            raise ValueError(
                f"Unsupported or inconsistent packed tensor layout for {name}: "
                f"{payload_size} bytes, expected {expected_size}."
            )

        absolute_offset = reader.data_offset + int(relative_offset)
        if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
            raise ValueError(f"Tensor payload range is outside the GGUF file: {name}.")
        with open(reader.path, "rb") as handle:
            handle.seek(absolute_offset)
            encoded = handle.read(payload_size)
        if len(encoded) != payload_size:
            raise ValueError(
                f"Short tensor read for {name}: expected {payload_size}, got {len(encoded)}."
            )

        target = torch.device(device or "cuda")
        if target.type != "cuda":
            raise ValueError("LTX2KQuantLinear only supports CUDA devices.")
        packed = torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy()).to(target)
        layer = cls(packed, in_features, out_features, quant_type)
        layer.tensor_name = name
        layer.gguf_dimensions = tuple(dims)
        layer.payload_bytes = payload_size
        return layer

    def __call__(self, input_matrix, bias=None):
        """Apply the projection; optional bias is added after the Triton kernel."""
        import torch

        if not isinstance(input_matrix, torch.Tensor):
            raise TypeError("input_matrix must be a PyTorch tensor.")
        if input_matrix.device.type != "cuda":
            raise ValueError("input_matrix must already be on CUDA.")
        if input_matrix.dtype != torch.float32:
            raise TypeError("input_matrix must use torch.float32 for this first implementation.")
        if input_matrix.ndim != 2 or input_matrix.shape[1] != self.in_features:
            raise ValueError(
                f"Expected input shape [tokens, {self.in_features}], "
                f"got {tuple(input_matrix.shape)}."
            )
        token_count = int(input_matrix.shape[0])
        if token_count < 1:
            raise ValueError("At least one token vector is required.")

        inputs = input_matrix.contiguous()
        output = torch.empty(
            (token_count, self.out_features),
            device=inputs.device,
            dtype=torch.float32,
        )
        if token_count >= 4:
            _fused_kquant_tiled_linear(
                self.packed_weights, inputs, output,
                self.out_features, self.in_features, self.blocks_per_row,
                self.quant_kind, self.block_bytes, tile_tokens=4,
            )
            self.last_kernel = "Test 019 tiled"
        else:
            _fused_kquant_linear(
                self.packed_weights, inputs, output,
                self.out_features, self.in_features, self.blocks_per_row,
                self.quant_kind, self.block_bytes,
            )
            self.last_kernel = "Test 017 batched"

        if bias is not None:
            bias_tensor = torch.as_tensor(
                bias, device=output.device, dtype=torch.float32
            )
            if bias_tensor.ndim != 1 or bias_tensor.numel() != self.out_features:
                raise ValueError(
                    f"Bias must have shape [{self.out_features}], "
                    f"got {tuple(bias_tensor.shape)}."
                )
            output.add_(bias_tensor)
        return output


def _quant_linear_integration_report(reader, sample_type):
    """Validate the reusable layer and its dispatcher against gguf-py + NumPy."""
    import numpy as np
    import torch
    from gguf.quants import Q3_K, Q5_K

    if not torch.cuda.is_available():
        raise RuntimeError("Test 021 requires CUDA; CPU fallback is disabled.")
    decoder_map = {
        "Q3_K": (11, Q3_K),
        "Q5_K": (13, Q5_K),
    }
    if sample_type not in decoder_map:
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    ggml_type, decoder = decoder_map[sample_type]
    suffix = "attn1.to_q.weight"
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == ggml_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}.")
    tensor_name = candidates[0][0]
    layer = LTX2KQuantLinear.from_gguf(reader, tensor_name)
    rows = layer.out_features
    columns = layer.in_features
    blocks_per_row = layer.blocks_per_row
    total_blocks = rows * blocks_per_row
    absolute_offset = next(
        reader.data_offset + int(item[3])
        for item in candidates if item[0] == tensor_name
    )

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 021 | reusable packed K-quant linear integration check",
        f"QUANTIZATION: {sample_type}",
        f"CUDA DEVICE: {torch.cuda.get_device_name(layer.packed_weights.device)}",
        f"TENSOR: {tensor_name}",
        f"GGUF DIMENSIONS: {list(layer.gguf_dimensions)}",
        f"LOGICAL WEIGHT MATRIX: {rows} output features x {columns} input features",
        f"PACKED WEIGHTS RESIDENT ON GPU: {layer.payload_bytes} bytes",
        "DECODED FP32 WEIGHT MATRIX ALLOCATED ON GPU: NO",
        "BIAS PATH: synthetic FP32 bias added after the quantized projection",
        "",
    ]

    with open(reader.path, "rb") as handle:
        for token_count in (1, 4, 8, 16):
            indices = np.arange(columns, dtype=np.float32)
            input_cpu = np.stack([
                np.sin(indices * np.float32(0.013 + i * 0.001))
                + np.cos(indices * np.float32(0.007 + i * 0.0007))
                for i in range(token_count)
            ]).astype(np.float32, copy=False)
            bias_cpu = (
                np.cos(np.arange(rows, dtype=np.float32) * np.float32(0.003))
                * np.float32(0.01)
            )
            input_gpu = torch.from_numpy(input_cpu.copy()).to(layer.packed_weights.device)
            bias_gpu = torch.from_numpy(bias_cpu.copy()).to(layer.packed_weights.device)
            actual = layer(input_gpu, bias=bias_gpu).cpu().numpy()

            reference = np.empty((token_count, rows), dtype=np.float32)
            for first_block in range(0, total_blocks, 4096):
                count = min(4096, total_blocks - first_block)
                if count % blocks_per_row:
                    raise ValueError("Reference chunk is not aligned to complete matrix rows.")
                handle.seek(absolute_offset + first_block * layer.block_bytes)
                raw_bytes = handle.read(count * layer.block_bytes)
                if len(raw_bytes) != count * layer.block_bytes:
                    raise ValueError("Short read while constructing independent CPU reference.")
                raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(count, layer.block_bytes)
                decoded = decoder.dequantize_blocks(raw).reshape(-1, columns).astype(
                    np.float32, copy=False
                )
                first_row = first_block // blocks_per_row
                reference[:, first_row:first_row + decoded.shape[0]] = input_cpu @ decoded.T
            reference += bias_cpu[None, :]

            delta = np.abs(actual - reference)
            max_abs = float(delta.max())
            passed = bool(np.allclose(actual, reference, rtol=1e-4, atol=1e-4))
            kernel = "Test 019 tiled" if token_count >= 4 else "Test 017 batched"
            lines.extend([
                f"TOKEN COUNT: {token_count}",
                f"DISPATCHED KERNEL: {kernel}",
                f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
                f"COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4",
                f"COMPARISON: {'PASS' if passed else 'FAIL'}",
                "",
            ])
            if not passed:
                raise ValueError("\n".join(lines))

    lines.extend([
        "VALIDATION SCOPE:",
        "  Exercises the reusable GGUF loader, persistent packed CUDA weight buffer,",
        "  token-count kernel dispatcher, and optional post-projection bias addition.",
        "  The reference uses independent gguf-py decoding and NumPy on CPU.",
        "  This validates one linear layer only; it does not validate transformer",
        "  normalization, attention, RoPE, residuals, or full model inference.",
    ])
    return "\n".join(lines)


class LTX2KQuantLinearIntegrationCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_linear_integration",)
    FUNCTION = "check_kquant_linear_integration"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_kquant_linear_integration(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _quant_linear_integration_report(reader, sample_type)
        print(f"[LTX-2 TEST 021] {sample_type} reusable quantized linear integration passed")
        return {"ui": {"text": [report]}, "result": (report,)}


def _read_gguf_float_vector(reader, tensor_name):
    """Read one F32/BF16 vector from the GGUF data section."""
    import numpy as np

    matches = [item for item in reader.tensors if item[0] == tensor_name]
    if len(matches) != 1:
        raise KeyError(f"Expected exactly one tensor named {tensor_name!r}; found {len(matches)}.")
    name, dims, ggml_type, relative_offset = matches[0]
    type_name = {0: "F32", 30: "BF16"}.get(ggml_type, f"TYPE_{ggml_type}")
    if ggml_type not in (0, 30):
        raise ValueError(f"{name} uses {type_name}; expected F32 or BF16.")
    payload_size = reader.tensor_nbytes(dims, ggml_type)
    absolute_offset = reader.data_offset + int(relative_offset)
    if absolute_offset < reader.data_offset or absolute_offset + payload_size > reader.file_size:
        raise ValueError(f"Tensor payload range is outside the GGUF file: {name}.")
    with open(reader.path, "rb") as handle:
        handle.seek(absolute_offset)
        raw = handle.read(payload_size)
    if len(raw) != payload_size:
        raise ValueError(f"Short tensor read for {name}.")
    if ggml_type == 0:
        values = np.frombuffer(raw, dtype="<f4").copy()
    else:
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        values = bits.view("<f4").copy()
    count = 1
    for dim in dims:
        count *= int(dim)
    if values.size != count:
        raise ValueError(f"Decoded element count mismatch for {name}.")
    return values.reshape(tuple(int(dim) for dim in dims)), type_name


def _real_q_projection_norm_report(reader, sample_type):
    """Exercise a real checkpoint Q projection, its stored bias, and full-width Q RMSNorm."""
    import numpy as np
    import torch
    from gguf.quants import Q3_K, Q5_K

    if not torch.cuda.is_available():
        raise RuntimeError("Test 022 requires CUDA; CPU fallback is disabled.")
    decoder_map = {"Q3_K": (11, Q3_K), "Q5_K": (13, Q5_K)}
    if sample_type not in decoder_map:
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    ggml_type, decoder = decoder_map[sample_type]
    block_id = 10 if sample_type == "Q3_K" else 0
    prefix = f"transformer_blocks.{block_id}.attn1"
    weight_name = prefix + ".to_q.weight"
    bias_name = prefix + ".to_q.bias"
    norm_name = prefix + ".q_norm.weight"

    layer = LTX2KQuantLinear.from_gguf(reader, weight_name)
    bias, bias_type = _read_gguf_float_vector(reader, bias_name)
    norm, norm_type = _read_gguf_float_vector(reader, norm_name)
    if bias.shape != (layer.out_features,):
        raise ValueError(f"Expected Q projection bias shape {(layer.out_features,)}, got {bias.shape}.")
    heads, head_dim = 32, 128
    if layer.out_features != heads * head_dim:
        raise ValueError(f"Q projection width {layer.out_features} does not match {heads} x {head_dim}.")
    # LTX-2 defines q_norm as RMSNorm(inner_dim), before the attention
    # backend reshapes the projected vectors into heads. For video attn1,
    # inner_dim is 4096; this is not a separate 128-value norm per head.
    if norm.shape != (layer.out_features,):
        raise ValueError(
            f"Expected full-width Q RMSNorm weight shape {(layer.out_features,)}, "
            f"got {norm.shape}."
        )

    tensor_entry = next(item for item in reader.tensors if item[0] == weight_name)
    absolute_offset = reader.data_offset + int(tensor_entry[3])
    rows, columns = layer.out_features, layer.in_features
    blocks_per_row = layer.blocks_per_row
    total_blocks = rows * blocks_per_row
    device = layer.packed_weights.device
    bias_gpu = torch.from_numpy(bias.copy()).to(device=device, dtype=torch.float32)
    norm_gpu = torch.from_numpy(norm.copy()).to(device=device, dtype=torch.float32)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 022 | real LTX-2 Q projection + checkpoint bias + Q RMSNorm",
        f"QUANTIZATION: {sample_type}",
        f"WEIGHT: {weight_name} | GGUF dimensions {list(layer.gguf_dimensions)}",
        f"BIAS: {bias_name} | {bias_type} | shape {list(bias.shape)}",
        f"Q NORM: {norm_name} | {norm_type} | shape {list(norm.shape)}",
        f"HEAD CONFIG: {heads} heads x {head_dim} dimensions (LTX-2 video reference config)",
        "RMSNORM EPSILON: 1e-6 (LTX-2 reference default)",
        "",
    ]

    with open(reader.path, "rb") as handle:
        for token_count in (1, 4):
            indices = np.arange(columns, dtype=np.float32)
            input_cpu = np.stack([
                np.sin(indices * np.float32(0.013 + i * 0.001))
                + np.cos(indices * np.float32(0.007 + i * 0.0007))
                for i in range(token_count)
            ]).astype(np.float32, copy=False)
            input_gpu = torch.from_numpy(input_cpu.copy()).to(device=device)
            projected_gpu = layer(input_gpu, bias=bias_gpu)
            actual = torch.nn.functional.rms_norm(
                projected_gpu,
                (layer.out_features,), weight=norm_gpu, eps=1e-6,
            ).cpu().numpy()

            projected_cpu = np.empty((token_count, rows), dtype=np.float32)
            for first_block in range(0, total_blocks, 4096):
                count = min(4096, total_blocks - first_block)
                if count % blocks_per_row:
                    raise ValueError("Reference chunk is not aligned to complete matrix rows.")
                handle.seek(absolute_offset + first_block * layer.block_bytes)
                raw_bytes = handle.read(count * layer.block_bytes)
                if len(raw_bytes) != count * layer.block_bytes:
                    raise ValueError("Short read while constructing independent CPU reference.")
                raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(count, layer.block_bytes)
                decoded = decoder.dequantize_blocks(raw).reshape(-1, columns).astype(np.float32, copy=False)
                first_row = first_block // blocks_per_row
                projected_cpu[:, first_row:first_row + decoded.shape[0]] = input_cpu @ decoded.T
            projected_cpu += bias[None, :]
            mean_square = np.mean(projected_cpu * projected_cpu, axis=-1, keepdims=True)
            reference = projected_cpu * (1.0 / np.sqrt(mean_square + np.float32(1e-6)))
            reference *= norm[None, :]

            delta = np.abs(actual - reference)
            max_abs = float(delta.max())
            passed = bool(np.allclose(actual, reference, rtol=1e-4, atol=1e-4))
            lines.extend([
                f"TOKEN COUNT: {token_count}",
                f"DISPATCHED KERNEL: {layer.last_kernel}",
                f"MAX ABSOLUTE OUTPUT DIFFERENCE: {max_abs:.9g}",
                "COMPARISON TOLERANCE: rtol=1e-4, atol=1e-4",
                f"COMPARISON: {'PASS' if passed else 'FAIL'}",
                "",
            ])
            if not passed:
                raise ValueError("\\n".join(lines))

    lines.extend([
        "VALIDATION SCOPE:",
        "  Uses the actual checkpoint Q projection, stored projection bias, and stored",
        "  full-width Q RMSNorm weight (4096 values, applied before head reshaping).",
        "  The independent reference decodes packed weights with gguf-py and performs",
        "  projection plus RMSNorm with NumPy on CPU.",
        "  This does not yet validate RoPE, attention, residuals, or a full transformer block.",
    ])
    return "\\n".join(lines)


class LTX2RealQProjectionNormCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("real_q_projection_norm_check",)
    FUNCTION = "check_real_q_projection_norm"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def check_real_q_projection_norm(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _real_q_projection_norm_report(reader, sample_type)
        print(f"[LTX-2 TEST 022] {sample_type} real Q projection and RMSNorm passed")
        return {"ui": {"text": [report]}, "result": (report,)}
