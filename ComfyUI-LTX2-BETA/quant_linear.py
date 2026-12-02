"""GGUF linear backends for LTX-2 beta."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# PERF-07 defaults to a genuine PyTorch CUDA implementation. Triton is imported
# lazily only if a user explicitly selects one of the retained Triton backends.
KQUANT_KERNEL = "torch"
KQUANT_TILE_TOKENS = 8
KQUANT_TORCH_ROW_CHUNK = 16
_KQUANT_KERNEL_REPORTED = False

FORMATS = {"Q3_K": (11, 110), "Q5_K": (13, 176)}
DENSE_TYPES = {0: ("F32", np.dtype("<f4"), torch.float32),
               30: ("BF16", np.dtype("<u2"), torch.bfloat16)}


def _tensor_entry(reader, tensor_name):
    matches = [item for item in reader.tensors if item[0] == tensor_name]
    if len(matches) != 1:
        raise KeyError(f"Expected one tensor {tensor_name!r}, found {len(matches)}")
    return matches[0]


def _read_dense_weight(reader, tensor_name, device):
    name, dims, kind, _ = _tensor_entry(reader, tensor_name)
    if kind not in DENSE_TYPES:
        raise ValueError(f"{name}: expected F32 or BF16, got GGML type {kind}")
    if len(dims) != 2:
        raise ValueError(f"{name}: expected rank-2 linear weight, got dimensions {dims}")
    in_features, out_features = map(int, dims)
    payload = reader.read_tensor_payload(name)
    dtype_name, numpy_dtype, torch_dtype = DENSE_TYPES[kind]
    array = np.frombuffer(payload["data"], dtype=numpy_dtype).copy()
    if array.size != in_features * out_features:
        raise ValueError(f"{name}: decoded element count does not match dimensions")
    if kind == 30:
        tensor = torch.from_numpy(array).view(torch.bfloat16)
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
            # Turing (sm75) has no native BF16 arithmetic; stage as FP16 for execution.
            tensor = tensor.to(dtype=torch.float16)
    else:
        tensor = torch.from_numpy(array)
    tensor = tensor.reshape(out_features, in_features).to(device=device)
    return tensor, in_features, out_features, payload["payload_size"], dtype_name


def _read_dense_bias(reader, tensor_name, out_features, device, target_dtype):
    if tensor_name is None:
        return None, None
    name, dims, kind, _ = _tensor_entry(reader, tensor_name)
    if kind not in DENSE_TYPES or len(dims) != 1 or int(dims[0]) != int(out_features):
        raise ValueError(f"{name}: bias must be an F32/BF16 vector of length {out_features}")
    payload = reader.read_tensor_payload(name)
    dtype_name, numpy_dtype, _ = DENSE_TYPES[kind]
    array = np.frombuffer(payload["data"], dtype=numpy_dtype).copy()
    if kind == 30:
        bias = torch.from_numpy(array).view(torch.bfloat16)
    else:
        bias = torch.from_numpy(array)
    bias = bias.to(dtype=target_dtype)
    return bias.to(device=device), {"name": name, "dtype": dtype_name, "bytes": payload["payload_size"]}


class LTX2DenseLinear:
    """F32/BF16 linear with a device-supported execution dtype."""
    def __init__(self, weight, tensor_name, in_features, out_features, dtype_name, bias=None):
        if weight.ndim != 2 or tuple(weight.shape) != (out_features, in_features):
            raise ValueError("Dense weight must be [out_features, in_features]")
        self.weight = weight.contiguous()
        self.bias = bias
        self.tensor_name = tensor_name
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.dtype_name = dtype_name

    @classmethod
    def from_gguf(cls, reader, tensor_name, bias_name=None, device="cuda"):
        if not torch.cuda.is_available() and str(device).startswith("cuda"):
            raise RuntimeError("LTX-2 dense GGUF linear requires CUDA; CPU fallback is disabled")
        weight, in_features, out_features, payload_bytes, dtype_name = _read_dense_weight(
            reader, tensor_name, torch.device(device)
        )
        bias, bias_info = _read_dense_bias(
            reader, bias_name, out_features, torch.device(device), weight.dtype
        )
        layer = cls(weight, tensor_name, in_features, out_features, dtype_name, bias)
        layer.payload_bytes = payload_bytes
        layer.bias_info = bias_info
        return layer

    def __call__(self, inputs, bias=None):
        if not isinstance(inputs, torch.Tensor) or inputs.device.type != "cuda":
            raise TypeError("Inputs must be a CUDA tensor")
        if inputs.ndim != 2 or inputs.shape[1] != self.in_features:
            raise ValueError(f"Expected [tokens,{self.in_features}], got {tuple(inputs.shape)}")
        if inputs.shape[0] < 1:
            raise ValueError("At least one input token is required")
        selected_bias = self.bias if bias is None else bias
        if selected_bias is not None:
            selected_bias = selected_bias.to(device=self.weight.device, dtype=self.weight.dtype)
        return F.linear(inputs.to(dtype=self.weight.dtype), self.weight, selected_bias)


class LTX2PackedKQuantLinear:
    def __init__(self, packed, in_features, out_features, quant_type, tensor_name=""):
        if quant_type not in FORMATS:
            raise ValueError(f"Unsupported quantization: {quant_type}")
        if not torch.cuda.is_available():
            raise RuntimeError("LTX-2 K-quant linear requires CUDA; CPU fallback is disabled")
        if packed.device.type != "cuda" or packed.dtype != torch.uint8 or packed.ndim != 1:
            raise TypeError("Packed weights must be a flat CUDA uint8 tensor")
        self.quant_type = quant_type
        self.quant_kind, self.block_bytes = FORMATS[quant_type]
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features <= 0 or self.out_features <= 0 or self.in_features % 256:
            raise ValueError("Invalid K-quant matrix dimensions")
        self.blocks_per_row = self.in_features // 256
        expected = self.out_features * self.blocks_per_row * self.block_bytes
        if packed.numel() != expected:
            raise ValueError(f"Packed byte count {packed.numel()} != expected {expected}")
        self.packed_weights = packed.contiguous()
        self.tensor_name = tensor_name

    @classmethod
    def from_gguf(cls, reader, tensor_name, device="cuda"):
        name, dims, kind, offset = _tensor_entry(reader, tensor_name)
        type_names = {11: "Q3_K", 13: "Q5_K"}
        if kind not in type_names:
            raise ValueError(f"{name}: only Q3_K/Q5_K matrices are supported, got GGML type {kind}")
        if len(dims) != 2:
            raise ValueError(f"{name}: expected rank-2 matrix, got {dims}")
        in_features, out_features = map(int, dims)
        qtype = type_names[kind]
        block_bytes = FORMATS[qtype][1]
        if in_features % 256:
            raise ValueError(f"{name}: input width {in_features} is not K-block aligned")
        payload_size = reader.tensor_nbytes(dims, kind)
        expected = out_features * (in_features // 256) * block_bytes
        if payload_size != expected:
            raise ValueError(f"{name}: payload {payload_size} bytes != expected {expected}")
        absolute = reader.data_offset + int(offset)
        if absolute < reader.data_offset or absolute + payload_size > reader.file_size:
            raise ValueError(f"{name}: payload range outside GGUF file")
        with open(reader.path, "rb") as f:
            f.seek(absolute)
            raw = f.read(payload_size)
        if len(raw) != payload_size:
            raise IOError(f"{name}: short GGUF payload read")
        packed = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(torch.device(device))
        layer = cls(packed, in_features, out_features, qtype, name)
        layer.gguf_dimensions = tuple(dims)
        layer.payload_bytes = payload_size
        return layer

    def __call__(self, inputs, bias=None):
        global _KQUANT_KERNEL_REPORTED
        if not isinstance(inputs, torch.Tensor) or inputs.device.type != "cuda" or inputs.dtype != torch.float32:
            raise TypeError("Inputs must be CUDA float32")
        if inputs.ndim != 2 or inputs.shape[1] != self.in_features:
            raise ValueError(f"Expected [tokens,{self.in_features}], got {tuple(inputs.shape)}")
        if inputs.shape[0] < 1:
            raise ValueError("At least one input token is required")
        output = torch.empty((inputs.shape[0], self.out_features), device=inputs.device, dtype=torch.float32)
        contiguous_inputs = inputs.contiguous()
        if not _KQUANT_KERNEL_REPORTED:
            if KQUANT_KERNEL == "torch":
                print(
                    f"[LTX-2 PERF-07] Q3_K/Q5_K kernel=PyTorch CUDA | "
                    f"row_chunk={KQUANT_TORCH_ROW_CHUNK} | Triton=off"
                )
            else:
                tile_label = KQUANT_TILE_TOKENS if KQUANT_KERNEL == "tiled" else "n/a"
                print(f"[LTX-2 PERF-07] Q3_K/Q5_K kernel={KQUANT_KERNEL} | tile_tokens={tile_label}")
            _KQUANT_KERNEL_REPORTED = True
        if KQUANT_KERNEL == "torch":
            from .torch_kquant import torch_kquant_linear
            torch_kquant_linear(
                self.packed_weights, contiguous_inputs, output, self.out_features,
                self.in_features, self.blocks_per_row, self.quant_kind,
                self.block_bytes, row_chunk=KQUANT_TORCH_ROW_CHUNK,
            )
        elif KQUANT_KERNEL in ("tiled", "batched"):
            from .kquant_kernels import _fused_kquant_linear, _fused_kquant_tiled_linear
            if KQUANT_KERNEL == "tiled":
                _fused_kquant_tiled_linear(
                    self.packed_weights, contiguous_inputs, output, self.out_features,
                    self.in_features, self.blocks_per_row, self.quant_kind,
                    self.block_bytes, tile_tokens=KQUANT_TILE_TOKENS,
                )
            else:
                _fused_kquant_linear(
                    self.packed_weights, contiguous_inputs, output, self.out_features,
                    self.in_features, self.blocks_per_row, self.quant_kind, self.block_bytes
                )
        else:
            raise RuntimeError(f"Unknown KQUANT_KERNEL setting: {KQUANT_KERNEL!r}")
        if bias is not None:
            b = torch.as_tensor(bias, device=output.device, dtype=torch.float32)
            if b.shape != (self.out_features,):
                raise ValueError(f"Bias shape {tuple(b.shape)} != {(self.out_features,)}")
            output.add_(b)
        return output
