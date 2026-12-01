"""B4.2 paired F32/BF16 dense GGUF linear and bias validation."""
from __future__ import annotations

import os
import numpy as np
import torch
import folder_paths

from .gguf_reader import GGUFReader, GGML_TYPES
from .quant_linear import DENSE_TYPES, LTX2DenseLinear

MAX_PROJECTION_BYTES = 64 * 1024 * 1024


def _dense_choices(kind):
    choices = []
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if not filename.lower().endswith(".gguf"):
                    continue
                path = os.path.join(current, filename)
                relative = os.path.relpath(path, root).replace("\\", "/")
                try:
                    reader = GGUFReader(path)
                    for name, dims, tensor_kind, _ in reader.tensors:
                        if tensor_kind != kind or len(dims) != 2 or not name.endswith(".weight"):
                            continue
                        try:
                            size = reader.tensor_nbytes(dims, tensor_kind)
                        except ValueError:
                            continue
                        if size <= MAX_PROJECTION_BYTES and all(int(d) > 0 for d in dims):
                            choices.append(relative + "::" + name)
                except Exception:
                    continue
    return sorted(set(choices), key=str.casefold)


def _resolve_projection(selection):
    if "::" not in selection:
        raise ValueError("Projection selection must contain a GGUF path and tensor name")
    relative, tensor_name = selection.split("::", 1)
    for root in folder_paths.get_folder_paths("diffusion_models"):
        base = os.path.abspath(root)
        path = os.path.abspath(os.path.join(base, relative))
        try:
            if os.path.commonpath((base, path)) == base and os.path.isfile(path):
                return path, tensor_name
        except ValueError:
            pass
    raise FileNotFoundError(f"GGUF selected for projection was not found: {relative}")


def _cpu_dense_reference(reader, tensor_name, bias_name, cpu_inputs):
    entry = next(item for item in reader.tensors if item[0] == tensor_name)
    _, dims, kind, _ = entry
    payload = reader.read_tensor_payload(tensor_name)["data"]
    numpy_dtype = DENSE_TYPES[kind][1]
    raw = np.frombuffer(payload, dtype=numpy_dtype).copy()
    in_features, out_features = map(int, dims)
    if kind == 30:
        weight = torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
    else:
        weight = raw.astype(np.float32, copy=False)
    weight = weight.reshape(out_features, in_features)
    result = cpu_inputs @ weight.T
    bias_info = None
    if bias_name is not None:
        bias_entry = next(item for item in reader.tensors if item[0] == bias_name)
        bias_kind = bias_entry[2]
        bias_payload = reader.read_tensor_payload(bias_name)["data"]
        bias_raw = np.frombuffer(bias_payload, dtype=DENSE_TYPES[bias_kind][1]).copy()
        if bias_kind == 30:
            bias_values = torch.from_numpy(bias_raw).view(torch.bfloat16).float().numpy()
        else:
            bias_values = bias_raw.astype(np.float32, copy=False)
        result = result + bias_values.reshape(1, -1)
        bias_info = {"name": bias_name, "kind": bias_kind}
    return result, (in_features, out_features), kind, bias_info


def _run_projection(selection, expected_kind):
    path, tensor_name = _resolve_projection(selection)
    reader = GGUFReader(path)
    entry = next((item for item in reader.tensors if item[0] == tensor_name), None)
    if entry is None:
        raise KeyError(f"Tensor not found: {tensor_name}")
    _, dims, kind, _ = entry
    if kind != expected_kind:
        raise ValueError(
            f"{tensor_name}: selected {GGML_TYPES.get(kind, kind)}, expected "
            f"{GGML_TYPES.get(expected_kind, expected_kind)}"
        )
    if len(dims) != 2:
        raise ValueError(f"{tensor_name}: expected a rank-2 linear weight")
    in_features, out_features = map(int, dims)
    bias_name = tensor_name[:-6] + "bias" if tensor_name.endswith(".weight") else None
    if bias_name is not None:
        bias_entry = next((item for item in reader.tensors if item[0] == bias_name), None)
        if bias_entry is None or len(bias_entry[1]) != 1 or int(bias_entry[1][0]) != out_features or bias_entry[2] not in DENSE_TYPES:
            bias_name = None

    index = np.arange(in_features, dtype=np.float32)
    cpu_inputs = np.stack([
        np.sin(index * np.float32(0.013 + i * 0.001))
        + np.cos(index * np.float32(0.007 + i * 0.0007))
        for i in range(4)
    ]).astype(np.float32)
    reference, logical_shape, _, bias_info = _cpu_dense_reference(
        reader, tensor_name, bias_name, cpu_inputs
    )
    layer = LTX2DenseLinear.from_gguf(reader, tensor_name, bias_name, device="cuda")
    if (layer.in_features, layer.out_features) != logical_shape:
        raise ValueError("Loaded dense linear dimensions differ from GGUF reference")
    x = torch.from_numpy(cpu_inputs.copy()).to("cuda")
    with torch.inference_mode():
        actual = layer(x).float().cpu().numpy()
    delta = np.abs(actual - reference)
    max_abs = float(delta.max())
    if expected_kind == 0:
        rtol, atol = 1e-4, 1e-4
    else:
        rtol, atol = 2e-2, 2e-2
    passed = bool(np.allclose(actual, reference, rtol=rtol, atol=atol))
    result = {
        "file": os.path.basename(path), "tensor": tensor_name,
        "dtype": GGML_TYPES[kind], "gguf_dims": list(dims),
        "logical_dims": [out_features, in_features],
        "weight_bytes": layer.payload_bytes,
        "compute_dtype": str(layer.weight.dtype).replace("torch.", ""),
        "bias": bias_info["name"] if bias_info else "none",
        "max_abs": max_abs, "rtol": rtol, "atol": atol, "passed": passed,
    }
    del layer, x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


class LTX2DenseProjectionProbe:
    @classmethod
    def INPUT_TYPES(cls):
        f32 = _dense_choices(0)
        bf16 = _dense_choices(30)
        return {"required": {
            "f32_projection": (f32 or ["<no eligible F32 matrix weights found>"],),
            "bf16_projection": (bf16 or ["<no eligible BF16 matrix weights found>"],),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, f32_projection, bf16_projection):
        if f32_projection.startswith("<no eligible") or bf16_projection.startswith("<no eligible"):
            raise RuntimeError(
                "B4.2 requires at least one eligible F32 and one eligible BF16 rank-2 "
                "weight (each <=64 MiB). No fallback tensor was selected."
            )
        results = [
            _run_projection(f32_projection, 0),
            _run_projection(bf16_projection, 30),
        ]
        lines = [
            "TEST B4.2 | real GGUF F32 + BF16 dense CUDA projections",
            "INPUT: four deterministic float32 token vectors per projection",
            "REFERENCE: independent CPU payload decode + NumPy matrix multiply",
        ]
        for result in results:
            lines.extend([
                f"FILE: {result['file']}",
                f"TENSOR: {result['tensor']}",
                f"DTYPE: {result['dtype']} | GGUF DIMS: {result['gguf_dims']} | logical [out,in]: {result['logical_dims']}",
                f"WEIGHT BYTES: {result['weight_bytes']} | COMPUTE DTYPE: {result['compute_dtype']} | BIAS: {result['bias']}",
                f"MAX ABS DIFFERENCE: {result['max_abs']:.9g}",
                f"TOLERANCE: rtol={result['rtol']}, atol={result['atol']}",
                f"REFERENCE: {'PASS' if result['passed'] else 'FAIL'}",
            ])
        passed = all(item["passed"] for item in results)
        lines.extend([
            f"OVERALL: {'PASS' if passed else 'FAIL'}",
            "SCOPE: two individual dense linear projections; no transformer block or generation inference.",
        ])
        report = "\n".join(lines)
        if not passed:
            raise RuntimeError(report)
        print("[LTX-2 BETA B4.2] F32 + BF16 dense projection checks passed")
        return {"ui": {"text": [report]}, "result": (report,)}
