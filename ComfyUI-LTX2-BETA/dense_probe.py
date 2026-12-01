"""B4.2.2 automatic dense projection validation for formats present in one GGUF."""
from __future__ import annotations

import os
import numpy as np
import torch
import folder_paths

from .gguf_reader import GGUFReader, GGML_TYPES
from .quant_linear import DENSE_TYPES, LTX2DenseLinear

MAX_PROJECTION_BYTES = 64 * 1024 * 1024


def _gguf_file_choices():
    """Return GGUF checkpoint paths only; users never select internal tensors."""
    choices = set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if filename.lower().endswith(".gguf"):
                    choices.add(os.path.abspath(os.path.join(current, filename)))
    return sorted(choices, key=str.casefold)


def _resolve_gguf(selection):
    path = os.path.abspath(selection)
    for root in folder_paths.get_folder_paths("diffusion_models"):
        base = os.path.abspath(root)
        try:
            if os.path.commonpath((base, path)) == base and os.path.isfile(path):
                return path
        except ValueError:
            continue
    raise FileNotFoundError(
        "Selected GGUF was not found inside ComfyUI's diffusion_models folders: "
        + selection
    )


def _matching_bias(reader, weight_name, out_features):
    if not weight_name.endswith(".weight"):
        return None
    bias_name = weight_name[:-6] + "bias"
    entry = next((item for item in reader.tensors if item[0] == bias_name), None)
    if (
        entry is None
        or len(entry[1]) != 1
        or int(entry[1][0]) != int(out_features)
        or entry[2] not in DENSE_TYPES
    ):
        return None
    return bias_name


def _choose_dense_weight(reader, kind):
    """Choose the largest eligible matrix, preferring one with a testable bias."""
    candidates = []
    rejected_large = 0
    for name, dims, tensor_kind, _ in reader.tensors:
        if tensor_kind != kind or len(dims) != 2 or not name.endswith(".weight"):
            continue
        if any(int(d) <= 0 for d in dims):
            continue
        try:
            size = reader.tensor_nbytes(dims, tensor_kind)
        except ValueError:
            continue
        if size > MAX_PROJECTION_BYTES:
            rejected_large += 1
            continue
        in_features, out_features = map(int, dims)
        bias_name = _matching_bias(reader, name, out_features)
        candidates.append((bias_name is not None, size, name, bias_name, dims))

    if not candidates:
        dtype_name = GGML_TYPES.get(kind, str(kind))
        return None, {
            "dtype": dtype_name,
            "eligible": 0,
            "oversize": rejected_large,
        }

    # Bias coverage first, then the largest practical matrix. Stable name tie-break.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    has_bias, size, name, bias_name, dims = candidates[0]
    return {
        "name": name,
        "bias_name": bias_name,
        "dims": tuple(dims),
        "bytes": size,
        "has_bias": has_bias,
    }, {
        "dtype": GGML_TYPES.get(kind, str(kind)),
        "eligible": len(candidates),
        "oversize": rejected_large,
    }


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


def _run_projection(reader, selected, expected_kind):
    tensor_name = selected["name"]
    entry = next((item for item in reader.tensors if item[0] == tensor_name), None)
    if entry is None:
        raise KeyError(f"Tensor not found: {tensor_name}")
    _, dims, kind, _ = entry
    if kind != expected_kind:
        raise ValueError(
            f"{tensor_name}: selected {GGML_TYPES.get(kind, kind)}, expected "
            f"{GGML_TYPES.get(expected_kind, expected_kind)}"
        )
    in_features, out_features = map(int, dims)
    bias_name = selected["bias_name"]

    index = np.arange(in_features, dtype=np.float32)
    cpu_inputs = np.stack([
        np.sin(index * np.float32(0.013 + i * 0.001))
        + np.cos(index * np.float32(0.007 + i * 0.0007))
        for i in range(4)
    ]).astype(np.float32)
    reference, logical_shape, _, bias_info = _cpu_dense_reference(
        reader, tensor_name, bias_name, cpu_inputs
    )
    layer = LTX2DenseLinear.from_gguf(
        reader, tensor_name, bias_name, device="cuda"
    )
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
        "tensor": tensor_name,
        "dtype": GGML_TYPES[kind],
        "gguf_dims": list(dims),
        "logical_dims": [out_features, in_features],
        "weight_bytes": layer.payload_bytes,
        "compute_dtype": str(layer.weight.dtype).replace("torch.", ""),
        "bias": bias_info["name"] if bias_info else "none",
        "max_abs": max_abs,
        "rtol": rtol,
        "atol": atol,
        "passed": passed,
    }
    del layer, x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


class LTX2DenseProjectionProbe:
    @classmethod
    def INPUT_TYPES(cls):
        files = _gguf_file_choices()
        return {
            "required": {
                "gguf_checkpoint": (
                    files or ["<no GGUF files found in diffusion_models>"],
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, gguf_checkpoint):
        if gguf_checkpoint.startswith("<no GGUF"):
            raise RuntimeError(
                "B4.2 could not find a GGUF checkpoint in ComfyUI's diffusion_models folder."
            )

        path = _resolve_gguf(gguf_checkpoint)
        reader = GGUFReader(path)
        f32, f32_scan = _choose_dense_weight(reader, 0)
        bf16, bf16_scan = _choose_dense_weight(reader, 30)

        # F32 is optional: this distilled checkpoint may contain no eligible F32
        # matrices. Validate each dense format that actually has a candidate.
        selected = []
        if f32 is not None:
            selected.append((f32, 0))
        if bf16 is not None:
            selected.append((bf16, 30))

        if not selected:
            lines = [
                "TEST B4.2.2 | automatic dense tensor discovery",
                f"CHECKPOINT: {os.path.basename(path)}",
                f"F32 eligible matrices <=64 MiB: {f32_scan['eligible']} "
                f"| larger matrices skipped: {f32_scan['oversize']}",
                f"BF16 eligible matrices <=64 MiB: {bf16_scan['eligible']} "
                f"| larger matrices skipped: {bf16_scan['oversize']}",
                "RESULT: CANNOT RUN | no eligible F32 or BF16 rank-2 .weight "
                "tensor was found.",
            ]
            raise RuntimeError("\\n".join(lines))

        results = [_run_projection(reader, item, kind) for item, kind in selected]
        lines = [
            "TEST B4.2.2 | automatic available-format dense CUDA projection test",
            f"CHECKPOINT: {os.path.basename(path)}",
            "TENSOR SELECTION: automatic; largest eligible matrix per dtype, "
            "preferring a matching bias when available",
            f"DISCOVERY: F32={f32_scan['eligible']} eligible | "
            f"BF16={bf16_scan['eligible']} eligible | max matrix payload=64 MiB",
            "FORMAT POLICY: test each available dense format; an absent format is "
            "reported as NOT PRESENT, not treated as a failure",
            "INPUT: four deterministic float32 token vectors per selected projection",
            "REFERENCE: independent CPU GGUF payload decode + NumPy matrix multiply",
        ]
        for result in results:
            lines.extend([
                f"TENSOR: {result['tensor']}",
                f"DTYPE: {result['dtype']} | GGUF DIMS: {result['gguf_dims']} "
                f"| logical [out,in]: {result['logical_dims']}",
                f"WEIGHT BYTES: {result['weight_bytes']} | "
                f"COMPUTE DTYPE: {result['compute_dtype']} | BIAS: {result['bias']}",
                f"MAX ABS DIFFERENCE: {result['max_abs']:.9g}",
                f"TOLERANCE: rtol={result['rtol']}, atol={result['atol']}",
                f"REFERENCE: {'PASS' if result['passed'] else 'FAIL'}",
            ])
        if f32 is None:
            lines.append("F32 PROJECTION: NOT PRESENT in this checkpoint's eligible "
                         "rank-2 weight tensors; no F32 execution is claimed.")
        if bf16 is None:
            lines.append("BF16 PROJECTION: NOT PRESENT in this checkpoint's eligible "
                         "rank-2 weight tensors; no BF16 execution is claimed.")
        passed = all(item["passed"] for item in results)
        lines.extend([
            f"OVERALL: {'PASS' if passed else 'FAIL'}",
            f"SCOPE: {len(results)} individual dense linear projection(s); "
            "no transformer block or generation inference.",
        ])
        report = "\n".join(lines)
        if not passed:
            raise RuntimeError(report)
        print("[LTX-2 BETA B4.2.2] Available dense projection checks passed")
        return {"ui": {"text": [report]}, "result": (report,)}
