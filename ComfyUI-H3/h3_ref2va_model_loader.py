"""Compact Ref2VA GGUF inspection loader for the MiniMax H3 ComfyUI package."""

from collections import Counter
import logging
import os
import re
import threading

import folder_paths

from .h3_stream_linear import GGUF


log = logging.getLogger("MiniMax H3")

# Keep this selector separate from the existing FL2VA loader registration.
folder_paths.folder_names_and_paths["h3_ref2va_gguf"] = (
    folder_paths.get_folder_paths("diffusion_models"),
    {".gguf"},
)

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    30: "BF16",
}

_BLOCK_PATTERN = re.compile(r"^blocks\.(\d+)\.")
_REFINER_PATTERN = re.compile(r"^token_refiner\.blocks\.(\d+)\.")


class H3Ref2VAModelHandle:
    """Owns a read-only mmap of a Ref2VA GGUF checkpoint.

    This is a checkpoint handle, not a ComfyUI MODEL/ModelPatcher. The later
    Ref2VA engine will consume this handle after the checkpoint schema has
    been inspected and verified.
    """

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.file_size = os.path.getsize(self.path)
        self.gguf = None
        self.closed = False
        self.lock = threading.RLock()

        try:
            log.info("Opening Ref2VA GGUF checkpoint: %s", self.path)
            self.gguf = GGUF(self.path)
        except Exception:
            self.close()
            raise

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            reader = self.gguf
            self.gguf = None
            if reader is not None:
                reader.close()
            log.info("Released Ref2VA GGUF mapping.")

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _collect_indices(pattern, names):
    indices = set()
    for name in names:
        match = pattern.match(name)
        if match:
            indices.add(int(match.group(1)))
    return sorted(indices)


def _validate_shared_transformer_schema(gguf):
    """Check common tensor geometry against the existing H3 block operators."""
    expected_shapes = {
        "adaln_t_table": (8, 1025), "rope.inv_freq": (16,),
        "condition_proj.weight": (5120, 5376), "condition_proj.bias": (5376,),
        "token_refiner.final_norm.weight": (5376,),
        "video_patch_proj.weight": (96, 5376), "video_patch_proj.bias": (5376,),
        "audio_patch_proj.weight": (32, 5376), "audio_patch_proj.bias": (5376,),
        "final_layer.norm.weight": (5376,),
        "final_layer.adaln_proj.linear.weight": (8, 10752),
        "final_layer.adaln_proj.linear.bias": (10752,),
        "final_layer.video_out.weight": (5376, 96), "final_layer.video_out.bias": (96,),
        "final_layer.audio_out.weight": (5376, 32), "final_layer.audio_out.bias": (32,),
    }
    for index in range(2):
        p = f"token_refiner.blocks.{index}."
        expected_shapes.update({
            p + "norm1.weight": (5376,), p + "norm2.weight": (5376,),
            p + "attn.q_norm.weight": (128,), p + "attn.k_norm.weight": (128,),
            p + "attn.qkv_proj.weight": (5376, 21504),
            p + "attn.out_proj.weight": (7168, 5376),
            p + "mlp.fc1.weight": (5376, 28672),
            p + "mlp.fc2.weight": (14336, 5376),
        })
    for index in range(50):
        p = f"blocks.{index}."
        expected_shapes.update({
            p + "norm1.weight": (5376,), p + "norm2.weight": (5376,),
            p + "attn.q_norm.weight": (128,), p + "attn.k_norm.weight": (128,),
            p + "attn.qkv_proj.weight": (5376, 21504),
            p + "attn.out_proj.weight": (7168, 5376),
            p + "mlp.fc1.weight": (5376, 28672),
            p + "mlp.fc2.weight": (14336, 5376),
            p + "adaln_proj.linear.weight": (8, 96768),
            p + "adaln_proj.linear.bias": (96768,),
        })

    if len(gguf.tensors) != len(expected_shapes):
        raise RuntimeError(
            f"Unexpected tensor inventory size: {len(gguf.tensors)}; "
            f"expected exactly {len(expected_shapes)}"
        )

    missing = [n for n in expected_shapes if n not in gguf.tensors]
    mismatched = [
        f"{n}: got {tuple(gguf.tensors[n].dims)}, expected {shape}"
        for n, shape in expected_shapes.items()
        if n in gguf.tensors and tuple(gguf.tensors[n].dims) != shape
    ]
    if missing or mismatched:
        raise RuntimeError(
            f"Common H3 schema validation failed; missing={missing[:20]}, "
            f"shape_mismatches={mismatched[:20]}"
        )

    if gguf.tensors["adaln_t_table"].ggml_type != 0:
        raise RuntimeError("adaln_t_table must use F32 storage")
    adaln_names = [
        "final_layer.adaln_proj.linear.weight",
        "final_layer.adaln_proj.linear.bias",
        *[f"blocks.{i}.adaln_proj.linear.{s}" for i in range(50) for s in ("weight", "bias")],
    ]
    for name in adaln_names:
        if gguf.tensors[name].ggml_type != 1:
            raise RuntimeError(f"{name} must use F16 storage")

    supported = {0, 1, 10, 11, 12, 30}
    unsupported = [
        f"{name}: GGML type {tensor.ggml_type}"
        for name, tensor in gguf.tensors.items()
        if tensor.ggml_type not in supported
    ]
    if unsupported:
        raise RuntimeError(f"Unsupported GGML storage types: {unsupported[:20]}")
    return len(expected_shapes)


def _format_index_summary(indices):
    if not indices:
        return "none"
    ranges = []
    first = previous = indices[0]
    for value in indices[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(first) if first == previous else f"{first}-{previous}")
        first = previous = value
    ranges.append(str(first) if first == previous else f"{first}-{previous}")
    return ", ".join(ranges)


def _build_inventory_report(handle):
    """Return a compact report suitable for ComfyUI's STRING output pin."""
    gguf = handle.gguf
    tensors = gguf.tensors
    type_counts = Counter(
        GGML_TYPE_NAMES.get(tensor.ggml_type, f"GGML_TYPE_{tensor.ggml_type}")
        for tensor in tensors.values()
    )
    block_indices = _collect_indices(_BLOCK_PATTERN, tensors)
    refiner_indices = _collect_indices(_REFINER_PATTERN, tensors)

    lines = [
        "H3 REF2VA CHECKPOINT REPORT",
        f"File: {os.path.basename(handle.path)}",
        f"Size: {handle.file_size / (1024 ** 3):.2f} GiB | GGUF v{gguf.version}",
        f"Tensors: {len(tensors)}",
        "Storage: " + ", ".join(
            f"{name}={count}" for name, count in sorted(type_counts.items())
        ),
        f"Transformer blocks found: {len(block_indices)} "
        f"({_format_index_summary(block_indices)})",
        f"Token-refiner blocks found: {len(refiner_indices)} "
        f"({_format_index_summary(refiner_indices)})",
    ]

    try:
        count = _validate_shared_transformer_schema(gguf)
        lines.extend([
            f"Common H3 tensor schema: PASS ({count} required tensors)",
            "Block tensor shapes and required storage types match.",
        ])
    except Exception as exc:
        detail = " ".join(str(exc).split())
        if len(detail) > 420:
            detail = detail[:417] + "..."
        lines.append(f"Common H3 tensor schema: FAIL ({detail})")

    lines.extend([
        "Ref2VA inference compatibility: NOT YET VERIFIED",
        "Reference encoding, conditioning, token packing and sampling remain.",
        "Inspection only: no blocks instantiated and no weights decoded.",
    ])
    return "\n".join(lines)


class H3Ref2VAModelLoader:
    """Map a Ref2VA GGUF and expose a concise schema report pin."""

    @classmethod
    def INPUT_TYPES(cls):
        checkpoint_files = [
            name
            for name in folder_paths.get_filename_list("h3_ref2va_gguf")
            if "ref2va" in os.path.basename(name).lower()
            and any(tag in os.path.basename(name).lower() for tag in ("q2_k", "q3_k", "q4_k"))
        ]
        if not checkpoint_files:
            checkpoint_files = [
                "<put Ref2VA GGUF in models/diffusion_models>"
            ]
        return {
            "required": {
                "checkpoint": (checkpoint_files,),
            }
        }

    RETURN_TYPES = ("H3_REF2VA_MODEL", "STRING")
    RETURN_NAMES = ("model_handle", "report")
    FUNCTION = "load_checkpoint"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Model Loader (Inspect)"

    def load_checkpoint(self, checkpoint):
        if checkpoint.startswith("<put "):
            raise RuntimeError(
                "No Ref2VA GGUF was found. Place the Ref2VA checkpoint in "
                "ComfyUI/models/diffusion_models and refresh ComfyUI."
            )

        path = folder_paths.get_full_path("h3_ref2va_gguf", checkpoint)
        if path is None:
            raise FileNotFoundError(
                f"Could not resolve Ref2VA checkpoint: {checkpoint}"
            )

        handle = H3Ref2VAModelHandle(path)
        try:
            report = _build_inventory_report(handle)
        except Exception:
            handle.close()
            raise

        log.info(
            "Ref2VA checkpoint inspection complete: %s tensors, %.3f GiB",
            len(handle.gguf.tensors),
            handle.file_size / (1024 ** 3),
        )
        return (handle, report)
