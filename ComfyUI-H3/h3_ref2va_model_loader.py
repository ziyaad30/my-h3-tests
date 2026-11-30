"""Ref2VA GGUF inspection loader for the MiniMax H3 ComfyUI package.

This first-stage node memory-maps a Ref2VA checkpoint and reports its actual
GGUF tensor inventory. It deliberately does not instantiate transformer
blocks, validate FL2VA tensor assumptions, or run inference.
"""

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


def _build_inventory_report(handle):
    gguf = handle.gguf
    tensors = gguf.tensors
    type_counts = Counter(
        GGML_TYPE_NAMES.get(tensor.ggml_type, f"GGML_TYPE_{tensor.ggml_type}")
        for tensor in tensors.values()
    )
    block_indices = _collect_indices(_BLOCK_PATTERN, tensors)
    refiner_indices = _collect_indices(_REFINER_PATTERN, tensors)

    lines = [
        "MINIMAX H3 REF2VA CHECKPOINT INSPECTION",
        "=" * 52,
        f"File: {os.path.basename(handle.path)}",
        f"Path: {handle.path}",
        f"File size: {handle.file_size / (1024 ** 3):.3f} GiB",
        f"GGUF version: {gguf.version}",
        f"Tensor count: {len(tensors):,}",
        "",
        "QUANTIZATION / STORAGE TYPES",
        "-" * 52,
    ]

    for type_name, count in sorted(type_counts.items()):
        lines.append(f"{type_name}: {count:,}")

    lines.extend([
        "",
        "DISCOVERED BLOCK INDEXES (NAME-BASED; NOT VALIDATION)",
        "-" * 52,
        f"Transformer block indexes: {block_indices}",
        f"Transformer block index count: {len(block_indices)}",
        f"Token-refiner block indexes: {refiner_indices}",
        f"Token-refiner block index count: {len(refiner_indices)}",
        "",
        "COMPLETE TENSOR INVENTORY",
        "-" * 52,
    ])

    for name, tensor in sorted(tensors.items()):
        type_name = GGML_TYPE_NAMES.get(
            tensor.ggml_type, f"GGML_TYPE_{tensor.ggml_type}"
        )
        lines.append(
            f"{name} | dims={tensor.dims} | type={type_name} "
            f"({tensor.ggml_type}) | elements={tensor.elements:,}"
        )

    lines.extend([
        "",
        "INSPECTION STATUS",
        "-" * 52,
        "GGUF parsing and tensor inventory completed.",
        "No Ref2VA architecture compatibility verdict has been made.",
        "No transformer blocks were instantiated and no weights were decoded.",
        "This output is evidence for the next schema-validation step, not an "
        "inference-ready MODEL object.",
    ])
    return "\n".join(lines)


class H3Ref2VAModelLoader:
    """Map a Ref2VA GGUF and expose its tensor inventory as a report pin."""

    @classmethod
    def INPUT_TYPES(cls):
        checkpoint_files = [
            name
            for name in folder_paths.get_filename_list("h3_ref2va_gguf")
            if "ref2va" in os.path.basename(name).lower()
            and "q3_k" in os.path.basename(name).lower()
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
