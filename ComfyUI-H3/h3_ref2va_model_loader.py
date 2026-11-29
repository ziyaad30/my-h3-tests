"""Isolated Ref2VA GGUF loader and checkpoint inventory diagnostic.

This first-stage node deliberately does not assume the FL2VA tensor schema.
It keeps the parsed GGUF mapping alive and returns the complete tensor
inventory as a report for the next compatibility-analysis step.
"""

import logging
import os
import threading

import folder_paths

from .h3_stream_linear import GGUF


log = logging.getLogger("MiniMax H3")

# Keep Ref2VA model discovery separate from the existing FL2VA dropdown.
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


class Ref2VAModelHandle:
    """Owns a read-only, memory-mapped Ref2VA GGUF checkpoint."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.file_size = os.path.getsize(self.path)
        self.gguf = None
        self.closed = False
        self.execution_lock = threading.RLock()

        log.info("Opening Ref2VA GGUF for inspection: %s", self.path)
        try:
            self.gguf = GGUF(self.path)
        except Exception:
            # GGUF currently opens its mmap before parsing. If parsing fails,
            # close any resources left on the partially constructed reader.
            reader = getattr(self, "gguf", None)
            if reader is not None:
                reader.close()
            raise

    def close(self):
        with self.execution_lock:
            if self.closed:
                return
            self.closed = True
            reader = self.gguf
            self.gguf = None
            if reader is not None:
                reader.close()
            log.info("Ref2VA GGUF mapping released: %s", self.path)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _build_ref2va_report(handle):
    gguf = handle.gguf
    if gguf is None or handle.closed:
        raise RuntimeError("Ref2VA checkpoint mapping is closed.")

    type_counts = {}
    for tensor in gguf.tensors.values():
        type_name = GGML_TYPE_NAMES.get(
            tensor.ggml_type, f"GGML_TYPE_{tensor.ggml_type}"
        )
        type_counts[type_name] = type_counts.get(type_name, 0) + 1

    lines = [
        "MINIMAX H3 REF2VA CHECKPOINT INVENTORY",
        "=" * 72,
        f"File: {handle.path}",
        f"File size: {handle.file_size:,} bytes "
        f"({handle.file_size / (1024 ** 3):.3f} GiB)",
        f"GGUF version: {gguf.version}",
        f"GGUF metadata entries: {gguf.metadata_count}",
        f"GGUF tensor entries: {gguf.tensor_count}",
        f"Parsed tensor entries: {len(gguf.tensors)}",
        f"GGUF alignment: {gguf.alignment}",
        f"Tensor data offset: {gguf.data_offset:,}",
        "",
        "QUANTIZATION / STORAGE TYPE COUNTS",
        "-" * 72,
    ]

    for type_name in sorted(type_counts):
        lines.append(f"{type_name}: {type_counts[type_name]:,}")

    lines.extend([
        "",
        "COMPLETE TENSOR INVENTORY",
        "-" * 72,
        "Name | GGML type | GGUF dimensions | Elements",
    ])

    for name, tensor in gguf.tensors.items():
        type_name = GGML_TYPE_NAMES.get(
            tensor.ggml_type, f"GGML_TYPE_{tensor.ggml_type}"
        )
        lines.append(
            f"{name} | {type_name} ({tensor.ggml_type}) | "
            f"{tensor.dims} | {tensor.elements:,}"
        )

    lines.extend([
        "",
        "INSPECTION NOTES",
        "-" * 72,
        "The GGUF was opened and its tensor directory and data ranges were parsed.",
        "No FL2VA-specific tensor validation was applied.",
        "No transformer blocks were constructed and no inference was run.",
        "GGUF metadata values are not currently exposed by the shared H3 reader; "
        "only the metadata-entry count is reported.",
        "This report is an inventory, not a Ref2VA compatibility verdict.",
    ])
    return "\n".join(lines)


class H3Ref2VAModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_files = [
            name
            for name in folder_paths.get_filename_list("h3_ref2va_gguf")
            if "ref2va" in name.lower()
        ]
        if not model_files:
            model_files = [
                "<put Ref2VA GGUF in models/diffusion_models>"
            ]

        return {"required": {"checkpoint": (model_files,)}}

    RETURN_TYPES = ("H3_REF2VA_MODEL", "STRING")
    RETURN_NAMES = ("ref2va_model", "report")
    FUNCTION = "load_model"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Model Loader (Inventory)"

    def load_model(self, checkpoint):
        if checkpoint.startswith("<put "):
            raise RuntimeError(
                "No Ref2VA GGUF was found. Place the Ref2VA checkpoint "
                "in ComfyUI/models/diffusion_models and refresh ComfyUI."
            )

        if "ref2va" not in checkpoint.lower():
            raise ValueError(
                "The Ref2VA loader only accepts checkpoint filenames "
                "containing 'ref2va'. Select the Ref2VA GGUF, not FL2VA."
            )

        path = folder_paths.get_full_path("h3_ref2va_gguf", checkpoint)
        if path is None:
            raise FileNotFoundError(
                f"Could not resolve Ref2VA checkpoint: {checkpoint}"
            )

        handle = Ref2VAModelHandle(path)
        try:
            report = _build_ref2va_report(handle)
        except Exception:
            handle.close()
            raise

        log.info(
            "Ref2VA checkpoint inventory complete: %s tensors, %.3f GiB",
            len(handle.gguf.tensors),
            handle.file_size / (1024 ** 3),
        )
        return (handle, report)
