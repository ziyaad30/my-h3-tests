"""Shared GGUF node base and checkpoint selection helpers."""
from __future__ import annotations

import os
import folder_paths

from .gguf_inspect import GGUFReader


def _list_diffusion_gguf_files():
    """List GGUFs directly from diffusion-model folders, independent of extension filters."""
    found = set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if filename.lower().endswith(".gguf"):
                    relative = os.path.relpath(os.path.join(current, filename), root)
                    found.add(relative.replace("\\", "/"))
    return sorted(found, key=str.casefold)


def _resolve_diffusion_gguf(checkpoint):
    """Resolve a dropdown-relative GGUF path without relying on extension filtering."""
    for root in folder_paths.get_folder_paths("diffusion_models"):
        root_abs = os.path.abspath(root)
        candidate = os.path.abspath(os.path.join(root_abs, checkpoint))
        try:
            if os.path.commonpath((root_abs, candidate)) != root_abs:
                continue
        except ValueError:
            continue
        if os.path.isfile(candidate) and candidate.lower().endswith(".gguf"):
            return candidate
    raise FileNotFoundError(
        f"GGUF not found in ComfyUI diffusion-model folders: {checkpoint}"
    )


def reader_type_name(kind):
    from .gguf_inspect import GGML_TYPES
    return GGML_TYPES.get(kind, f"TYPE_{kind}")



class LTX2GGUFInspect:
    @classmethod
    def INPUT_TYPES(cls):
        gguf_files = _list_diffusion_gguf_files()
        if not gguf_files:
            gguf_files = ["<no .gguf files found in diffusion_models>"]
        return {
            "required": {
                "checkpoint": (gguf_files, {
                    "tooltip": "Select an LTX-2 GGUF from models/diffusion_models."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    CATEGORY = "LTX-2/Diagnostics"
    OUTPUT_NODE = True

    def inspect(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = reader.report(max_tensors=12)
        print("[LTX-2 TEST 001] GGUF header inspection passed")
        print(f"[LTX-2 TEST 001] {len(reader.tensors)} tensors | GGUF v{reader.version}")
        return {"ui": {"text": [report]}, "result": (report,)}


