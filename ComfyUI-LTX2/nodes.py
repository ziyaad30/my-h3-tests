"""ComfyUI entry nodes for the LTX-2 experiment."""
from __future__ import annotations

import os

import folder_paths

from .gguf_inspect import GGUFReader


def _list_diffusion_gguf_files():
    """List GGUFs directly from diffusion-model folders, independent of ComfyUI's extension filter."""
    found = set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if filename.lower().endswith(".gguf"):
                    full_path = os.path.join(current, filename)
                    relative = os.path.relpath(full_path, root)
                    found.add(relative.replace("\\", "/"))
    return sorted(found, key=str.casefold)


def _resolve_diffusion_gguf(checkpoint):
    """Resolve a dropdown-relative GGUF path without relying on folder_paths extension filtering."""
    for root in folder_paths.get_folder_paths("diffusion_models"):
        candidate = os.path.abspath(os.path.join(root, checkpoint))
        try:
            if os.path.commonpath((os.path.abspath(root), candidate)) != os.path.abspath(root):
                continue
        except ValueError:
            continue
        if os.path.isfile(candidate) and candidate.lower().endswith(".gguf"):
            return candidate
    raise FileNotFoundError(
        f"GGUF not found in ComfyUI diffusion-model folders: {checkpoint}"
    )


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
        path = _resolve_diffusion_gguf(checkpoint)
        reader = GGUFReader(path)
        report = reader.report(max_tensors=12)
        print("[LTX-2 TEST 001] GGUF header inspection passed")
        print(f"[LTX-2 TEST 001] {len(reader.tensors)} tensors | GGUF v{reader.version}")
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "LTX2GGUFInspect": LTX2GGUFInspect,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GGUFInspect": "LTX-2 GGUF Inspect (Test 001)",
}
