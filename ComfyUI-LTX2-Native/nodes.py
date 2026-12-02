"""ComfyUI node registration and safe GGUF loader foundation."""
from __future__ import annotations

import logging
import os

import folder_paths

from .gguf_mmap import LTX2GGUFHandle

log = logging.getLogger("ComfyUI-LTX2-Native")


def _gguf_names():
    names = set()
    for key in ("diffusion_models", "unet", "unet_gguf"):
        try:
            names.update(
                name for name in folder_paths.get_filename_list(key)
                if name.lower().endswith(".gguf")
            )
        except Exception:
            continue
    return sorted(names)


def _resolve_gguf(name):
    for key in ("diffusion_models", "unet", "unet_gguf"):
        try:
            path = folder_paths.get_full_path(key, name)
        except Exception:
            path = None
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Could not resolve {name!r}. Place the GGUF in "
        "ComfyUI/models/diffusion_models (recommended)."
    )


class LTX2NativeGGUFLoader:
    """Open and validate the LTX-2 GGUF without loading tensor payloads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    _gguf_names(),
                    {
                        "tooltip": (
                            "LTX-2 19B GGUF in models/diffusion_models. "
                            "This initial loader only maps and validates the file; "
                            "it does not allocate model weights or start inference."
                        )
                    },
                ),
            }
        }

    RETURN_TYPES = ("LTX2_GGUF", "STRING")
    RETURN_NAMES = ("gguf_handle", "report")
    FUNCTION = "load"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF Loader (Init)"
    DESCRIPTION = (
        "Memory-map and validate the LTX-2 GGUF header and tensor directory. "
        "No tensor payloads are copied and no GPU memory is allocated."
    )

    def load(self, model_name):
        path = _resolve_gguf(model_name)
        handle = LTX2GGUFHandle(path)
        report = handle.summary()
        log.info(
            "[LTX-2 NATIVE INIT-01] mmap ready | tensors=%d | size=%.3f GiB | "
            "blocks=48/48 | payload_copy=off | gpu_allocation=off",
            handle.tensor_count,
            handle.file_size / (1024 ** 3),
        )
        return (handle, report)


class LTX2NativeGGUFInspector:
    """Expose the validated mmap handle's compact inventory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_handle": ("LTX2_GGUF",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    CATEGORY = "LTX-2 Native/Loaders"
    TITLE = "LTX-2 Native GGUF Inspector"

    def inspect(self, gguf_handle):
        if not isinstance(gguf_handle, LTX2GGUFHandle):
            raise TypeError("Input is not an LTX2_GGUF handle")
        return (gguf_handle.summary(),)


NODE_CLASS_MAPPINGS = {
    "LTX2NativeGGUFLoader": LTX2NativeGGUFLoader,
    "LTX2NativeGGUFInspector": LTX2NativeGGUFInspector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2NativeGGUFLoader": "LTX-2 Native GGUF Loader (Init)",
    "LTX2NativeGGUFInspector": "LTX-2 Native GGUF Inspector",
}
