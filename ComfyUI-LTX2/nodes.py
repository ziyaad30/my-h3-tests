"""ComfyUI entry nodes for the LTX-2 experiment."""
from __future__ import annotations

import folder_paths

from .gguf_inspect import GGUFReader


class LTX2GGUFInspect:
    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("diffusion_models")
        gguf_files = sorted(name for name in files if name.lower().endswith(".gguf"))
        return {
            "required": {
                "checkpoint": (gguf_files, {"tooltip": "Select the LTX-2 distilled Q3_K_S GGUF checkpoint."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    CATEGORY = "LTX-2/Diagnostics"
    OUTPUT_NODE = True

    def inspect(self, checkpoint):
        path = folder_paths.get_full_path("diffusion_models", checkpoint)
        if not path:
            raise FileNotFoundError(f"GGUF not found in models/diffusion_models: {checkpoint}")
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
