"""Isolated prototype H3 model loader and clone-aware MODEL patcher.

This module adds prototype-only nodes. Existing H3 loader/patcher classes are
not modified.
"""
import folder_paths
import comfy.model_management

from .h3_model_loader import H3ModelHandle, H3Transformer, H3ModelPatcher


class H3ModelPatcher_prototype(H3ModelPatcher):
    """H3 ModelPatcher carrying an immutable LoRA chain across ComfyUI clones."""

    def __init__(
        self,
        model,
        load_device,
        offload_device,
        size=0,
        weight_inplace_update=False,
        fast_disk=False,
    ):
        super().__init__(
            model,
            load_device,
            offload_device,
            size=size,
            weight_inplace_update=weight_inplace_update,
            fast_disk=fast_disk,
        )
        self.h3_lora = None

    def clone(self, disable_dynamic=False, model_override=None, force_deepcopy=False):
        # ModelPatcher.clone() constructs another patcher around the same
        # H3Transformer object. The inherited H3 patcher initializer resets
        # shared memory counters, so preserve their current values around clone.
        loaded_memory = int(self.model.model_loaded_weight_memory)
        offload_buffer_memory = int(self.model.model_offload_buffer_memory)
        cloned = super().clone(
            disable_dynamic=disable_dynamic,
            model_override=model_override,
            force_deepcopy=force_deepcopy,
        )
        self.model.model_loaded_weight_memory = loaded_memory
        self.model.model_offload_buffer_memory = offload_buffer_memory
        # Carry the adapter chain over without mutating the source patcher.
        cloned.h3_lora = self.h3_lora
        return cloned


class H3ModelLoader_prototype:
    @classmethod
    def INPUT_TYPES(cls):
        model_files = folder_paths.get_filename_list("h3_transformer_gguf")
        if not model_files:
            model_files = ["<put H3 transformer GGUF in models/diffusion_models>"]
        return {"required": {"checkpoint": (model_files,)}}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "MiniMax H3/Prototype"
    TITLE = "H3 Model Loader_prototype"

    def load_model(self, checkpoint):
        if checkpoint.startswith("<put "):
            raise RuntimeError(
                "No H3 transformer GGUF was found. Place the H3 checkpoint "
                "in ComfyUI/models/diffusion_models and refresh ComfyUI."
            )

        path = folder_paths.get_full_path("h3_transformer_gguf", checkpoint)
        if path is None:
            raise FileNotFoundError(
                f"Could not resolve H3 transformer checkpoint: {checkpoint}"
            )

        handle = H3ModelHandle(path)
        transformer = H3Transformer(handle)
        patcher = H3ModelPatcher_prototype(
            transformer,
            load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device(),
            size=transformer.working_set_bytes,
        )
        print(
            "[H3 Model Loader_prototype] Registered isolated prototype H3 "
            f"runtime (GGUF mmap: {handle.file_size / (1024 ** 3):.2f} GiB; "
            f"maximum managed FP32 weight tile: "
            f"{transformer.working_set_bytes / (1024 ** 2):.2f} MiB).",
            flush=True,
        )
        return (patcher,)
