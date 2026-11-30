"""Prototype ComfyUI MODEL-chained H3 LoRA loader.

Each node clones the incoming H3 ModelPatcher and attaches one validated
Turbo or Mystic adapter to that clone. The previous model and its chain are
left untouched.
"""

from .h3_lora import H3LoRALoader, H3TurboLoRA
from .h3_lora_stack import H3LoRAStack
from .h3_model_loader_prototype import H3ModelPatcher_prototype


class H3LoRALoader_prototype:
    @classmethod
    def INPUT_TYPES(cls):
        base = H3LoRALoader.INPUT_TYPES()
        required = dict(base["required"])
        return {
            "required": {
                "model": ("MODEL",),
                **required,
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply_lora"
    CATEGORY = "MiniMax H3/Prototype"
    TITLE = "H3 LoRA Loader_prototype"

    def apply_lora(self, model, lora_name, strength):
        if not isinstance(model, H3ModelPatcher_prototype):
            raise TypeError(
                "H3 LoRA Loader_prototype requires MODEL from "
                "H3 Model Loader_prototype or another H3 LoRA Loader_prototype."
            )

        # Reuse the existing unified loader's checkpoint detection and strict
        # Turbo/Mystic validation without changing either adapter implementation.
        adapter = H3LoRALoader().load_lora(lora_name, strength)[0]
        if not isinstance(adapter, H3TurboLoRA):
            raise TypeError(
                "H3 LoRA Loader_prototype currently supports the Turbo adapter "
                "for Ref2V testing. Mystic-V5 is not Ref2V-compatible; a "
                "separate Ref2V Mystic-V5 adapter path will be added later."
            )

        # ComfyUI nodes must return a new patcher, not mutate the input model.
        patched_model = model.clone()
        previous = getattr(model, "h3_lora", None)
        patched_model.h3_lora = (
            adapter if previous is None else H3LoRAStack(previous, adapter)
        )
        print(
            f"[H3 LoRA Loader_prototype] Added {lora_name} "
            f"at strength {float(strength):g}; "
            f"total adapters={len(patched_model.h3_lora.adapters) if isinstance(patched_model.h3_lora, H3LoRAStack) else 1}.",
            flush=True,
        )
        return (patched_model,)
