"""Qwen3-VL image-presentation conditioning for MiniMax H3 Ref2VA.

This node is intentionally separate from H3Conditioning. It delegates image
preprocessing, mmproj execution, Qwen vision encoding, and H3 ClipProj handling
to ComfyUI's MiniMax H3 CLIP implementation through its public CLIP interface.
The connected CLIP must be the Ref2VA-compatible Qwen3-VL encoder loaded with
its matching language model and mmproj.
"""

from __future__ import annotations

import logging

import torch


log = logging.getLogger("MiniMax H3")


class H3Ref2VAQwenVisionConditioning:
    """Encode reference images through ComfyUI's Qwen3-VL MiniMax H3 CLIP."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "reference_images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("vision_conditioning",)
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Qwen Vision Conditioning"

    @torch.inference_mode()
    def encode(self, clip, prompt, reference_images):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Ref2VA prompt cannot be empty.")
        if not isinstance(reference_images, torch.Tensor):
            raise TypeError("reference_images must be a ComfyUI IMAGE tensor.")
        if reference_images.ndim != 4 or reference_images.shape[-1] < 3:
            raise ValueError(
                "Expected reference images with shape [B, H, W, C] and at least 3 channels; "
                f"got {tuple(reference_images.shape)}."
            )
        count, height, width, _ = reference_images.shape
        if count < 1 or count > 9:
            raise ValueError(f"Ref2VA accepts 1–9 image references; got {count}.")
        if height < 1 or width < 1:
            raise ValueError("Reference image dimensions must be positive.")
        if not bool(torch.isfinite(reference_images).all().item()):
            raise FloatingPointError("Reference images contain NaN or Inf.")

        tokenize = getattr(clip, "tokenize", None)
        encode = getattr(clip, "encode_from_tokens_scheduled", None)
        if not callable(tokenize) or not callable(encode):
            raise TypeError(
                "The connected CLIP does not expose ComfyUI's tokenize() and "
                "encode_from_tokens_scheduled() interface. Connect the "
                "Qwen3-VL MiniMax H3 CLIP encoder loaded with its matching mmproj."
            )

        # Match the native ComfyUI MiniMax H3 Ref2VA presentation contract:
        # image items are supplied in order, and the prompt refers to them as
        # <Picture 1>, <Picture 2>, ... . Image tensors are passed unchanged;
        # sizing/cropping remains the responsibility of the upstream image nodes.
        ref_items = [
            {"type": "image", "data": reference_images[index:index + 1, :, :, :3]}
            for index in range(count)
        ]
        try:
            tokens = tokenize(prompt.strip(), minimax_ref_items=ref_items)
        except TypeError as exc:
            raise RuntimeError(
                "The connected CLIP tokenizer does not support the native "
                "MiniMax H3 minimax_ref_items argument. Use a ComfyUI build "
                "with MiniMax H3 Ref2VA Qwen3-VL support."
            ) from exc

        conditioning = encode(tokens)
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise RuntimeError("Qwen vision encoder returned empty conditioning.")

        for index, entry in enumerate(conditioning):
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                raise RuntimeError(f"Malformed Qwen conditioning entry {index}.")
            states = entry[0]
            if not isinstance(states, torch.Tensor) or states.ndim != 3:
                raise RuntimeError(
                    f"Qwen conditioning entry {index} must contain a [B, tokens, channels] tensor."
                )
            if states.shape[0] != 1 or states.shape[-1] != 5120:
                raise RuntimeError(
                    "MiniMax H3 Ref2VA conditioning must have shape [1, tokens, 5120]; "
                    f"got {tuple(states.shape)}."
                )
            if not bool(torch.isfinite(states).all().item()):
                raise FloatingPointError("Qwen vision conditioning contains NaN or Inf.")

        log.info(
            "Encoded %d Ref2VA image reference(s) through Qwen3-VL; input size %dx%d.",
            count, width, height,
        )
        return (conditioning,)
