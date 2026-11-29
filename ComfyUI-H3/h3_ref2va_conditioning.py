"""Ref2VA image-reference VAE encoding diagnostic.

This first conditioning-stage node mirrors ComfyUI's official Ref2VA image
reference preprocessing. It encodes one IMAGE input and returns the reference
block in the payload shape consumed by the H3 Ref2VA packed-layout path.
"""

from __future__ import annotations

import logging
import math

import torch


log = logging.getLogger("MiniMax H3")

CANVAS_MULTIPLE = 32
REF_IMAGE_SHORT_EDGE = 2048


def _resize_ref_image(image, width, height):
    """Resize one ComfyUI IMAGE batch to [1, height, width, 3]."""
    import comfy.utils

    samples = image[:1, ..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(
        samples, width, height, "lanczos", "disabled"
    )
    return samples.movedim(1, -1)


def _reference_dimensions(source_width, source_height, width, height, mode):
    if mode == "match":
        scale = min(
            1.0,
            math.sqrt((width * height) / (source_width * source_height)),
        )
    elif mode == "max":
        scale = min(
            1.0,
            REF_IMAGE_SHORT_EDGE / min(source_width, source_height),
        )
    else:
        raise ValueError(f"Unsupported Ref2VA image size mode: {mode!r}")

    target_width = max(
        CANVAS_MULTIPLE,
        round(source_width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    target_height = max(
        CANVAS_MULTIPLE,
        round(source_height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    return target_width, target_height


class H3Ref2VAImageReferenceEncode:
    """Encode one still-image reference using the supplied H3 video VAE."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vae": ("VAE",),
                "generation_width": (
                    "INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}
                ),
                "generation_height": (
                    "INT", {"default": 768, "min": 32, "max": 8192, "step": 32}
                ),
                "ref_image_size": (["match", "max"], {"default": "match"}),
            }
        }

    RETURN_TYPES = ("H3_REF2VA_REFS", "STRING")
    RETURN_NAMES = ("reference_blocks", "report")
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Image Reference Encode (Diagnostic)"

    @torch.inference_mode()
    def encode(
        self,
        image,
        vae,
        generation_width,
        generation_height,
        ref_image_size="match",
    ):
        if not isinstance(image, torch.Tensor):
            raise TypeError("Ref2VA image input must be a ComfyUI IMAGE tensor.")
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
            raise ValueError(
                "Expected IMAGE with shape [batch, height, width, channels>=3]; "
                f"received {tuple(image.shape)}"
            )
        if generation_width % CANVAS_MULTIPLE or generation_height % CANVAS_MULTIPLE:
            raise ValueError("Generation width and height must be multiples of 32.")

        source_height, source_width = int(image.shape[1]), int(image.shape[2])
        target_width, target_height = _reference_dimensions(
            source_width,
            source_height,
            int(generation_width),
            int(generation_height),
            ref_image_size,
        )

        resized = _resize_ref_image(image, target_width, target_height)
        latent = vae.encode(resized)
        if not isinstance(latent, torch.Tensor):
            raise TypeError(
                "The supplied VAE returned a non-tensor latent: "
                f"{type(latent).__name__}"
            )
        if latent.numel() == 0 or not torch.isfinite(latent).all().item():
            raise FloatingPointError(
                "Ref2VA image VAE encoding returned an empty or non-finite latent."
            )

        # This is the reference-block schema used by ComfyUI's official H3
        # Ref2VA packed layout. The latent tensor itself is left unmodified.
        block = {
            "kind": "image",
            "latent_h": target_height // 16,
            "latent_w": target_width // 16,
            "latent": latent,
        }
        report = "\n".join(
            [
                "MINIMAX H3 REF2VA IMAGE REFERENCE ENCODE",
                "=" * 64,
                f"Source image: {source_width} x {source_height}",
                f"Resized image: {target_width} x {target_height}",
                f"Resize mode: {ref_image_size}",
                f"VAE latent shape: {tuple(latent.shape)}",
                f"VAE latent dtype: {latent.dtype}",
                f"Reference latent grid: {block['latent_h']} x {block['latent_w']}",
                f"Latent finite: {torch.isfinite(latent).all().item()}",
                "",
                "This diagnostic encodes one still-image reference only.",
                "It does not run text encoding, transformer inference, or sampling.",
            ]
        )
        log.info(
            "Ref2VA image reference encoded: %s -> %s; latent=%s",
            (source_width, source_height),
            (target_width, target_height),
            tuple(latent.shape),
        )
        return ([block], report)
