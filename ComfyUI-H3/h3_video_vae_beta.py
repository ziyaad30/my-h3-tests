"""H3 native tiled VAE decode with SageAttention bypassed."""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F


def _h3_sdpa_attention(self, query, key, value):
    """Match H3 Attention.attention's [B, sequence, hidden] return shape."""
    out = F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False
    )
    out = out.transpose(1, 2).reshape(query.shape[0], query.shape[2], -1)
    return torch.nan_to_num(out)


class H3VideoVAEDecodeTiled:
    @classmethod
    def INPUT_TYPES(cls):
        # Keep the exact inputs and defaults of ComfyUI's VAEDecodeTiled node.
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "tile_size": (
                    "INT",
                    {"default": 512, "min": 64, "max": 4096, "step": 32, "advanced": True},
                ),
                "overlap": (
                    "INT",
                    {"default": 64, "min": 0, "max": 4096, "step": 32, "advanced": True},
                ),
                "temporal_size": (
                    "INT",
                    {
                        "default": 64,
                        "min": 8,
                        "max": 4096,
                        "step": 4,
                        "tooltip": "Only used for video VAEs: Amount of frames to decode at a time.",
                        "advanced": True,
                    },
                ),
                "temporal_overlap": (
                    "INT",
                    {
                        "default": 8,
                        "min": 4,
                        "max": 4096,
                        "step": 4,
                        "tooltip": "Only used for video VAEs: Amount of frames to overlap.",
                        "advanced": True,
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "MiniMax H3/VAE"
    TITLE = "Native VAE Decode (Tiled) - H3 SDPA"

    @torch.inference_mode()
    def decode(
        self, vae, samples, tile_size, overlap=64,
        temporal_size=64, temporal_overlap=8
    ):
        # This is ComfyUI's Native VAEDecodeTiled input handling verbatim.
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2

        temporal_compression = vae.temporal_compression_decode()
        if temporal_compression is not None:
            temporal_size = max(2, temporal_size // temporal_compression)
            temporal_overlap = max(
                1, min(temporal_size // 2, temporal_overlap // temporal_compression)
            )
        else:
            temporal_size = None
            temporal_overlap = None

        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]

        compression = vae.spacial_compression_decode()
        decode_args = {
            "tile_x": tile_size // compression,
            "tile_y": tile_size // compression,
            "overlap": overlap // compression,
            "tile_t": temporal_size,
            "overlap_t": temporal_overlap,
        }

        first_stage = getattr(vae, "first_stage_model", None)
        decoder = getattr(first_stage, "decoder", None)
        blocks = getattr(decoder, "transformer_blocks", None)
        if blocks is None or len(blocks) == 0:
            raise TypeError(
                "The supplied VAE is not a stock MiniMax H3 VAE with "
                "decoder.transformer_blocks."
            )

        # Patch only H3 decoder attention for the duration of this native
        # tiled-decode call. Do not change the VAE's tiling settings or methods.
        patched = []
        try:
            for block in blocks:
                attention = getattr(block, "attn", None)
                if attention is None:
                    continue

                original = getattr(attention, "attention", None)
                if not callable(original):
                    continue

                had_override = "attention" in attention.__dict__
                previous_override = attention.__dict__.get("attention")
                attention.attention = types.MethodType(
                    _h3_sdpa_attention, attention
                )
                patched.append((attention, had_override, previous_override))

            if not patched:
                raise RuntimeError(
                    "No compatible H3 decoder attention methods were found."
                )

            # Use the same ComfyUI VAE wrapper entry point as VAEDecodeTiled.
            # For stock H3, ComfyUI marks the VAE as handles_tiling and the
            # H3 model's decode_tiled delegates to its own native tiled_decode.
            images = vae.decode_tiled(latent, **decode_args)
        finally:
            for attention, had_override, previous_override in reversed(patched):
                if had_override:
                    attention.attention = previous_override
                else:
                    delattr(attention, "attention")

        if len(images.shape) == 5:  # Combine batches, exactly as Native VAEDecodeTiled.
            images = images.reshape(
                -1, images.shape[-3], images.shape[-2], images.shape[-1]
            )
        return (images,)
