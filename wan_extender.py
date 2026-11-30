import logging

import torch
import comfy.latent_formats


log = logging.getLogger("WAN_EXTENDER")


class WanExtenderLatentContinuation:
    """Prepare a Wan 2.2 TI2V-5B continuation latent from a previous segment."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous_latent": ("LATENT",),
                "length": ("INT", {
                    "default": 121,
                    "min": 5,
                    "max": 121,
                    "step": 4,
                    "tooltip": "Total output length, including the copied context prefix. Must be 4n+1.",
                }),
                "context_slots": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 16,
                    "step": 1,
                    "tooltip": "Number of trailing Wan temporal latent slots copied from the previous segment.",
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "overlap_frames")
    FUNCTION = "build"
    CATEGORY = "WAN_EXTENDER/latent"

    @classmethod
    def VALIDATE_INPUTS(cls, length, context_slots, **kwargs):
        if length < 5 or length > 121 or (length - 1) % 4:
            return "length must be a 4n+1 frame count between 5 and 121."
        total_slots = (length - 1) // 4 + 1
        if context_slots < 1 or context_slots >= total_slots:
            return "context_slots must be at least 1 and smaller than the output latent length."
        return True

    def build(self, previous_latent, length, context_slots):
        previous = previous_latent.get("samples")
        if not isinstance(previous, torch.Tensor) or previous.ndim != 5:
            raise ValueError("Expected previous_latent['samples'] shaped [B, 48, T, H, W].")
        if previous.shape[1] != 48:
            raise ValueError(
                f"Expected 48-channel Wan 2.2 TI2V-5B latents; received {previous.shape[1]} channels."
            )

        total_slots = (length - 1) // 4 + 1
        if context_slots < 1 or context_slots >= total_slots:
            raise ValueError("context_slots must be at least 1 and smaller than the output latent length.")
        if context_slots > previous.shape[2]:
            raise ValueError(
                f"Requested {context_slots} context slots, but the previous latent has only {previous.shape[2]}."
            )

        batch, channels, _, height, width = previous.shape
        latent_shape = (batch, channels, total_slots, height, width)

        # Wan22ImageToVideoLatent stores samples in VAE latent space: unconditioned
        # zero latents are converted with Wan22.process_out(), while encoded image
        # latents are kept as-is. KSampler's noise_mask then protects the clean prefix.
        latent = comfy.latent_formats.Wan22().process_out(
            torch.zeros(latent_shape, device=previous.device, dtype=previous.dtype)
        )
        latent[:, :, :context_slots] = previous[:, :, -context_slots:]

        noise_mask = torch.ones(
            (batch, 1, total_slots, height, width),
            device=previous.device,
            dtype=torch.float32,
        )
        noise_mask[:, :, :context_slots] = 0.0

        # Wan's temporal compression maps T latent slots to 4*(T-1)+1 frames.
        overlap_frames = (context_slots - 1) * 4 + 1
        log.info(
            "Prepared Wan 2.2 TI2V-5B continuation: context_slots=%d, total_slots=%d, overlap_frames=%d",
            context_slots,
            total_slots,
            overlap_frames,
        )
        return ({"samples": latent, "noise_mask": noise_mask}, overlap_frames)


NODE_CLASS_MAPPINGS = {
    "WanExtenderLatentContinuation": WanExtenderLatentContinuation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanExtenderLatentContinuation": "WAN EXTENDER · TI2V-5B Latent Continuation",
}
