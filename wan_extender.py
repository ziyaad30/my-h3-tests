import logging

import torch
import comfy.latent_formats
import comfy.model_management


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
                    "tooltip": "Number of previous-video overlap slots. One additional anchor slot is copied before them for correct Wan VAE temporal decoding.",
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "STRING")
    RETURN_NAMES = ("latent", "overlap_frames", "debug")
    FUNCTION = "build"
    CATEGORY = "WAN_EXTENDER/latent"

    @classmethod
    def VALIDATE_INPUTS(cls, length, context_slots, **kwargs):
        if length < 5 or length > 121 or (length - 1) % 4:
            return "length must be a 4n+1 frame count between 5 and 121."
        total_slots = (length - 1) // 4 + 1
        if context_slots < 1 or context_slots + 1 >= total_slots:
            return "context_slots must leave room for one anchor slot and at least one generated slot."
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
        if context_slots < 1 or context_slots + 1 >= total_slots:
            raise ValueError("context_slots must leave room for one anchor slot and at least one generated slot.")
        prefix_slots = context_slots + 1
        if prefix_slots > previous.shape[2]:
            raise ValueError(
                f"Requested {context_slots} overlap slots plus one anchor slot, but the previous latent "
                f"has only {previous.shape[2]} temporal slots."
            )

        batch, channels, _, height, width = previous.shape
        latent_shape = (batch, channels, total_slots, height, width)

        # Wan 2.2 VAE decoding treats temporal slot 0 as a special first-frame chunk.
        # Copy one extra slot as an anchor, then place the requested overlap slots
        # after it. This keeps the overlap slots in continuation positions (1..N),
        # where the decoder uses its causal temporal cache instead of first-chunk mode.
        # The anchor contributes one decoded frame and is discarded during stitching.
        latent = comfy.latent_formats.Wan22().process_out(
            torch.zeros(latent_shape, device=previous.device, dtype=previous.dtype)
        )
        latent[:, :, :prefix_slots] = previous[:, :, -prefix_slots:]

        noise_mask = torch.ones(
            (batch, 1, total_slots, height, width),
            device=previous.device,
            dtype=torch.float32,
        )
        noise_mask[:, :, :prefix_slots] = 0.0

        # Discard the anchor frame plus the requested overlap slots (4 frames each).
        overlap_frames = context_slots * 4 + 1
        output_latent = {"samples": latent, "noise_mask": noise_mask}

        def tensor_stats(name, tensor):
            values = tensor.detach().to(dtype=torch.float32)
            finite = torch.isfinite(values)
            safe = values[finite]
            if safe.numel():
                global_line = (
                    f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
                    f"device={tensor.device}, finite={int(finite.sum().item())}/{tensor.numel()}, "
                    f"min={safe.min().item():.6f}, max={safe.max().item():.6f}, "
                    f"mean={safe.mean().item():.6f}, std={safe.std(unbiased=False).item():.6f}"
                )
            else:
                global_line = (
                    f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
                    f"device={tensor.device}, finite=0/{tensor.numel()}"
                )

            # Per-channel statistics are useful for checking Wan's 48-channel
            # latent normalization without changing the latent values.
            channel_view = values.movedim(1, 0).reshape(values.shape[1], -1)
            channel_finite = torch.isfinite(channel_view)
            channel_means = []
            channel_stds = []
            for channel in range(channel_view.shape[0]):
                channel_values = channel_view[channel][channel_finite[channel]]
                if channel_values.numel():
                    channel_means.append(f"{channel_values.mean().item():.5f}")
                    channel_stds.append(f"{channel_values.std(unbiased=False).item():.5f}")
                else:
                    channel_means.append("nan")
                    channel_stds.append("nan")
            return (
                global_line
                + "\\n  channel_mean[0..47]=[" + ", ".join(channel_means) + "]"
                + "\\n  channel_std[0..47]=[" + ", ".join(channel_stds) + "]"
            )

        debug = "\\n".join([
            "WAN EXTENDER TI2V-5B CONTINUATION DEBUG",
            f"length_frames={length}",
            f"total_temporal_slots={total_slots}",
            f"overlap_slots_copied={context_slots}",
            f"anchor_slots_copied=1",
            f"total_preserved_prefix_slots={prefix_slots}",
            f"overlap_frames_reported={overlap_frames}",
            f"previous_latent_shape={tuple(previous.shape)}",
            f"output_latent_shape={tuple(latent.shape)}",
            f"noise_mask_shape={tuple(noise_mask.shape)}",
            f"noise_mask_prefix_zero={prefix_slots} slots (1 anchor + {context_slots} overlap); remaining_slots_noised={total_slots-prefix_slots}",
            tensor_stats("PREVIOUS_LATENT", previous),
            tensor_stats("CONSTRUCTED_CONTINUATION_LATENT", latent),
            "NOTE: statistics only; no normalization or latent values were modified for debugging.",
        ])
        log.info("%s", debug)
        return (output_latent, overlap_frames, debug)


class WanExtenderEmptyWan22Latent:
    """Create an empty Wan 2.2 latent in VAE-facing representation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 704, "min": 32, "max": 8192, "step": 16}),
                "height": ("INT", {"default": 448, "min": 32, "max": 8192, "step": 16}),
                "length": ("INT", {"default": 113, "min": 1, "max": 121, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "build"
    CATEGORY = "WAN_EXTENDER/latent"

    @classmethod
    def VALIDATE_INPUTS(cls, width, height, length, batch_size, **kwargs):
        if width < 32 or height < 32 or width % 16 or height % 16:
            return "width and height must be at least 32 and divisible by 16."
        if length < 1 or length > 121 or (length - 1) % 4:
            return "length must be a 4n+1 frame count between 1 and 121."
        if batch_size < 1:
            return "batch_size must be at least 1."
        return True

    def build(self, width, height, length, batch_size):
        # Critical for Wan 2.2: a literal zero latent is only correct when the
        # entire latent is empty. Once concatenated with nonzero previous
        # latents, KSampler normalizes the complete tensor. Therefore the new
        # region must be process_out(zeros), which maps normalized zero to the
        # VAE-facing per-channel latent mean.
        slots = ((length - 1) // 4) + 1
        device = comfy.model_management.intermediate_device()
        zeros = torch.zeros(
            (batch_size, 48, slots, height // 16, width // 16),
            device=device,
            dtype=torch.float32,
        )
        samples = comfy.latent_formats.Wan22().process_out(zeros)
        return ({"samples": samples},)


class WanExtenderTrimLatent:
    """Trim the beginning of a sampled continuation latent, never the source latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "trim_start_frames": ("INT", {
                    "default": 12,
                    "min": 0,
                    "max": 120,
                    "step": 4,
                    "tooltip": "Video frames to remove from the beginning. Wan temporal latents require multiples of 4.",
                }),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "trim"
    CATEGORY = "WAN_EXTENDER/latent"

    @classmethod
    def VALIDATE_INPUTS(cls, trim_start_frames, **kwargs):
        if trim_start_frames < 0 or trim_start_frames > 120 or trim_start_frames % 4:
            return "trim_start_frames must be a multiple of 4 between 0 and 120."
        return True

    def trim(self, latent, trim_start_frames):
        samples = latent.get("samples")
        if not isinstance(samples, torch.Tensor) or samples.ndim != 5:
            raise ValueError("Expected latent['samples'] shaped [B, C, T, H, W].")
        if samples.shape[1] != 48:
            raise ValueError(
                f"Expected 48-channel Wan 2.2 TI2V-5B latents; received {samples.shape[1]} channels."
            )

        slots_to_trim = trim_start_frames // 4
        if slots_to_trim >= samples.shape[2]:
            raise ValueError(
                f"Cannot trim {trim_start_frames} frames ({slots_to_trim} latent slots) "
                f"from a latent containing only {samples.shape[2]} temporal slots."
            )

        # Wan temporal compression: removing N*4 frames means dropping N
        # leading latent slots. For 12 frames, slot 0..2 are removed and slot 3
        # becomes the first slot, preserving the frame-13 boundary.
        result = dict(latent)
        result["samples"] = samples[:, :, slots_to_trim:, :, :].contiguous()

        # Keep any temporal mask aligned with the cropped latent.
        noise_mask = result.get("noise_mask")
        if isinstance(noise_mask, torch.Tensor) and noise_mask.ndim >= 3:
            if noise_mask.shape[2] == samples.shape[2]:
                result["noise_mask"] = noise_mask[:, :, slots_to_trim:, ...].contiguous()

        log.info(
            "Trimmed Wan continuation output: removed=%d video frames (%d latent slots), "
            "remaining_slots=%d",
            trim_start_frames,
            slots_to_trim,
            result["samples"].shape[2],
        )
        return (result,)


class WanExtenderStitchFrames:
    """Remove the continuation overlap and append the new frames to the previous segment."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous_images": ("IMAGE",),
                "next_images": ("IMAGE",),
                "overlap_frames": ("INT", {
                    "default": 5,
                    "min": 0,
                    "max": 120,
                    "step": 1,
                    "tooltip": "Number of leading frames to discard from the next segment.",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "stitch"
    CATEGORY = "WAN_EXTENDER/video"

    def stitch(self, previous_images, next_images, overlap_frames):
        if not isinstance(previous_images, torch.Tensor) or previous_images.ndim != 4:
            raise ValueError("previous_images must be an IMAGE batch shaped [F, H, W, C].")
        if not isinstance(next_images, torch.Tensor) or next_images.ndim != 4:
            raise ValueError("next_images must be an IMAGE batch shaped [F, H, W, C].")
        if previous_images.shape[1:] != next_images.shape[1:]:
            raise ValueError(
                "Previous and next IMAGE batches must have matching height, width, and channels."
            )
        if previous_images.device != next_images.device:
            raise ValueError("Previous and next IMAGE batches must be on the same device.")
        if previous_images.dtype != next_images.dtype:
            raise ValueError("Previous and next IMAGE batches must have the same dtype.")
        if overlap_frames < 0:
            raise ValueError("overlap_frames cannot be negative.")
        if overlap_frames >= next_images.shape[0]:
            raise ValueError(
                f"overlap_frames ({overlap_frames}) must be smaller than the next segment "
                f"({next_images.shape[0]} frames)."
            )

        new_frames = next_images[overlap_frames:]
        stitched = torch.cat((previous_images, new_frames), dim=0)
        log.info(
            "Stitched Wan segments: previous=%d frames, discarded=%d overlap frames, "
            "appended=%d frames, total=%d frames",
            previous_images.shape[0],
            overlap_frames,
            new_frames.shape[0],
            stitched.shape[0],
        )
        return (stitched,)


NODE_CLASS_MAPPINGS = {
    "WanExtenderLatentContinuation": WanExtenderLatentContinuation,
    "WanExtenderEmptyWan22Latent": WanExtenderEmptyWan22Latent,
    "WanExtenderTrimLatent": WanExtenderTrimLatent,
    "WanExtenderStitchFrames": WanExtenderStitchFrames,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanExtenderLatentContinuation": "WAN EXTENDER · TI2V-5B Latent Continuation",
    "WanExtenderEmptyWan22Latent": "WAN EXTENDER · Empty Wan 2.2 Latent (VAE Space)",
    "WanExtenderTrimLatent": "WAN EXTENDER · Trim Continuation Latent",
    "WanExtenderStitchFrames": "WAN EXTENDER · Stitch Frames",
}
