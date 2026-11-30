"""Ref2VA image-reference VAE encode diagnostic for MiniMax H3."""

import torch


class H3Ref2VAImageReferenceTest:
    """Encode one to three Ref2VA reference images through the H3 VAE.

    This test covers only the visual-VAE branch. It does not implement or
    claim H3-Encoder features, Context-IR, reference packing, or sampling.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vae": ("VAE",),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("reference_latent", "report")
    FUNCTION = "encode_and_inspect"
    CATEGORY = "MiniMax H3/Ref2VA/Test"
    TITLE = "Ref2VA Image Reference Test (VAE)"

    @torch.inference_mode()
    def encode_and_inspect(self, image, vae):
        if not isinstance(image, torch.Tensor):
            raise TypeError("IMAGE input must be a torch.Tensor.")
        if image.ndim != 4 or image.shape[-1] < 3:
            raise ValueError(
                "Expected ComfyUI IMAGE shape [batch, height, width, channels]; "
                f"received {tuple(image.shape)}."
            )
        if not bool(torch.isfinite(image).all().item()):
            raise ValueError("Input IMAGE contains NaN or Inf.")

        batch, height, width, channels = (int(v) for v in image.shape)
        if not 1 <= batch <= 3:
            raise ValueError(
                f"Ref2VA Image Reference Test currently accepts 1-3 images; got {batch}."
            )
        # Encode the complete IMAGE batch in one call, preserving image order.
        latent = vae.encode(image[:, :, :, :3])

        if not isinstance(latent, torch.Tensor):
            raise TypeError(
                "VAE.encode must return a torch.Tensor; "
                f"received {type(latent).__name__}."
            )
        if latent.numel() == 0:
            raise RuntimeError("VAE.encode returned an empty latent tensor.")
        if latent.ndim != 5 or latent.shape[0] != batch:
            raise RuntimeError(
                f"Expected VAE latent batch [{batch}, 24, 1, H, W] "
                f"with one latent per input image; got {tuple(latent.shape)}."
            )
        if latent.shape[1] != 24 or latent.shape[2] != 1:
            raise RuntimeError(
                f"Expected H3 reference latent channels/time [24, 1], "
                f"got {tuple(latent.shape)}."
            )
        finite = bool(torch.isfinite(latent).all().item())
        if not finite:
            raise RuntimeError("VAE reference latent contains NaN or Inf.")

        report = "\n".join(
            (
                "H3 REF2VA IMAGE REFERENCE TEST",
                f"Input IMAGE: {batch}x{height}x{width}x{channels}",
                f"VAE latent batch: {tuple(latent.shape)}",
                f"Images encoded: {batch}",
                f"Latent dtype/device: {latent.dtype} / {latent.device}",
                "Latent finite check: PASS",
                "IMAGE -> H3 VAE encode: PASS",
                "Scope: VAE branch only.",
                "H3-Encoder, Context-IR, reference packing and sampling: NOT TESTED.",
            )
        )
        return ({"samples": latent}, report)
