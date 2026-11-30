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
        # H3's temporal VAE wrapper interprets IMAGE batch dimension as
        # video time when several images are encoded together. Encode each
        # reference independently so every result has batch=1 and time=1.
        per_image_latents = []
        latent_spatial_shape = None
        for image_index in range(batch):
            image_latent = vae.encode(
                image[image_index:image_index + 1, :, :, :3]
            )

            if not isinstance(image_latent, torch.Tensor):
                raise TypeError(
                    "VAE.encode must return a torch.Tensor for each image; "
                    f"image {image_index + 1} returned "
                    f"{type(image_latent).__name__}."
                )
            if image_latent.numel() == 0:
                raise RuntimeError(
                    f"VAE.encode returned an empty latent for image {image_index + 1}."
                )
            if (
                image_latent.ndim != 5
                or image_latent.shape[0] != 1
                or image_latent.shape[1] != 24
                or image_latent.shape[2] != 1
            ):
                raise RuntimeError(
                    f"H3 VAE must return one reference latent per individual image "
                    f"with shape [1, 24, 1, H, W]; image {image_index + 1} "
                    f"returned {tuple(image_latent.shape)}."
                )
            if not bool(torch.isfinite(image_latent).all().item()):
                raise RuntimeError(
                    f"VAE reference latent for image {image_index + 1} contains NaN or Inf."
                )

            current_spatial_shape = tuple(int(v) for v in image_latent.shape[-2:])
            if latent_spatial_shape is None:
                latent_spatial_shape = current_spatial_shape
            elif current_spatial_shape != latent_spatial_shape:
                raise ValueError(
                    "All reference images must produce the same latent spatial "
                    f"dimensions to form a ComfyUI LATENT batch; image 1 produced "
                    f"{latent_spatial_shape}, image {image_index + 1} produced "
                    f"{current_spatial_shape}. Resize/crop the images to matching "
                    "dimensions before batching."
                )
            per_image_latents.append(image_latent)

        latent = torch.cat(per_image_latents, dim=0)
        if latent.shape[0] != batch:
            raise RuntimeError(
                f"Internal Ref2VA latent batch assembly error: expected {batch} "
                f"images, got {latent.shape[0]}."
            )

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
