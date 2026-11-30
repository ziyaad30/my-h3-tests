"""High-quality H3 reference-image resize node."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image


class H3Ref2VAImageResize:
    """Resize one or more reference images to H3-compatible dimensions."""

    METHODS = (
        "scalerack_magic_kernel_sharp",
        "opencv_area",
        "opencv_lanczos4",
        "pillow_lanczos",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": (
                    "INT",
                    {"default": 544, "min": 16, "max": 8192, "step": 16},
                ),
                "height": (
                    "INT",
                    {"default": 320, "min": 16, "max": 8192, "step": 16},
                ),
                "resize_method": (cls.METHODS,),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "resize"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Image Resize (High Quality)"

    @torch.inference_mode()
    def resize(self, image, width, height, resize_method):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise TypeError(
                "Expected ComfyUI IMAGE tensor [batch, height, width, channels]."
            )
        if image.shape[0] < 1 or image.shape[-1] < 3:
            raise ValueError("IMAGE must contain at least one RGB image.")
        if not bool(torch.isfinite(image).all().item()):
            raise ValueError("IMAGE contains NaN or Inf.")

        width, height = int(width), int(height)
        if width < 16 or height < 16 or width % 16 or height % 16:
            raise ValueError(
                f"H3 output dimensions must both be positive multiples of 16; "
                f"received {width}x{height}."
            )
        if resize_method not in self.METHODS:
            raise ValueError(f"Unsupported resize method: {resize_method!r}.")

        source_height, source_width = int(image.shape[1]), int(image.shape[2])
        if source_width < 1 or source_height < 1:
            raise ValueError("IMAGE has invalid spatial dimensions.")

        cv2 = None
        scalerack = None
        if resize_method == "scalerack_magic_kernel_sharp":
            try:
                import scalerack as scalerack_module
                scalerack = scalerack_module
            except ImportError as exc:
                raise RuntimeError(
                    "The selected resize method requires the 'scalerack' package "
                    "in the Python environment running ComfyUI."
                ) from exc
        elif resize_method in ("opencv_area", "opencv_lanczos4"):
            try:
                import cv2 as cv2_module
                cv2 = cv2_module
            except ImportError as exc:
                raise RuntimeError(
                    f"The selected resize method '{resize_method}' requires OpenCV "
                    "in the Python environment running ComfyUI."
                ) from exc

        resized_images = []
        for index in range(int(image.shape[0])):
            pixels = image[index, :, :, :3].detach().float().cpu().numpy()
            pixels = np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(pixels, mode="RGB")

            if pil_image.size != (width, height):
                if resize_method == "scalerack_magic_kernel_sharp":
                    pil_image = scalerack.magic_kernel_sharp(
                        pil_image,
                        width=width,
                        height=height,
                        version=2021,
                    )
                elif resize_method == "opencv_area":
                    if width <= pil_image.width and height <= pil_image.height:
                        interpolation = cv2.INTER_AREA
                    else:
                        interpolation = cv2.INTER_CUBIC
                    result = cv2.resize(
                        np.asarray(pil_image), (width, height),
                        interpolation=interpolation,
                    )
                    pil_image = Image.fromarray(result, mode="RGB")
                elif resize_method == "opencv_lanczos4":
                    result = cv2.resize(
                        np.asarray(pil_image), (width, height),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                    pil_image = Image.fromarray(result, mode="RGB")
                else:
                    pil_image = pil_image.resize(
                        (width, height), Image.Resampling.LANCZOS
                    )

            if pil_image.size != (width, height):
                raise RuntimeError(
                    f"Resize method returned {pil_image.size}; expected {(width, height)}."
                )
            output = np.asarray(pil_image.convert("RGB"), dtype=np.float32) / 255.0
            resized_images.append(torch.from_numpy(output.copy()))

        result = torch.stack(resized_images, dim=0).contiguous()
        report = "\n".join((
            "H3 REF2VA IMAGE RESIZE",
            f"Images: {len(resized_images)}",
            f"Input dimensions: {source_width}x{source_height}",
            f"Output dimensions: {width}x{height}",
            f"Resize method: {resize_method}",
            "H3 VAE alignment (multiples of 16): PASS",
            "Image batch order: preserved",
            "Aspect ratio: resized directly to the requested dimensions (not cropped or padded)",
        ))
        return (result, report)
