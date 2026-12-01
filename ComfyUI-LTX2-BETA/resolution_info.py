"""LTX-2 resolution and megapixel calculator node."""

import math


class LTX2ResolutionInfo:
    """Calculate megapixels and a practical use tier from pixel dimensions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1024, "min": 1, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 576, "min": 1, "max": 16384, "step": 1}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("width", "height", "resolution", "megapixels", "suggested_use")
    FUNCTION = "calculate"
    CATEGORY = "LTX-2 Beta/Utilities"
    DESCRIPTION = (
        "Calculate the pixel resolution, megapixels (width × height / 1,000,000), "
        "and a suggested LTX-2 resolution tier."
    )

    def calculate(self, width, height):
        width = int(width)
        height = int(height)
        if width < 1 or height < 1:
            raise ValueError("Width and height must both be positive.")

        megapixels = (width * height) / 1_000_000.0

        # The four reference targets define the upper edge of each suggested tier.
        if megapixels <= 0.15:
            suggested_use = "Small test"
        elif megapixels <= 0.59:
            suggested_use = "Standard starting target"
        elif megapixels <= 1.33:
            suggested_use = "Higher detail"
        else:
            suggested_use = "High resolution"

        resolution = f"{width} × {height}"
        return (width, height, resolution, round(megapixels, 2), suggested_use)
