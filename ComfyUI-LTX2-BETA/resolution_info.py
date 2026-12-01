"""LTX-2 resolution calculator node."""

import math


ASPECT_RATIOS = (
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "21:9",
    "9:21",
)


def ltx2_size(aspect_ratio="16:9", megapixels=0.7, multiple=32):
    """Return aligned width and height for an aspect ratio and MP target."""
    try:
        ratio_width_text, ratio_height_text = str(aspect_ratio).strip().split(":")
        ratio_width = float(ratio_width_text)
        ratio_height = float(ratio_height_text)
        megapixels = float(megapixels)
        multiple = int(multiple)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid aspect ratio, megapixel value, or multiple.") from exc

    if (
        not math.isfinite(ratio_width)
        or not math.isfinite(ratio_height)
        or ratio_width <= 0
        or ratio_height <= 0
    ):
        raise ValueError("Aspect-ratio components must be positive finite numbers.")
    if not math.isfinite(megapixels) or megapixels <= 0:
        raise ValueError("Megapixels must be a positive finite number.")
    if multiple <= 0:
        raise ValueError("multiple must be a positive integer.")

    target_pixels = megapixels * 1_000_000
    ratio = ratio_width / ratio_height
    raw_height = math.sqrt(target_pixels / ratio)
    raw_width = raw_height * ratio

    width = math.ceil(raw_width / multiple) * multiple
    height = math.ceil(raw_height / multiple) * multiple
    return int(width), int(height)


class LTX2ResolutionInfo:
    """Calculate aligned LTX-2 dimensions from aspect ratio and megapixels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (ASPECT_RATIOS, {"default": "16:9"}),
                "megapixels": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.01, "max": 8.0, "step": 0.01},
                ),
                "multiple": (
                    "INT",
                    {"default": 32, "min": 1, "max": 256, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    FUNCTION = "calculate"
    CATEGORY = "LTX-2 Beta/Utilities"
    DESCRIPTION = (
        "Calculate width and height from aspect ratio and megapixels, "
        "rounded up to the selected alignment multiple."
    )

    def calculate(self, aspect_ratio, megapixels, multiple):
        return ltx2_size(aspect_ratio, megapixels, multiple)
