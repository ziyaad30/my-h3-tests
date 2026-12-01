"""LTX-2 duration-to-frame helper."""
from __future__ import annotations

class LTX2DurationToFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 4.0, "min": 0.04, "max": 120.0, "step": 0.1}),
            "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
        }}

    RETURN_TYPES = ("INT", "INT", "FLOAT")
    RETURN_NAMES = ("frames", "frame_rate", "actual_seconds")
    FUNCTION = "calculate"
    CATEGORY = "LTX-2 Beta/Utilities"

    def calculate(self, seconds, fps):
        seconds = float(seconds)
        fps = int(fps)
        if seconds <= 0.0:
            raise ValueError("seconds must be greater than zero")
        if fps <= 0:
            raise ValueError("fps must be greater than zero")

        # LTX video frame counts use 8n+1. Duration is measured across
        # frame intervals, so N frames span (N-1)/fps seconds.
        intervals = max(0, int(round(seconds * fps / 8.0)) * 8)
        frames = intervals + 1
        actual_seconds = intervals / float(fps)
        print(
            f"[LTX-2 BETA] Duration | requested={seconds:.3f}s | "
            f"fps={fps} | frames={frames} | actual={actual_seconds:.3f}s"
        )
        return (frames, fps, actual_seconds)
