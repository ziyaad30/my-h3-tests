"""MiniMax H3 ComfyUI custom nodes."""

import logging
import os

# Enable the experimental fused attention by default for this dedicated
# GTX 1650 / Triton 3.2 experiment. Set H3_TRITON_ATTENTION=0 before
# starting ComfyUI to retain the original PyTorch streamed-attention path.
os.environ.setdefault("H3_TRITON_ATTENTION", "1")

# The experimental Q3_K decoder checks its first real tile bit-for-bit
# against the established PyTorch decoder and automatically falls back
# for the remainder of the session if compilation or parity fails.
os.environ.setdefault("H3_TRITON_Q3K_DECODE", "1")

log = logging.getLogger("MiniMax H3")
if os.environ.get("H3_TRITON_ATTENTION") == "1":
    log.info("Custom Triton attention ENABLED (H3_TRITON_ATTENTION=1)")
if os.environ.get("H3_TRITON_Q3K_DECODE") == "1":
    log.info("Experimental Triton Q3_K decode ENABLED with first-tile parity check")

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
