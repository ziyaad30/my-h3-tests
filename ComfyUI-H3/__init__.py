"""MiniMax H3 ComfyUI custom nodes."""

import logging
import os

# Enable the experimental fused attention by default for this dedicated
# GTX 1650 / Triton 3.2 experiment. Set H3_TRITON_ATTENTION=0 before
# starting ComfyUI to retain the original PyTorch streamed-attention path.
os.environ.setdefault("H3_TRITON_ATTENTION", "1")

log = logging.getLogger("MiniMax H3")
if os.environ.get("H3_TRITON_ATTENTION") == "1":
    log.info("Custom Triton attention ENABLED (H3_TRITON_ATTENTION=1)")

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
