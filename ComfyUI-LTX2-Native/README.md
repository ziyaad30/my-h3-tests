# ComfyUI-LTX2-Native

A clean, independent ComfyUI custom-node package for the native LTX-2 19B
GGUF loader and sampler work.

## Current status: INIT-01

This first milestone registers two nodes:

- **LTX-2 Native GGUF Loader (Init)** — opens the GGUF with the gguf reader,
  retains its mmap-backed tensor directory, and validates the known LTX-2
  48-block AV tensor signature.
- **LTX-2 Native GGUF Inspector** — displays the compact header and quantization
  inventory.

This is deliberately a loader foundation, not yet a ComfyUI MODEL output.
It does not copy tensor payloads, allocate CUDA memory, or perform inference.
The next milestone adds the native ComfyUI MODEL construction and our fused
Q3_K/Q5_K Linear operation. Do not remove the existing B8 node pack until that
MODEL loader and a one-step native forward have been validated.

## Install

1. Copy this folder into ComfyUI/custom_nodes/ComfyUI-LTX2-Native.
2. Install the dependency in the same Python environment used by ComfyUI:

   python -m pip install -r requirements.txt

3. Restart ComfyUI.
4. Put the LTX-2 GGUF in ComfyUI/models/diffusion_models.

## Initial workflow

LTX-2 Native GGUF Loader (Init) → LTX-2 Native GGUF Inspector

The loader returns a custom LTX2_GGUF handle and a text report. The handle
keeps the reader/mmap alive. No model weights are moved to CPU or GPU.

## Memory safeguards

- Read-only mmap; no full tensor payload copy.
- No CPU inference fallback.
- No pinned-memory staging.
- No eager model construction.
- The native MODEL loader will use a separate, explicit memory-management
  implementation once the custom Linear path is ready.

## Compatibility

This package targets the pruned LTX-2 19B AV GGUF geometry validated by the
current B5/B6 diagnostics: 48 transformer blocks, 4096 video width, 2048 audio
width, 32 attention heads, and 128/64 head dimensions. It intentionally rejects
other LTX model families rather than guessing their architecture.
