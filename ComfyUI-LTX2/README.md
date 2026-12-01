# LTX-2 19B — ComfyUI experiment

Experimental implementation for the LTX-2 19B distilled GGUF path.

## First milestone: Test 001

This branch adds a ComfyUI node that reads a selected GGUF checkpoint's header and tensor directory. It does not load model weights or run inference yet.

1. Copy `ComfyUI-LTX2` into `ComfyUI/custom_nodes/`.
2. Put the LTX-2 distilled Q3_K_S GGUF in `ComfyUI/models/diffusion_models/`.
3. Restart ComfyUI.
4. Add **LTX-2 GGUF Inspect (Test 001)** from **LTX-2/Diagnostics**.
5. Select the checkpoint and queue the workflow.

Expected console output is deliberately short:
- `[LTX-2 TEST 001] GGUF header inspection passed`
- tensor count and GGUF version

The node's STRING output contains a compact metadata and tensor sample report.

## Second milestone: Test 002

Adds **LTX-2 Structure Inspect (Test 002)** in the same category. It scans the complete GGUF tensor directory (names, dimensions and quant types only) and reports detected transformer block indices, audio/video/shared tensor-name groups, attention/feed-forward/modulation/projection samples, and selected metadata. It does not read tensor payloads, allocate model weights, or run inference.

Use the same checkpoint dropdown. The STRING output contains the structure report; the console prints only the versioned test line and tensor/block counts.

## Third milestone: Test 003

Adds **LTX-2 Tensor Inventory (Test 003)**. This diagnostic groups exact tensor paths across transformer blocks, reports per-path dimensions and quantization types, counts the actual first-level module names (for example, attention submodules), and lists all tensors outside the transformer blocks. It does not load tensor payloads or run inference.

Use the same GGUF dropdown. The STRING output contains the inventory; the console prints only a short versioned test line.

## Development rules

- Keep this implementation isolated from `ComfyUI-H3`.
- Test through ComfyUI nodes, not standalone scripts.
- Keep console diagnostics short and versioned.
- Do not claim model compatibility until tensor layouts and operations are verified.


## Fourth milestone: Test 004

Adds **LTX-2 Architecture Audit (Test 004)**. It turns the GGUF tensor directory into a dimension-oriented block blueprint: expected module presence across blocks, attention projection shapes, FFN shapes, modulation paths, and top-level conditioning/projection tensors. Dimensions are explicitly reported in GGUF file order. It does not load tensor payloads or run inference, and it does not claim to determine attention head counts, RoPE details, operation ordering, or gate equations.

Run it from **LTX-2/Diagnostics** using the same checkpoint dropdown. Console output is limited to the versioned test line and tensor/block counts.
