# LTX-2 19B Distilled — Beta Production Plan

Target: `ltx-2-19b-distilled-Q3_K_S.gguf`.

## Branch separation
- `LTX-2-19b`: numbered diagnostics and experiments.
- `LTX-2-19b-beta`: clean production implementation.
- Beta runtime must not import diagnostic modules.

## Diagnostic reference
| Tests | Coverage | State |
|---|---|---|
| 004–009 | GGUF inventory, dimensions, quant/payload inspection | Implemented diagnostics |
| 017–019 | K-quant linear kernels | Implemented diagnostics |
| 023–032 | Video projections, norms, RoPE, attention, FFN, AdaLN and video block | Implemented diagnostics |
| 034–045 | RoPE precision and explicit-grid video block | Implemented diagnostics |
| 046–048 | Long-sequence video block and CUDA dense reference | Implemented diagnostics |
| 049 | AV tensor manifest | Added; local GGUF output still needs review |

Diagnostic implementation does not equal full-model validation.

## Production milestones

### B0 — GGUF text encoder and llama-cpp-python integration
Implement the first usable production component around the LTX-compatible Gemma GGUF, using the user's existing low-level llama-cpp-python integration and custom layer-output support. Validate tokenizer/BOS handling, decoder execution, extraction of all required layer outputs, and deterministic output shapes.
The LTX text path is not a final-layer-only embedding: it uses multi-layer Gemma features, LTX-trained projection weights, and separate video/audio embedding connectors. Verify the exact projection and connector tensors/assets required by this distilled checkpoint before implementing or assuming their source.
**Gate:** prompt text → GGUF Gemma through llama-cpp-python → validated video and audio conditioning tensors with the expected dimensions and finite values.

### B1 — Conditioning interface and ComfyUI node
Expose the validated encoder through a small ComfyUI node, with prompt token lengths/masks and separate video/audio contexts preserved exactly. No diffusion transformer work is allowed to depend on placeholder or guessed conditioning.
**Gate:** repeatable prompt encoding and conditioning output accepted by a reference shape/value test.

### B2 — Clean package and checkpoint config
Create isolated package configuration, exact target checkpoint tensor-name/shape/quant validation and import checks.
**Gate:** clean ComfyUI import and exact checkpoint manifest validation.

### B3 — GGUF loader and linear backend
Reuse proven reader/kernels only after source inspection. Support actual tensor types, bias handling and CUDA execution; no silent CPU fallback.
**Gate:** selected block weights load and projections match accepted CUDA reference tolerances.

### B4 — Complete AV transformer block
Implement official ComfyUI LTXAV semantics using the exact tensor map: video/audio self-attention, both text cross-attention paths, both AV exchange paths, AdaLN/gates/residuals, both FFNs, masks and RoPE.
Begin with synthetic activations and real GGUF weights.
**Gate:** exact stage order and shapes; all required weights present; stage comparisons pass.

### B5 — All 48 transformer blocks with streamed weight offload
Execute blocks in configurable groups, keeping only the active group of weights resident on CUDA where possible. Preserve video/audio activations across groups; offload completed weights deterministically. Add VRAM budgeting and transfer/execution reporting after correctness is established.
**Gate:** full forward completes with finite, reproducible outputs and bounded VRAM use.

### B6 — Real video/audio latent path and distilled sampler
Implement patchifier/unpatchifier, positional IDs, latent layouts, VAE integration, real encoded latent input, distilled schedule and guidance.
**Gate:** real latents and validated text conditioning traverse the model and decode.

### B7 — Beta hardening
ComfyUI UX, validation, caching, RAM/VRAM handling, profiling and regression tests for each claimed quantization.
**Gate:** clean install, model load, prompt encoding, generation, decode and repeat-run regression pass.

## Rules
1. Do not substitute the dev checkpoint or another LTX version.
2. Treat upstream ComfyUI as architectural reference; verify tensor names/dimensions against this GGUF.
3. Synthetic activations are not real latents or generated video.
4. Never claim local GPU tests passed without observed output.
5. Correctness before kernel optimization. Test048 established a CUDA dense diagnostic reference for the CPU/GPU accumulation-order discrepancy.
6. Keep milestones small, committed and reversible.
