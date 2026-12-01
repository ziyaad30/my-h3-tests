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

### B0 — Clean package and checkpoint config
Create isolated package, model config, explicit tensor-name/shape/quant validation and import checks.
**Gate:** clean ComfyUI import and exact checkpoint manifest validation.

### B1 — GGUF loader and linear backend
Reuse proven reader/kernels only after source inspection. Support actual tensor types, bias handling and CUDA execution; no silent CPU fallback.
**Gate:** selected block weights load and projections match accepted CUDA reference tolerances.

### B2 — Complete AV transformer block
Implement official ComfyUI LTXAV semantics using exact tensor map: video/audio self-attention, both text cross-attention paths, both AV exchange paths, AdaLN/gates/residuals, both FFNs, masks and RoPE.
Begin with synthetic activations and real GGUF weights.
**Gate:** exact stage order and shapes; all required weights present; stage comparisons pass.

### B3 — All 48 transformer blocks
Block-specific weights, sequence handling and memory-aware execution after correctness.
**Gate:** full forward completes with finite, reproducible outputs.

### B4 — Real video/audio latent path
Patchifier/unpatchifier, positional IDs, latent layouts, VAE integration and real encoded latent input.
**Gate:** real latent and supplied conditioning traverse the model and decode.

### B5 — Distilled sampler and conditioning
Implement the correct distilled schedule, guidance, masks/chunking and conditioning. Integrate text encoder after core transformer path.
**Gate:** prompt-to-video generation works.

### B6 — Beta hardening
ComfyUI UX, validation, caching, RAM/VRAM handling, profiling and regression tests for each claimed quantization.
**Gate:** clean install, model load, generation, decode and repeat-run regression pass.

## Rules
1. Do not substitute the dev checkpoint or another LTX version.
2. Treat upstream ComfyUI as architectural reference; verify tensor names/dimensions against this GGUF.
3. Synthetic activations are not real latents or generated video.
4. Never claim local GPU tests passed without observed output.
5. Correctness before kernel optimization. Test048 established a CUDA dense diagnostic reference for the CPU/GPU accumulation-order discrepancy.
6. Keep milestones small, committed and reversible.
