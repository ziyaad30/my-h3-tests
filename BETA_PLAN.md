# LTX-2 19B Distilled — Beta Production Plan

Target: ltx-2-19b-distilled-Q3_K_S.gguf.

## Branch separation
- LTX-2-19b: numbered diagnostics and experiments.
- LTX-2-19b-beta: clean production implementation.
- Beta runtime must not import diagnostic modules.

## Diagnostic reference
| Tests | Coverage | State |
|---|---|---|
| 004–009 | GGUF inventory, dimensions, quant/payload inspection | Implemented diagnostics |
| 017–019 | K-quant linear kernels | Implemented diagnostics |
| 023–032 | Video projections, norms, RoPE, attention, FFN, AdaLN and video block | Implemented diagnostics |
| 034–045 | RoPE precision and explicit-grid video block | Implemented diagnostics |
| 046–048 | Long-sequence video block and CUDA dense reference | Implemented diagnostics |
| 049 | AV tensor manifest | Implemented in diagnostics; reuse existing checkpoint inventory, no repeat run |

Diagnostic implementation does not equal full-model validation.

## Production milestones

### B0 — GGUF text encoder and llama-cpp-python integration
Implemented and user-smoke-tested: Gemma3 GGUF, custom 49-state capture, verified 19B V1 normalization, streamed aggregate projection and pre-connector [1,T,3840] features. The loader validates the aggregate shape and 29+29 AV connector tensor counts.

### B1 — AV text connectors
Implemented and user-tested on GTX 1650: official ComfyUI Embeddings1DConnector for both modalities. Exact state-dict keys, shapes and BF16 dtype are checked; each connector runs sequentially using local PyTorch SDPA in FP16 on sm75 and returns CPU BF16 contexts plus a boolean validity mask, and explicitly zeros invalid output positions as in the Lightricks reference processor. Both contexts passed finite checks with shape [1,1024,3840].

### B2 — Standard ComfyUI CONDITIONING
Implemented and user-tested: concatenate video and audio contexts on the last dimension and package the result as standard [[context, {"attention_mask": mask}]] CONDITIONING. The user's run produced finite CPU float32 context [1,1024,7680] and boolean mask [1,1024]. Upstream ComfyUI LTXAV source inspection confirms that extra_conds consumes attention_mask metadata, preprocess_text_embeds preserves an already-processed combined-width context, and _prepare_context splits video/audio channels while forwarding the mask. Gate still open: execute the actual target model forward path and confirm runtime acceptance.

### B3 — Clean package and checkpoint config
Checkpoint inventory already completed in the diagnostic branch and supplied by the user: GGUF v3, ltxv architecture, 3,510 tensors, 48 contiguous transformer blocks, all eight AV attention/FFN module families in every block, and Q3_K/Q5_K/F32/BF16 distribution. Test 049 provides the exact per-block tensor paths and shape/quantization details. Do not repeat header or block-manifest tests. Remaining work is to turn the existing inventory into a strict production loader schema and verify package imports.

### B4 — GGUF loader and linear backend
B4.0 now ports the GGUF directory reader and validated Test 017 Q3_K/Q5_K packed Triton linear backend into the clean beta package. A ComfyUI probe loads a selected real checkpoint projection, keeps packed weights on CUDA without expanding the matrix, and compares a four-token projection against independent `gguf.quants` CPU dequantization. B4.0 Q3_K passed on the real distilled checkpoint (block 10 attn1.to_q, max absolute error 6.44e-6). B4.1 now pairs that regression with a Q5_K projection from block 0 and compares both against independent CPU dequantization. These remain isolated linear projections, not a transformer block.
Gate B4.1 passed on the user's real checkpoint: block-10 Q3_K max absolute error 6.44e-6 and block-0 Q5_K max absolute error 6.68e-6. B4.2.2 adds bounds-checked F32/BF16 payload loading, CUDA dense linears with hardware-aware dtype selection (BF16 checkpoints execute as FP16 on Turing sm75), matching optional bias support, and an automatic real-checkpoint CPU-reference probe. The probe tests each eligible dense format present in the selected checkpoint; an absent format is reported as NOT PRESENT rather than blocking the available-format test. For the user's Q3_K_S distilled checkpoint, the scan found 0 eligible F32 matrices and 24 eligible BF16 matrices (plus 2 oversized BF16 matrices). The user-run B4.2.2 BF16 projection passed: audio_adaln_single.linear.weight [12288,2048] plus its bias, FP16 execution on sm75, maximum absolute difference 0.00452041626 against the CPU reference. F32 is not present in this checkpoint's eligible matrices and is not claimed.

### B5 — Complete AV transformer block
B5.0 is implemented as a one-block real-weight integration probe. It validates all six attention modules, Q/K RMSNorms, both FFNs, four modulation tables, and the LTX-2 19B DiT-side video/audio caption projections. It follows ComfyUI LTXAV ordering: video/audio self-attention, video/audio text cross-attention, bidirectional AV exchange from pre-exchange snapshots, then both gated FFNs. It uses the existing packed Q3_K/Q5_K backend and dense F32/BF16 loader, stages each matrix separately on CUDA, uses ComfyUI split-RoPE helpers and PyTorch SDPA, and consumes the actual B1 connector contexts/mask. The B5.0 probe uses deterministic synthetic video/audio hidden states and zero timestep modulation; it is a real-weight block-forward integration test, not real latent/model generation. The 19B DiT-side caption projections (3840→4096 video and 3840→2048 audio, each two linear layers with GELU-tanh) are applied before the block.
Gate: **PASSED by user on GTX 1650** with block 10, all 72/72 tensors, 32 real projections (4 BF16, 28 Q3_K), finite video output [1,8,4096] (RMS 2.569479), finite audio output [1,8,2048] (RMS 2.184517), 2999.668 ms total and 101.3 MiB peak CUDA allocation. Actual connector contexts and 19B DiT-side caption projections were used. Hidden activations remained deterministic synthetic FP32 and timestep modulation remained zero; this is not full-model inference or generation. **Next: B5.1** replaces synthetic hidden states and zero timestep modulation with latent-derived patchified inputs and checkpoint-driven timestep/AdaLN modulation.

### B6 — All 48 transformer blocks with streamed weight offload
**Implemented:** `LTX2FullAVForwardProbe` runs blocks 0..47 in order, loading one block wrapper at a time and clearing the CUDA cache after every block. It reuses B5.1's real latent patchification, caption projections, checkpoint timestep/AdaLN and latent-derived RoPE. The setup wrapper is released before the transformer loop. The shared streamed loop now reports a native ComfyUI progress bar, advancing once per completed block, and records per-block video/audio RMS for stability inspection.

**User-run B6 execution:** all 48/48 blocks completed on the target setup in 80,218.961 ms; 1,344 real projections executed (1,176 Q3_K, 168 Q5_K), with one block resident at a time and 48 cache clears. Outputs were finite: video RMS 49.43737, audio RMS 1245.724; CUDA peak 227.5 MiB. This is execution evidence only, not a numerical-reference pass. The audio RMS is high enough that the next run must inspect the per-block RMS trace before proceeding to the sampler. B6.1 is that stability-trace rerun; output projection/unpatchification and sampler remain blocked on understanding the growth.

Gate: full forward completes with finite outputs and bounded VRAM use, then per-block activation growth is reviewed before sampler work.

### B7 — Real video/audio latent path and distilled sampler
Implement patchifier/unpatchifier, positional IDs, latent layouts, VAE integration, real encoded latent input, distilled schedule and guidance.
Gate: real latents and validated text conditioning traverse the model and decode.

### B8 — Beta hardening
ComfyUI UX, validation, caching, RAM/VRAM handling, profiling and regression tests for each claimed quantization.
Gate: clean install, model load, prompt encoding, generation, decode and repeat-run regression pass.

## Rules
1. Do not substitute the dev checkpoint or another LTX version.
2. Treat upstream ComfyUI as architectural reference; verify tensor names/dimensions against this GGUF.
3. Synthetic activations are not real latents or generated video.
4. Never claim local GPU tests passed without observed output.
5. Correctness before kernel optimization. Test048 established a CUDA dense diagnostic reference for the CPU/GPU accumulation-order discrepancy; this is diagnostic evidence, not a substitute for the beta B4.2.2 BF16 payload/linear test.
6. Keep milestones small, committed and reversible.


### B5.1 — Real latent patchify and checkpoint AdaLN (implemented; target-GPU validation pending)
Added `LTX2AVLatentBlockProbe` while preserving B5.0. It accepts separate ComfyUI video/audio LATENT dictionaries, uses the upstream LTXAV `SymmetricPatchifier` and `AudioPatchifier`, derives RoPE coordinates from the latent grids, and runs GGUF `patchify_proj` / `audio_patchify_proj`. The video/audio timestep MLPs and four AV cross timestep branches are computed from checkpoint weights and passed into the real-weight block. A contiguous block range is streamed one block at a time; `blocks_per_chunk` controls garbage collection and CUDA cache clearing. No sampler, final output projection, VAE decode or generation is claimed. User supplied a target-GPU B5.1 execution log; see the B5.1 result below. Numerical validation remains pending.


### B5.2 — Independent timestep/AdaLN reference (implemented; target-GPU validation pending)
Added `LTX2AdaLNReferenceProbe`. It compares all six checkpoint-driven timestep branches (video/audio main AdaLN, video/audio cross scale-shift, and video/audio cross gates) against an independent CPU reference built from decoded GGUF dense tensors, CPU timestep embeddings, CPU SiLU and NumPy matrix multiplication. The CUDA side calls the same production B5.1 timestep/AdaLN helper. It reports per-branch maximum absolute/relative errors at rtol=0.02 / atol=0.02. This isolates the timestep/AdaLN stage; patchifier, RoPE, attention and FFN reference checks remain open. User-run target-GPU result: **PASS, 6/6 branches** at rtol=0.02 / atol=0.02, total 1985.837 ms. Maximum absolute differences: video timestep 0.00130605698; audio timestep 0.00235843658; video cross scale-shift 0.0258636475; audio cross scale-shift 0.00101709366; video cross gate 0.000218153; audio cross gate 0.000088095665. This closes the six timestep/AdaLN branch comparison only; patchifier, RoPE, attention, FFN and complete-block numerical validation remain open.


### B5.1 — User-run execution result
User supplied a B5.1 run on the target setup: block 10 executed with real ComfyUI video latent `[1,128,2,8,8]` and audio latent `[1,8,9,16]`; patchification produced 128 video and 9 audio tokens. The checkpoint path executed 52 real projections (24 BF16, 28 Q3_K), yielding finite video `[1,128,4096]` RMS 71.07897 and audio `[1,9,2048]` RMS 12.2557. Total 4694.066 ms and 227.5 MiB CUDA peak. The user log labels the result EXECUTED and numerical validation pending; do not call it a numerical pass.


### B5.3 — Latent patchify + projection numerical reference (implemented; target-GPU run pending)

Added `LTX2LatentPatchifyReferenceProbe`. It accepts the same real ComfyUI video/audio LATENT dictionaries as B5.1. The ComfyUI patchifier outputs and latent coordinates are compared against an independent NumPy implementation of the video and audio layout transforms and coordinate construction; the video causal-coordinate fix is selectable to match B5.1. The two checkpoint patchify projections are then compared against independent CPU GGUF dense-payload decoding, NumPy matrix multiplication and stored biases. Patchify token layouts are required to match exactly; coordinates use absolute tolerance 1e-7; CUDA projection outputs use rtol=0.02 / atol=0.02. This gate validates patchify/layout, coordinate generation and the two patchify projections only. It does not validate AdaLN, RoPE application, attention, FFNs or the complete AV block. User-run target-GPU result: **PASS** in 138.129 ms. Video/audio patch layouts matched exactly; video coordinates matched exactly; audio coordinates max absolute difference 2.98023224e-08; both patchify projections matched the independent CPU reference exactly. This closes patchify/layout/coordinate/projection validation.


### B5.3 — User-run numerical reference result

The user ran B5.3 on the target setup with the real video latent `[1,128,2,8,8]` and audio latent `[1,8,9,16]`. Video/audio patchification matched the independent NumPy layouts exactly. Video coordinates matched exactly; audio coordinate maximum absolute difference was 2.98023224e-08 against 1e-7 tolerance. Both real checkpoint patchify projections matched independent CPU GGUF decode + NumPy matrix multiplication + stored bias exactly (max absolute and relative differences 0). Total 138.129 ms. Result: PASS. This closes patchify/layout/coordinate/projection validation only.

### B6 — Full 48-block forward implementation

Added `LTX2FullAVForwardProbe`, a fixed full-range wrapper around the existing streamed latent AV forward. It executes all 48 blocks in order, with one block at a time and cache clearing every block. It consumes the same real ComfyUI latents and AV text contexts as B5.1, applies checkpoint patchify/caption projections and timestep/AdaLN, and derives RoPE from the latent positions. Target-GPU execution has not yet been supplied. The node does not include final output projections, sampler schedule, latent unpatchification or VAE decode.


### B6.1 — Per-block activation stability trace

The shared B5.1/B6 streamed loop now uses `comfy.utils.ProgressBar` and updates it after every transformer block. It also reports video and audio RMS after each block. Re-run the B6 node to capture the trace. The goal is to identify whether audio activation magnitude grows gradually or spikes at a particular block before implementing the output head and sampler.


### B6.1 — Audio activation sub-stage trace

The B6 trace showed audio RMS rising sharply between blocks 3 and 4 and remaining above 1,200 for much of the stack. The streamed block now records audio RMS after audio self-attention, audio text cross-attention, video-to-audio cross-attention, and audio FFN, while retaining the per-block progress bar. It also prints the exact GGUF FFN projection and output tensor dimensions. This is an instrumentation-only update: no model math has been changed. Re-run B6 to identify the first sub-stage responsible before modifying FFN or attention behavior.


### B6.2 — FFN activation and gated-residual instrumentation

The streamed AV block now records the audio FFN input, post-AdaLN input, first projection, tanh-GELU output, second projection, learned gate, gated update and residual output for blocks 4 and 5. It also records the corresponding video FFN stages for blocks 45–47, where the video stream's final RMS increase was observed. The diagnostic does not change model mathematics. The native ComfyUI progress bar remains active and advances per completed transformer block. Re-run B6 to determine whether the growth originates in the FFN projections, activation, gate or residual accumulation. No sampler or output head is claimed by this instrumentation update.


## B6.1 — Audio FFN numerical reference

- Node: **LTX-2 Beta: Audio FFN Numerical Reference (B6.1)**.
- Executes real checkpoint blocks 0–4 using the streamed B5.1 path and captures block 4 audio FFN tensors.
- Compares both checkpoint FFN linear layers against independent CPU GGUF dequantization (Q3_K/Q5_K), NumPy matrix multiplication and stored biases; checks tanh-approximate GELU, gated update and residual addition.
- Reuses the captured checkpoint gate on both paths to isolate FFN math from AdaLN.
- Native ComfyUI progress bar advances once per streamed block.
- Implemented; user-side GPU numerical result is pending.


## PERF-06 — Selectable attention backend

The LTX-2 Beta AV Text Connectors node and both distilled AV sampler nodes expose an `attention_backend` selector:

- `Auto`: conservative default; currently resolves to PyTorch SDPA to preserve the validated path.
- `PyTorch SDPA`: explicitly use PyTorch scaled-dot-product attention.
- `xFormers`: use ComfyUI's xFormers connector attention and xFormers memory-efficient attention in the streamed AV transformer. Transformer attention Q/K/V are converted to FP16 for the Turing-compatible xFormers kernel and restored to FP32 before the output projection.

The selection is local to the LTX-2 nodes and does not change ComfyUI's global attention setting. The connector node and sampler node each have their own selector. Keep both on `Auto` for the baseline, then select `xFormers` on both for a controlled comparison. An unavailable/incompatible xFormers selection raises an error instead of silently switching backend. No sampler schedule, latent, GGUF weights, or denoising equations were intentionally changed. GPU numerical and speed validation remains pending.
