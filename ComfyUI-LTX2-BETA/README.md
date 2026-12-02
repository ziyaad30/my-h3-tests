# LTX-2 19B Distilled Beta

Clean ComfyUI custom-node package for ltx-2-19b-distilled-Q3_K_S.gguf.

## Current implementation

1. **Gemma GGUF Loader** loads Gemma3 through the custom llama-cpp-python build and validates the distilled checkpoint inventory.
2. **Gemma Prompt Features** captures all 49 Gemma states, applies the verified 19B V1 normalization, and streams the aggregate projection in FP16 CUDA row chunks and returns FP16 prompt features.
3. **AV Text Connectors** uses ComfyUI's official 2-block Embeddings1DConnector implementation. It strictly validates each modality's 29 tensor names, shapes and BF16 dtype, then runs video and audio sequentially and returns separate FP16 contexts and a binary attention mask. As in the reference Lightricks processor, invalid/padded output positions are explicitly zeroed with that mask.
4. **Build CONDITIONING** concatenates video and audio contexts on the final feature axis and returns standard ComfyUI `CONDITIONING`: `[[context, {"attention_mask": mask}]]`.

The connector stage uses ComfyUI's own attention, FFN, RMSNorm, RoPE and learned-register implementation. On GTX 1650 / sm75, connector execution is FP16 with PyTorch SDPA; checkpoint weights remain in their original BF16 format, while CPU context outputs are stored as FP16. Only one modality connector is placed on CUDA at a time. CUDA is required; there is no CPU inference fallback.

## Workflow

Gemma GGUF Loader -> Gemma Prompt Features -> AV Text Connectors -> Build CONDITIONING.

Connect both video_context, audio_context and attention_mask from AV Text Connectors to Build CONDITIONING. The final node outputs standard ComfyUI CONDITIONING for downstream LTX-2 model/sampler nodes.

The final conditioning tensor has shape `[B, T, 7680]` for this distilled checkpoint (video 3840 + audio 3840). The mask is carried in the standard conditioning metadata dictionary.

## Runtime requirements

- ComfyUI Python environment with PyTorch CUDA and safetensors.
- ComfyUI build exposing comfy.ldm.lightricks.embeddings_connector.Embeddings1DConnector.
- Custom llama-cpp-python wheel containing llama_get_gemma3_layer_outputs. Set llama_wheel_path to the extracted isolated package directory if it is not installed into the ComfyUI environment.
- Target Gemma3 GGUF and ltx-2-19b-embeddings_connector_distill_bf16.safetensors.

## Installation

Copy this ComfyUI-LTX2-BETA directory into ComfyUI/custom_nodes/, then restart ComfyUI. Enter the absolute paths to the Gemma GGUF and connector safetensors in the loader node.

## Validation status

Tests 052, 053 and 054 passed according to user-run diagnostic logs. The B0 Gemma loader/prompt-feature smoke test passed. The B1.3 connector forward test passed on the user's GTX 1650: video and audio outputs were both finite BF16 `[1,1024,3840]` tensors.

B2.0 standard CONDITIONING construction passed the user's ComfyUI test with context `[1,1024,7680]`, float32 CPU storage, a boolean `[1,1024]` mask and finite values. Upstream ComfyUI LTXAV source inspection confirms that its `extra_conds` path consumes `attention_mask` metadata and its `preprocess_text_embeds` accepts an already-processed context with the combined video+audio width. The actual target model forward pass is not yet tested. This is not yet a complete LTX-2 generation pipeline.

See BETA_PLAN.md for the production milestones.


## B4.0 — Real GGUF K-quant projection probe

The beta package now includes the production packed Q3_K/Q5_K linear backend and a focused integration node. It reads one selected real checkpoint projection, keeps its packed bytes as CUDA uint8 (never expands the full matrix on GPU), executes the validated Test 017 Triton batched kernel, and compares against an independent CPU reference decoded with `gguf.quants`. Start with block 10 `attn1.to_q.weight` (Q3_K). The node validates one projection only; it does not claim a complete transformer block or generation.


## B4.1 — Paired Q3_K and Q5_K projection validation

Run **LTX-2 Beta: Paired Q3_K + Q5_K Projection Test (B4.1)** against the distilled checkpoint. It validates the already-passed block-10 Q3_K attention Q projection and a real block-0 Q5_K attention Q projection, each with four deterministic token vectors and an independent CPU reference. Both must pass at rtol=1e-4 / atol=1e-4 before moving on to mixed-precision tensor loading and full block assembly. This remains two isolated linear projections, not a transformer block.


## B4.2.2 — Available-format dense projection validation

The dense probe now tests each eligible dense format actually present in the selected GGUF. It does not require both F32 and BF16. On the user's `ltx-2-19b-distilled-Q3_K_S.gguf`, discovery found no eligible F32 matrix and 24 eligible BF16 matrices (two additional BF16 matrices exceed the 64 MiB probe limit). The user-run BF16 test passed on `audio_adaln_single.linear.weight` [12288,2048] with its matching bias: FP16 execution on sm75, maximum absolute difference 0.00452041626 against the independent CPU reference. No F32 execution is claimed.

## B5.0 — Real-weight single AV transformer block

Adds **LTX-2 Beta: AV Transformer Block Forward Test (B5.0)**. Connect the `video_context`, `audio_context`, and `attention_mask` outputs from **AV Text Connectors** directly to this node. Select the distilled Q3_K_S checkpoint; block 10 and 8 video/audio diagnostic tokens are the defaults.

B5.0 validates the full single-block LTXAV operation order with real checkpoint weights: video/audio self-attention, both text cross-attention paths, bidirectional audio/video exchange, AdaLN table modulation and gated FFNs. It also applies the 19B DiT-side caption projections to the 3840-wide connector outputs (video 3840→4096, audio 3840→2048). The block's Q3_K/Q5_K matrices use packed CUDA Triton projections; dense F32/BF16 matrices use the hardware-aware dense backend. Matrices are staged individually rather than expanding the block into a full dense GPU weight set. RoPE uses ComfyUI's LTX split-RoPE helpers and attention uses PyTorch SDPA.

This is deliberately a first integration gate: the hidden video/audio token inputs are deterministic synthetic tensors and timestep modulation is zero, while the text contexts and every loaded model weight are real. It does not claim real latent processing, full 48-block inference, or generation. A passing B5.0 run establishes that one complete real-weight AV block executes with the actual connector contexts; B5.1 will replace the diagnostic hidden states and modulation with latent-derived inputs.

See BETA_PLAN.md for the production milestones.


## B5.0 — User-run integration result

**PASS** on the user's GTX 1650 with `ltx-2-19b-distilled-Q3_K_S.gguf`, block 10, 72/72 block tensors, and 48-block checkpoint inventory. All 32 real-weight projections executed (4 BF16, 28 Q3_K). The run used actual B1 connector contexts, the LTX-2 19B DiT-side caption projections, ComfyUI split-RoPE helpers and the complete single-block AV path. Finite outputs: video `[1,8,4096]` RMS 2.569479; audio `[1,8,2048]` RMS 2.184517. Total 2999.668 ms; CUDA peak allocation 101.3 MiB. Hidden states were deterministic synthetic FP32 and timestep modulation was zero, so this confirms one real-weight block forward only—not full-model inference or generation.

**Next milestone: B5.1.** Replace the synthetic hidden states with latent-derived patchified video/audio inputs and replace zero timestep tensors with the checkpoint-driven AdaLN/timestep path. Keep the B5.0 diagnostic node available as a regression test.


## B5.1 — Real latent + checkpoint AdaLN AV block test

The **LTX-2 Beta: Real Latent + AdaLN AV Block Test (B5.1)** takes separate ComfyUI video/audio `LATENT` inputs and B1 connector outputs. It uses ComfyUI's LTXAV `SymmetricPatchifier`, `AudioPatchifier`, latent-to-pixel coordinate conversion and split-RoPE path. Checkpoint `patchify_proj` and `audio_patchify_proj` convert real latent tokens into 4096/2048 hidden states. The checkpoint video/audio timestep MLPs and four AV cross timestep branches produce the AdaLN modulation; B5.0 remains unchanged. A selected contiguous block range is streamed one block at a time, with configurable CUDA cache clearing every `blocks_per_chunk` blocks (default 1). This is still a block-forward probe, not a sampler, final output projection, VAE decode or generation. **Implementation run by user:** see the B5.1 result below; numerical validation remains pending.


## B5.2 — Timestep and AdaLN numerical reference

Adds **LTX-2 Beta: Timestep + AdaLN Numerical Reference (B5.2)**. Select the same distilled Q3_K_S checkpoint, block 10 and normalized timestep used for B5.1. The probe computes an independent CPU reference for all six checkpoint timestep branches by decoding the GGUF dense payloads, applying the LTX timestep embedding, CPU SiLU and NumPy matrix multiplication with the stored biases. It compares those results with the production B5.1 CUDA timestep/AdaLN helper and reports maximum absolute and relative error for every branch. BF16 weights are evaluated in FP32 for the reference; the CUDA production path retains its hardware-aware FP16 execution on sm75. The current tolerance is rtol=0.02 / atol=0.02. This validates timestep/AdaLN projections only; it does not validate patchification, RoPE, attention, FFNs or the complete AV block. **User-run result: PASS (6/6 branches)** on the target GTX 1650. The six branches passed at rtol=0.02 / atol=0.02. Maximum absolute differences were 0.00130605698 (video timestep), 0.00235843658 (audio timestep), 0.0258636475 (video cross scale-shift), 0.00101709366 (audio cross scale-shift), 0.000218153 (video cross gate), and 0.000088095665 (audio cross gate). Total 1985.837 ms. This validates the six timestep/AdaLN branches only.


### B5.1 — User-run execution result

The user ran B5.1 on `ltx-2-19b-distilled-Q3_K_S.gguf`, block 10, with real ComfyUI video latent `[1,128,2,8,8]` and audio latent `[1,8,9,16]`. Patchification produced 128 video tokens and 9 audio tokens, with real checkpoint patchify, caption and timestep/AdaLN weights. All 52 real projections executed (24 BF16, 28 Q3_K); outputs were finite: video `[1,128,4096]` RMS 71.07897 and audio `[1,9,2048]` RMS 12.2557. Total 4694.066 ms; CUDA peak 227.5 MiB. One block was streamed and the cache cleared once. The user's log explicitly records `RESULT: EXECUTED | target-GPU numerical validation pending`. This confirms execution, not numerical correctness or full-model inference.


## B5.2 — User-run numerical reference result

The user ran B5.2 on the target setup with block 10 and normalized timestep 0.5. All six timestep/AdaLN branches passed the independent CPU reference comparison at rtol=0.02 / atol=0.02. Maximum absolute differences: video timestep 0.00130605698; audio timestep 0.00235843658; video cross scale-shift 0.0258636475; audio cross scale-shift 0.00101709366; video cross gate 0.000218153; audio cross gate 0.000088095665. Total 1985.837 ms. This does not validate patchification, RoPE, attention, FFNs or the full AV block.

## B5.3 — Latent patchify + projection numerical reference

Adds **LTX-2 Beta: Latent Patchify + Projection Numerical Reference (B5.3)**. Connect the same ComfyUI video and audio LATENT outputs used by B5.1; select the distilled checkpoint and block 10. The probe compares ComfyUI's video/audio patchifier outputs and latent coordinates against a separate NumPy implementation, then compares the real checkpoint `patchify_proj` and `audio_patchify_proj` CUDA outputs against CPU GGUF dense-payload decode + NumPy matrix multiplication + stored biases. Patchification/layout and coordinate checks are exact (coordinates allow 1e-7); projection tolerance is rtol=0.02 / atol=0.02. This gate does not validate AdaLN, RoPE application, attention, FFNs or a full AV block. User-run target-GPU result: **PASS** in 138.129 ms. Video/audio patch layouts matched exactly; video coordinates matched exactly; audio coordinates max absolute difference 2.98023224e-08; both patchify projections matched the independent CPU reference exactly. This closes the patchify/layout/coordinate/projection gate.


## B6 — Complete 48-block streamed AV forward

Adds **LTX-2 Beta: Full 48-Block AV Forward (B6)**. Connect the same video/audio LATENT inputs and AV Text Connectors outputs used for B5.1. The node runs the complete checkpoint transformer range 0..47 with one block loaded/executed at a time and CUDA cache clearing after each block. It reuses the B5.1 latent patchification, checkpoint caption projections, timestep/AdaLN branches, latent-derived RoPE and AV block implementation. The setup block wrapper is released before the streamed transformer loop. This is the first complete 48-block forward gate; it does not yet apply the final video/audio output projections, distilled sampler schedule, latent unpatchification or VAE decode. Target-GPU execution pending.


## B6 — User-run full-forward execution

The user completed all 48 transformer blocks on the target setup. The run executed 1,344 real checkpoint projections (1,176 Q3_K and 168 Q5_K), cleared the CUDA cache 48 times, and took 80,218.961 ms. Finite outputs: video `[1,128,4096]` RMS 49.43737; audio `[1,9,2048]` RMS 1245.724. Peak CUDA allocation was 227.5 MiB. This is a complete forward execution, not a numerical-reference pass or generated video. The audio RMS is unusually high relative to the single-block B5.1 output, so per-block RMS inspection is required before sampler work.

The streamed block loop now displays ComfyUI's native progress bar, updating once per completed block, and reports per-block video/audio RMS. Re-run B6 to obtain the activation stability trace.


## B6.1 — Audio activation tracing

The B6 node now reports exact GGUF FFN tensor dimensions and audio RMS after each block's audio self-attention, text cross-attention, video-to-audio cross-attention, and FFN. The native ComfyUI progress bar remains active and advances once per completed block. No numerical operations have been changed in this update; the new report is intended to isolate the source of the audio RMS growth seen in the user's B6 trace.


## B6.2 — FFN activation tracing

The B6 forward report now includes detailed FFN activation RMS values for audio blocks 4 and 5, and video blocks 45–47. Each trace separates the residual input, normalized/AdaLN input, first projection, tanh-GELU activation, second projection, learned gate, gated update and residual output. This is instrumentation only; the transformer computation is unchanged. The ComfyUI progress bar advances once per completed block.


### B6.1 — Audio FFN numerical reference

A focused CPU-vs-CUDA comparison for block 4's audio FFN. The node streams blocks 0–4, captures the actual block-4 FFN tensors, independently dequantizes its Q3_K/Q5_K GGUF matrices on CPU, and compares projection, tanh GELU, output projection, gated update and residual addition. It uses the captured checkpoint gate on both paths to isolate FFN math. Native ComfyUI progress is shown per block. Implemented; awaits a user-side GPU run.


## B7 — Final AV output projections and latent unpatchification

Adds **LTX-2 Beta: Final AV Output + Unpatchify (B7)**. It streams all 48 transformer blocks, applies the checkpoint video/audio output timestep embeddings and learned scale-shift tables, runs `proj_out` and `audio_proj_out`, then uses ComfyUI's video and audio patchifiers to reconstruct latent-shaped velocity tensors. The node exposes separate video/audio `LATENT` outputs and displays native progress during block execution and output reconstruction. This is not yet a sampler or decoded video.


## B8 — Distilled AV sampler

Adds **LTX-2 Beta: Distilled AV Sampler (B8)**. Feed the native ComfyUI video/audio LATENT outputs, AV text connector outputs, and the distilled GGUF. The node creates deterministic seeded Gaussian noise and streams all 48 transformer blocks for each selected sigma step.

**Important prediction conversion:** B7 returns the transformer's raw velocity prediction. B8 now applies the official LTX-2 X0Model conversion, `x0 = sample - sigma * velocity`, separately to video and audio before applying the official EulerDiffusionStep update. It no longer treats raw velocity as a denoised latent.

The **steps** input is required: the user must explicitly choose a value from 1–50; there is no built-in default or automatic fallback. At 8, B8 uses the exact official distilled sigma schedule. Other step counts resample the official sigma curve; those custom schedules are derived schedules, not separately published distilled presets. The sampler preserves the incoming ComfyUI latent dictionaries and their metadata. B8 shows one continuous native ComfyUI progress bar for the full run: 48 transformer blocks × the selected number of steps (for example, 384 units at 8 steps). It advances once per completed block, with no separate micro-progress bars per step.

This is still a beta sampler: successful execution and finite tensors do not establish visual quality or full numerical equivalence. Video/audio VAE decoding and output-quality validation remain separate milestones.\n

## Duration to frames utility

Adds **LTX-2 Beta: Duration to Frames**. Set duration in seconds and frame rate (FPS). The node outputs a frame count for both native latent inputs: connect **frames** to `EmptyLTXVLatentVideo.length` and `LTXVEmptyLatentAudio.frames_number`; connect **frame_rate** to the audio node's `frame_rate`. It rounds to the nearest valid LTX frame count (8n+1) and reports the resulting exact duration as `actual_seconds`. LTX frame duration is measured across frame intervals: `(frames - 1) / fps`.


## Resolution Info utility

**LTX-2 Beta: Resolution Info** accepts an aspect ratio, megapixel target, and alignment multiple (default 32), then outputs separate `width` and `height` INT pins. Dimensions are rounded up to the selected multiple for LTX-2 compatibility.


## B8 I2V — Isolated image-to-video sampler

Adds **LTX-2 Beta: Distilled AV Sampler (B8 I2V)** as a separate node and implementation file. The original **Distilled AV Sampler (B8)** source and registration are left unchanged.

Connect the LATENT output of ComfyUI's **LTXVImgToVideoInplace** directly to the new node's **video_latent** input. The node reads the standard ComfyUI `noise_mask` metadata. ComfyUI's LTXVImgToVideoInplace writes `1 - strength` over the encoded image frames. The I2V sampler follows ComfyUI LTXAV inpainting: clean source latent is inserted into preserved positions at model input, the mask is patchified into per-token video timesteps, and the clean source is blended back into the denoised estimate. When no mask is present (including bypass), it follows the same text-to-video initialization path as B8.

The audio initialization, AV transformer, sigma schedule, velocity-to-X0 conversion, Euler update and progress accounting are kept aligned with B8. This implementation is isolated from B8; target-GPU image-to-video validation is pending.


### B8 I2V correction — ComfyUI LTXAV inpaint parity

The isolated B8 I2V node now follows the ComfyUI LTXAV inpainting path rather than a generic noisy-source trajectory. At each sigma, the model input is `current * noise_mask + clean_source * (1-noise_mask)`; the denoised estimate is blended with the clean source using the same mask; and the Euler update advances the original current latent state. The mask is also patchified exactly as ComfyUI's `LTXAV.process_timestep` does, producing per-video-token timesteps for the streamed transformer and final video output head. Audio timestep handling remains unchanged. The original B8 node and default B7/T2V calls retain their prior scalar-timestep path. Static source verification completed; target-GPU I2V validation remains required.


## PERF-02 — Run-local prompt projection reuse

The isolated B8 I2V sampler now caches the checkpoint's projected video and audio caption contexts for the duration of one sampling run. The two prompt-dependent caption projection stacks execute once, then their CUDA-resident outputs are reused for each denoising step. The cache is created inside the sampler, cleared after sampling, and is never shared across prompts or workflow executions. Gemma encoding, AV connector execution, latent patchification, timestep/AdaLN modulation, transformer blocks, and denoising math are unchanged. The sampler prints a `[LTX-2 PERF-02]` line; `prompt_caption_projections=1` confirms the cache was built once. Compare against PERF-01 with the same prompt, seed, resolution and step count. GPU performance and output-quality validation remain user-side.

## PERF-03 — Prompt normalization and readable timing

The Gemma prompt feature node now normalizes common typographic punctuation before tokenization: curly quotation marks and apostrophes become straight ASCII, typographic dashes become hyphens, and ellipses become three periods. HTML entities are decoded twice, optional `ftfy` repair is applied when installed, and repeated whitespace is collapsed. Accented and other meaningful Unicode letters are preserved rather than discarded. The normalization runs inside the Gemma encoder, so ComfyUI's normal upstream node caching remains responsible for deciding whether prompt features need to be recomputed.

The streamed-block profiler retains its millisecond measurements and adds a `MM:SS.mmm` total-time display. Its log is tagged `test=PERF-03`. This update does not change transformer, sampler, audio, video, or denoising calculations. GPU validation remains user-side.


## PERF-04 — Eight-token tiled Q3_K/Q5_K projection

The performance branch now selects the tiled Triton Q3_K/Q5_K kernel with `tile_tokens=8` instead of 4. Each program reuses one decoded 256-value quantized weight block across up to eight token vectors. The validated `batched` kernel remains available as a fallback, and the previous tiled setting can be restored by changing `KQUANT_TILE_TOKENS` back to 4 in `quant_linear.py`. The selected kernel and tile size are printed once as `[LTX-2 PERF-04]`.

Benchmark using the same prompt, seed, resolution, duration, steps and image-conditioning workflow as the PERF-03 baseline. Compare the four `[LTX-2 PERF B0]` measurements, especially `forward-enqueue` and total time; the timings include asynchronous CUDA execution accounting and the explicit synchronization/cleanup phase. Record peak VRAM and confirm output quality/audio as well. This is a kernel configuration experiment only: no transformer, sampler, sigma, latent, conditioning, Gemma, VAE or denoising math has changed. If tile size 8 is slower, restore 4; if it errors or causes memory pressure, switch back to the validated 4-token tiled configuration.


## PERF-05 — User-selectable streamed-block cleanup interval

The B8 I2V sampler exposes `cleanup_interval` as an integer input (1–48, default 1). This controls how often the streamed transformer loop performs its existing CUDA synchronization, Python garbage collection, and CUDA allocator cache clear. For example, 1 cleans after every block, 2 after every two blocks, and 48 once after the full 48-block pass. The final partial interval is always cleaned. Keep 1 as the safe baseline; compare 2, 4, 8, 16, and 48 while monitoring peak VRAM and generation stability. This changes cleanup cadence only; transformer math, quantized kernels, and sampler schedule are unchanged.


## PERF-06 — Restore SDPA-only attention and FP16 connector contexts

- Removed the experimental xFormers backend and its UI selectors from the AV connector, T2V sampler and I2V sampler.
- Connector attention is again fixed to ComfyUI PyTorch SDPA. The streamed AV transformer uses PyTorch SDPA.
- Gemma aggregate projection and prompt-feature storage use FP16. Connector weights are still loaded from the official BF16 checkpoint and executed in FP16 on the GTX 1650; connector outputs are stored on CPU as FP16.
- The streamed transformer currently converts prompt contexts to FP32 before AV block execution; transformer math and sampler denoising equations are unchanged.
- This changes connector context storage dtype, not the underlying checkpoint tensor dtype. GPU validation is pending.


## PERF-06 — Disable diagnostic CUDA synchronizations during sampling

The production T2V and I2V samplers now call the streamed AV forward with diagnostic collection disabled. This skips per-block video/audio RMS extraction and audio/video FFN stage-trace RMS extraction, which previously called `.item()` repeatedly and forced CUDA synchronization during every transformer block. Final diagnostic RMS extraction is also skipped in this mode. Direct B5.1 diagnostic-node calls and the B7 final-output diagnostic node retain diagnostic collection by default. No transformer, attention, quantized projection, timestep, sampler, or latent math is changed. The profiler labels the run `test=PERF-06` and reports `diagnostics=off`. GPU runtime and output-quality validation remain user-side.
