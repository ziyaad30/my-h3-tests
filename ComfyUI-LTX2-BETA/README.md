# LTX-2 19B Distilled Beta

Clean ComfyUI custom-node package for ltx-2-19b-distilled-Q3_K_S.gguf.

## Current implementation

1. **Gemma GGUF Loader** loads Gemma3 through the custom llama-cpp-python build and validates the distilled checkpoint inventory.
2. **Gemma Prompt Features** captures all 49 Gemma states, applies the verified 19B V1 normalization, and streams the BF16 aggregate projection in CUDA row chunks.
3. **AV Text Connectors** uses ComfyUI's official 2-block Embeddings1DConnector implementation. It strictly validates each modality's 29 tensor names, shapes and BF16 dtype, then runs video and audio sequentially and returns separate BF16 contexts and a binary attention mask. As in the reference Lightricks processor, invalid/padded output positions are explicitly zeroed with that mask.
4. **Build CONDITIONING** concatenates video and audio contexts on the final feature axis and returns standard ComfyUI `CONDITIONING`: `[[context, {"attention_mask": mask}]]`.

The connector stage uses ComfyUI's own attention, FFN, RMSNorm, RoPE and learned-register implementation. On GTX 1650 / sm75, connector execution is FP16 with local PyTorch SDPA; checkpoint weights and CPU outputs remain BF16. Only one modality connector is placed on CUDA at a time. CUDA is required; there is no CPU inference fallback.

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


## B4.2.1 — Automatic F32 and BF16 dense projection validation

The GGUF reader now supports complete, bounds-checked payload reads for F32 and BF16 tensors. The dense loader decodes the native F32/BF16 checkpoint payload and supports an optional matching bias vector. On Turing GPUs (sm75), BF16 weights and bias are staged as FP16 for execution because the hardware has no native BF16 arithmetic; on BF16-capable GPUs, BF16 execution is retained. Run **LTX-2 Beta: Automatic F32 + BF16 Projection Test (B4.2.1)** and select only the GGUF checkpoint file in its single checkpoint dropdown. The node discovers the largest eligible F32 and BF16 rank-2 `.weight` tensors (up to 64 MiB each) automatically, preferring tensors with a matching valid `.bias`. It compares four deterministic CUDA token vectors against independently decoded CPU references. You do not select tensor names or provide additional model files. BF16 comparison uses a 2e-2 tolerance to account for native BF16 arithmetic. This remains two individual linear projections, not a transformer block.
