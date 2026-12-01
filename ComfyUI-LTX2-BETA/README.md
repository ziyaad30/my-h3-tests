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

## B3.0 — GGUF checkpoint manifest

The **Inspect LTX-2 GGUF Manifest** node reads the selected GGUF header and tensor directory only. It reports architecture metadata, tensor and quantization counts, detected transformer-block coverage, attention/FFN module presence, selected-block tensor names/shapes, and top-level conditioning/output tensor names. It does not read tensor payloads, allocate model weights, or run inference. The 48-block check is reported as PASS or REVIEW; the node does not invent missing tensor mappings.

Connect the node's STRING output to a text preview, or read the report in the node execution log. Use the target ltx-2-19b-distilled-Q3_K_S.gguf checkpoint.
