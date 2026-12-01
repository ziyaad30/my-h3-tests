# LTX-2 19B Distilled Beta

Clean ComfyUI custom-node package for ltx-2-19b-distilled-Q3_K_S.gguf.

## Current implementation

1. **Gemma GGUF Loader** loads Gemma3 through the custom llama-cpp-python build and validates the distilled checkpoint inventory.
2. **Gemma Prompt Features** captures all 49 Gemma states, applies the verified 19B V1 normalization, and streams the BF16 aggregate projection in CUDA row chunks.
3. **AV Text Connectors** uses ComfyUI's official 2-block Embeddings1DConnector implementation. It strictly validates each modality's 29 tensor names, shapes and BF16 dtype, then runs video and audio sequentially and returns separate BF16 contexts and a binary attention mask.

The connector stage uses ComfyUI's own attention, FFN, RMSNorm, RoPE and learned-register implementation. Only one modality connector is placed on CUDA at a time. CUDA is required; there is no CPU inference fallback.

## Workflow

Connect Gemma GGUF Loader to both Gemma Prompt Features and AV Text Connectors. Connect projected_features and attention_mask from Gemma Prompt Features to the matching AV Text Connectors inputs. The loader output also connects to AV Text Connectors.

The AV connector returns independent video and audio contexts. These are text-conditioning outputs, not a complete LTX-2 generation pipeline.

## Runtime requirements

- ComfyUI Python environment with PyTorch CUDA and safetensors.
- ComfyUI build exposing comfy.ldm.lightricks.embeddings_connector.Embeddings1DConnector.
- Custom llama-cpp-python wheel containing llama_get_gemma3_layer_outputs. Set llama_wheel_path to the extracted isolated package directory if it is not installed into the ComfyUI environment.
- Target Gemma3 GGUF and ltx-2-19b-embeddings_connector_distill_bf16.safetensors.

## Installation

Copy this ComfyUI-LTX2-BETA directory into ComfyUI/custom_nodes/, then restart ComfyUI. Enter the absolute paths to the Gemma GGUF and connector safetensors in the loader node.

## Validation status

Tests 052, 053 and 054 passed according to user-run diagnostic logs. The B0 ComfyUI loader and prompt-feature nodes passed a user-run smoke test. B1 is implemented against the official ComfyUI connector class, but still requires a user-run real-checkpoint forward pass and output-shape/finite validation. These nodes are not a complete generation pipeline.

See BETA_PLAN.md for the production milestones.
