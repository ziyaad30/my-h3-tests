# LTX-2 19B Distilled Beta

Clean ComfyUI custom-node package for ltx-2-19b-distilled-Q3_K_S.gguf.

## Current implementation

The first ComfyUI text path is now present:

1. **LTX-2 Beta: Gemma GGUF Loader** — loads the Gemma3 GGUF through the custom llama-cpp-python build, checks the native 49-state capture API, and validates the distilled connector checkpoint inventory.
2. **LTX-2 Beta: Gemma Prompt Features** — tokenizes one prompt with BOS, captures all 49 Gemma states, applies the verified 19B V1 per-layer normalization, and streams the BF16 aggregate projection in CUDA row chunks.

The prompt node outputs projected [1, tokens, 3840] features and a dedicated attention-mask socket. These are **pre-connector features**, not final video/audio conditioning. The separate 2-block video and audio connector forward pass is the next implementation stage.

## Runtime requirements

- ComfyUI Python environment with PyTorch CUDA and safetensors.
- Custom llama-cpp-python wheel containing llama_get_gemma3_layer_outputs. Set the loader's llama_wheel_path field to the extracted isolated package directory if it is not installed into the ComfyUI environment.
- Target Gemma3 GGUF and ltx-2-19b-embeddings_connector_distill_bf16.safetensors.

The aggregate matrix is streamed in configurable row chunks and is not fully copied to VRAM. CUDA is required; this implementation intentionally has no CPU fallback.

## Installation

Copy this ComfyUI-LTX2-BETA directory into ComfyUI/custom_nodes/, then restart ComfyUI. Enter the absolute paths to the Gemma GGUF and connector safetensors in the loader node.

## Validation status

The diagnostic branch has passed Test 052 (Gemma capture), Test 053 (aggregate projection), and Test 054 (connector tensor inventory), based on user-run logs. The new ComfyUI nodes have been committed but have **not yet been run inside the user's ComfyUI environment**. Do not treat the pre-connector output as a complete generation pipeline.

See BETA_PLAN.md for the production milestones.
