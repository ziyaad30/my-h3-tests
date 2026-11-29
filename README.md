# MiniMax H3 — ComfyUI experiments

An experimental ComfyUI implementation for MiniMax H3 FL2VA (joint video-and-audio) generation. The transformer runtime streams quantized weights from a memory-mapped GGUF checkpoint and stages the active computation on the GPU.

This is an actively developed test project, not an official or polished release. Node interfaces and implementation details may change.

## Current implementation

The active implementation is contained in [`ComfyUI-H3/`](ComfyUI-H3/). The FL2VA path has completed joint audio/video generation on an NVIDIA GTX 1650 with 4 GB VRAM using a Q3_K GGUF transformer checkpoint.

The runtime keeps the transformer checkpoint memory-mapped rather than loading the complete model into VRAM. It executes the 50 transformer blocks in a streamed manner and returns separate video and audio latents.

### Recorded low-VRAM run

One earlier completed run reported:

| Setting | Recorded value |
| --- | --- |
| GPU | NVIDIA GTX 1650, 4 GB VRAM |
| System RAM | 16 GB |
| Transformer quantization | Q3_K |
| Sampler | RES Multistep |
| Denoising evaluations | 4 |
| Transformer blocks | 50 |
| Total block executions | 200 |
| Video latent shape | `(1, 24, 7, 22, 38)` |
| Audio latent shape | `(1, 32, 2, 37)` |
| Video shift | `12.0` |
| Audio shift | `3.0` |
| Elapsed prompt time | **20 min 26 sec** |

This is an individual historical test, not a standardized benchmark or performance guarantee. Runtime depends on resolution, duration, frame rate, sampler settings, checkpoint, hardware, and workflow configuration.

## Registered ComfyUI nodes

The current `nodes.py` registers these nodes:

| Display name | Purpose |
| --- | --- |
| H3 Conditioning | H3 text conditioning |
| H3 Model Loader | Loads the streamed H3 GGUF runtime |
| H3 Model Loader_prototype | Prototype H3 model loader used by the prototype sampler |
| H3 LoRA Loader | H3 LoRA loading |
| H3 LoRA Loader_prototype | Prototype LoRA loader |
| H3 LoRA Stack | LoRA stacking |
| H3 Sampler_prototype | Prototype joint audio/video RES Multistep sampler; accepts native VAE endpoint latents |
| H3 Sampler (BETA) | RES Multistep sampler for the H3 Model Loader path; accepts native VAE endpoint latents |
| H3 VAE Decode (Tiled) | Tiled H3 video VAE decode |
| Native VAE Encode - H3 | Uses ComfyUI's normal VAE encode API for H3 endpoint frames |
| MiniMax H3 Size | H3 size helper |
| H3 Seconds to Frames | Duration/frame helper |

The prototype and non-prototype model-loader/sampler paths are separate. Connect each sampler to the model-loader output it expects; the prototype sampler requires the prototype model patcher.

## Transformer attention

The package includes an optional fused Triton attention implementation in `h3_triton_attention.py`. In this experiment branch, `ComfyUI-H3/__init__.py` enables it by default with `H3_TRITON_ATTENTION=1`, unless the environment variable is already set.

The transformer attention dispatch logs when the Triton path is reached. The original streamed PyTorch attention implementation remains available as the fallback. Triton must be installed in the ComfyUI Python environment for the fused path.

## Model files

- Place the H3 transformer **GGUF** checkpoint in ComfyUI's `models/diffusion_models` directory. The H3 Model Loader searches that directory for `.gguf` files.
- The H3 VAE is supplied through ComfyUI's normal `VAE` input. The native encode node calls the standard VAE `encode()` API, and the tiled decode node uses the supplied VAE.
- Model weights are not included in this repository. Obtain checkpoints from their authorized sources and ensure they match the expected H3 architecture.

**No LightVAE-Lite encoder checkpoint or standalone LightVAE encoder source directory is required by the currently registered workflow.** The active native endpoint-encode node uses ComfyUI's supplied H3 VAE instead.

## Important limitations

- FL2VA sampling and the fused Triton attention path are experimental.
- The GTX 1650 result demonstrates a working configuration, not that every resolution, duration, checkpoint, or workflow will fit in 4 GB VRAM.
- LoRA support is still under development; do not assume every H3 LoRA format or target is supported.
- The repository is an experimental implementation and does not claim official MiniMax or ComfyUI support.

## Development notes

Keep changes within `ComfyUI-H3/` unless repository-level documentation is being updated. Preserve the joint audio and video data paths, streamed low-VRAM execution, native H3 VAE encode/decode workflow, and the working PyTorch attention fallback. Verify dependencies against the current source and node registrations before removing or adding components.
