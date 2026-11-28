# MiniMax H3 — ComfyUI experiments

An experimental ComfyUI implementation for running MiniMax H3 FL2VA (joint video-and-audio) generation with a streamed GGUF transformer runtime.

This repository is an actively developed test project, not a polished or officially supported release. Features and node interfaces may change.

## Current status

The FL2VA path has been run successfully on a low-memory NVIDIA GTX 1650 with 4 GB VRAM. The tested setup uses a Q3_K-quantized H3 transformer checkpoint and streams transformer weights from a memory-mapped GGUF file rather than loading the complete transformer into VRAM.

A successful run produced **both video and audio latents** in one joint denoising pass. The generated speech was reported to have prosody and emotional delivery that aligned well with the dialogue, and the resulting video quality was reported as very good.

### Recorded low-VRAM run

One completed run reported:

| Setting | Recorded value |
| --- | --- |
| GPU | NVIDIA GTX 1650, 4 GB VRAM |
| System RAM | 16 GB |
| Transformer quantization | Q3_K |
| Sampler | `res_multistep` |
| Denoising evaluations | 4 |
| Transformer blocks | 50 |
| Total block executions | 200 |
| Video latent shape | `(1, 24, 7, 22, 38)` |
| Audio latent shape | `(1, 32, 2, 37)` |
| Video shift | `12.0` |
| Audio shift | `3.0` |
| Elapsed prompt time | **20 min 26 sec** |

This is an individual test result, not a performance guarantee or a standardized benchmark. Generation time depends on resolution, duration, sampler settings, checkpoint quantization, hardware, and the rest of the workflow.

A separate 2-second, 608×352 test was also reported working on the same 4 GB GPU. Longer or higher-resolution settings have not been established as supported by this benchmark.

## Implementation overview

The custom-node implementation is in [`ComfyUI-H3/`](ComfyUI-H3/).

The current `nodes.py` registers these ten nodes:

| Node | Purpose |
| --- | --- |
| H3 Conditioning | H3 text conditioning |
| H3 Model Loader | Loads the H3 transformer GGUF runtime |
| H3 Sampler (BETA) | Resolution/multistep sampler |
| H3 Sampler (FL2VA Beta) | Experimental joint audio/video FL2VA sampler |
| H3 LoRA Loader | H3 LoRA loading |
| H3 VAE Decode (Tiled) | Native H3 tiled decode with PyTorch SDPA attention in place of the incompatible SageAttention path |
| Native VAE Encode - H3 | Standard ComfyUI VAE encode path |
| H3 LightVAE Encoder Loader | Loads the H3 LightVAE-Lite encoder |
| MiniMax H3 Size | H3 size helper |
| H3 Seconds to Frames | Duration/frame helper |

The FL2VA sampler uses a streamed transformer engine with 50 transformer blocks. Video and audio are denoised jointly and returned as separate latent outputs.

The tiled decoder preserves ComfyUI's native tiled-decode entry point and temporarily replaces the H3 decoder attention implementation with PyTorch scaled-dot-product attention for that decode call.

## Model files

- The transformer loader searches ComfyUI's `models/diffusion_models` directory for an H3 **GGUF** checkpoint.
- The LightVAE-Lite encoder node expects `lightvae-lite-h3-encoder.safetensors` in the H3 VAE model directory or a ComfyUI VAE folder.
- The FL2VA beta sampler currently imports implementation code from `ComfyUI-H3/lightvae_h3_standalone/lightvae/`. Keep that source directory in place while using this sampler.

Model weights are not included in this repository. Obtain model files from their respective authorized sources and check that each checkpoint matches the loader and architecture expected by the node.

## Important limitations

- FL2VA sampling is experimental and is exposed as a beta node.
- The GTX 1650 result above demonstrates one working configuration; it does not establish that every duration, resolution, quantization, or workflow will fit in 4 GB VRAM.
- LoRA compatibility is still being worked on. Do not assume every H3 LoRA format or checkpoint is supported yet.
- The standalone LightVAE source directory is still a runtime dependency of the current FL2VA beta sampler. It must not be removed until that dependency is replaced or removed and the workflow is retested.
- This repository records working experiments. It does not claim official MiniMax or ComfyUI support.

## Development notes

The project prioritizes low-VRAM execution, streamed GGUF weight access, and preserving both audio and video paths. Changes should be checked against the actual H3 checkpoint structure and current ComfyUI implementation rather than assuming compatibility with similarly named model architectures.
