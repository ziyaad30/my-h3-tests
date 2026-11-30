"""Qwen3-VL/mmproj integration test for the MiniMax H3 Ref2VA path.

This node deliberately tests the user's llama-cpp-python multimodal route:
Qwen25VLChatHandler + Qwen3-VL GGUF + mmproj GGUF + image_url messages.

It returns the Qwen vision-language response as STRING. It is an API and
image-ingestion test, NOT H3 Ref2VA transformer conditioning; hidden-state
extraction and H3 modality tags are a separate implementation step.
"""

from __future__ import annotations

import base64
import gc
import io
import logging
import os
import threading

import torch
from PIL import Image

import folder_paths
import llama_cpp
from llama_cpp import Llama


log = logging.getLogger("MiniMax H3")
_VISION_LOCK = threading.RLock()

folder_paths.folder_names_and_paths["h3_qwen_vl_gguf"] = (
    folder_paths.get_folder_paths("clip"),
    {".gguf"},
)
folder_paths.folder_names_and_paths["h3_qwen_vl_mmproj"] = (
    folder_paths.get_folder_paths("clip_vision"),
    {".gguf"},
)


def _image_to_data_url(image_tensor, max_size=1024):
    image = image_tensor[..., :3].detach().to(device="cpu", dtype=torch.float32)
    image = image.clamp(0.0, 1.0)
    pixels = (image.numpy() * 255.0).round().astype("uint8")
    pil_image = Image.fromarray(pixels, mode="RGB")
    with pil_image:
        pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


class H3Ref2VAQwenVisionTest:
    @classmethod
    def INPUT_TYPES(cls):
        qwen_files = folder_paths.get_filename_list("h3_qwen_vl_gguf")
        mmproj_files = folder_paths.get_filename_list("h3_qwen_vl_mmproj")
        if not qwen_files:
            qwen_files = ["<put Qwen3-VL GGUF in models/clip>"]
        if not mmproj_files:
            mmproj_files = ["<put Qwen3-VL mmproj GGUF in models/clip_vision>"]
        return {
            "required": {
                "reference_images": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Describe the visible content of the reference image accurately.",
                }),
                "qwen_model": (qwen_files,),
                "mmproj": (mmproj_files,),
                "n_gpu_layers": ("INT", {"default": 25, "min": 0, "max": 100}),
                "max_tokens": ("INT", {"default": 256, "min": 1, "max": 2048}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("vision_test_output",)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Qwen3-VL Vision Test (llama.cpp)"

    @torch.inference_mode()
    def run(self, reference_images, prompt, qwen_model, mmproj, n_gpu_layers, max_tokens):
        if not isinstance(reference_images, torch.Tensor) or reference_images.ndim != 4:
            raise TypeError("reference_images must be a ComfyUI IMAGE batch [B,H,W,C].")
        count, height, width, channels = reference_images.shape
        if count < 1 or count > 9 or channels < 3:
            raise ValueError(
                f"Expected 1–9 RGB reference images; got shape {tuple(reference_images.shape)}."
            )
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if not bool(torch.isfinite(reference_images).all().item()):
            raise ValueError("Reference images contain NaN or Inf.")
        if qwen_model.startswith("<put ") or mmproj.startswith("<put "):
            raise RuntimeError(
                "Qwen3-VL files were not found. Put the Qwen model in models/clip "
                "and its mmproj in models/clip_vision, then refresh ComfyUI."
            )

        qwen_path = folder_paths.get_full_path("h3_qwen_vl_gguf", qwen_model)
        mmproj_path = folder_paths.get_full_path("h3_qwen_vl_mmproj", mmproj)
        if qwen_path is None or not os.path.isfile(qwen_path):
            raise FileNotFoundError(f"Could not resolve Qwen3-VL GGUF: {qwen_model}")
        if mmproj_path is None or not os.path.isfile(mmproj_path):
            raise FileNotFoundError(f"Could not resolve Qwen3-VL mmproj: {mmproj}")

        messages_content = []
        for index in range(count):
            messages_content.append({
                "type": "image_url",
                "image_url": {
                    "url": _image_to_data_url(reference_images[index], max_size=1024)
                },
            })
        messages_content.append({"type": "text", "text": prompt.strip()})
        messages = [{"role": "user", "content": messages_content}]

        handler_class = getattr(
            getattr(llama_cpp, "llama_chat_format", None),
            "Qwen25VLChatHandler",
            None,
        )
        if handler_class is None:
            raise RuntimeError(
                "This llama_cpp installation does not expose "
                "llama_cpp.llama_chat_format.Qwen25VLChatHandler."
            )

        with _VISION_LOCK:
            llm = None
            try:
                log.info(
                    "Starting Qwen3-VL mmproj test | images=%d | input=%dx%d | GPU layers=%d",
                    count, width, height, n_gpu_layers,
                )
                chat_handler = handler_class(clip_model_path=mmproj_path, verbose=False)
                llm = Llama(
                    model_path=qwen_path,
                    chat_handler=chat_handler,
                    n_gpu_layers=int(n_gpu_layers),
                    n_ctx=4096,
                    n_batch=512,
                    verbose=False,
                )
                response = llm.create_chat_completion(
                    messages=messages,
                    temperature=0.0,
                    top_p=0.9,
                    max_tokens=int(max_tokens),
                    repeat_penalty=1.05,
                )
                result = response["choices"][0]["message"]["content"]
                if not isinstance(result, str) or not result.strip():
                    raise RuntimeError("Qwen3-VL returned an empty vision response.")
                log.info("Qwen3-VL mmproj image test completed.")
                return (result.strip(),)
            finally:
                if llm is not None:
                    llm.close()
                    del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


class H3Ref2VAQwenVisionConditioning:
    """Encode H3 Ref2VA image references through ComfyUI's native H3 CLIP.

    Unlike H3Ref2VAQwenVisionTest, this consumes a ComfyUI CLIP object whose
    tokenizer/model implement the MiniMax H3 Qwen3-VL vision path. It returns
    the native H3 conditioning (including minimax_token_tags) and, when a VAE
    is connected, reference latent blocks in the native minimax_refs format.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "reference_images": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Describe the motion and action to generate using <Picture 1> as the visual reference.",
                }),
            },
            "optional": {
                "vae": ("VAE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "H3_REF2VA_REFS", "STRING")
    RETURN_NAMES = ("conditioning", "reference_blocks", "report")
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Qwen3-VL Vision Conditioning Encode"

    @torch.inference_mode()
    def encode(self, clip, reference_images, prompt, vae=None):
        if not callable(getattr(clip, "tokenize", None)):
            raise TypeError("The CLIP input does not expose ComfyUI tokenize().")
        if not callable(getattr(clip, "encode_from_tokens_scheduled", None)):
            raise TypeError(
                "The CLIP input does not expose encode_from_tokens_scheduled()."
            )
        if not isinstance(reference_images, torch.Tensor) or reference_images.ndim != 4:
            raise TypeError(
                "reference_images must be a ComfyUI IMAGE batch [B,H,W,C]."
            )

        count, height, width, channels = reference_images.shape
        if count < 1 or count > 9 or channels < 3:
            raise ValueError(
                f"Expected 1–9 RGB reference images; got shape {tuple(reference_images.shape)}."
            )
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if not bool(torch.isfinite(reference_images).all().item()):
            raise ValueError("Reference images contain NaN or Inf.")
        if vae is not None and (width % 32 or height % 32):
            raise ValueError(
                f"VAE reference dimensions must be multiples of 32; got {width}x{height}. "
                "Resize references before this node."
            )

        # ComfyUI's native MiniMaxH3Tokenizer inserts <Picture i> labels,
        # vision-start/end tokens and the expanded image embeddings.
        images = [reference_images[index:index + 1, :, :, :3] for index in range(count)]
        tokens = clip.tokenize(prompt.strip(), images=images)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if not isinstance(conditioning, list) or not conditioning:
            raise RuntimeError("The native H3 CLIP returned empty conditioning.")

        reference_blocks = []
        if vae is not None:
            for index, image in enumerate(images):
                latent = vae.encode(image)
                if not isinstance(latent, torch.Tensor):
                    raise TypeError(
                        f"VAE returned {type(latent).__name__} for reference {index + 1}, "
                        "expected a tensor."
                    )
                if latent.numel() == 0 or not bool(torch.isfinite(latent).all().item()):
                    raise FloatingPointError(
                        f"VAE reference latent {index + 1} is empty or non-finite."
                    )
                reference_blocks.append({
                    "kind": "image",
                    "latent_h": height // 16,
                    "latent_w": width // 16,
                    "latent": latent,
                })

            # Match the native MiniMaxH3ReferenceToVideo conditioning metadata.
            import node_helpers
            conditioning = node_helpers.conditioning_set_values(
                conditioning, {"minimax_refs": reference_blocks}
            )

        tensor = conditioning[0][0]
        metadata = conditioning[0][1] if len(conditioning[0]) > 1 else {}
        tags = metadata.get("minimax_token_tags") if isinstance(metadata, dict) else None
        lines = [
            "MINIMAX H3 REF2VA NATIVE QWEN3-VL CONDITIONING",
            "=" * 68,
            f"Reference images: {count}",
            f"Input image batch: {tuple(reference_images.shape)}",
            f"Prompt: {prompt.strip()}",
            f"Conditioning tensor shape: {tuple(tensor.shape)}",
            f"Conditioning dtype: {tensor.dtype}",
            f"Conditioning finite: {bool(torch.isfinite(tensor).all().item())}",
            f"Native modality tags present: {tags is not None}",
        ]
        if isinstance(tags, torch.Tensor):
            tag_values, tag_counts = torch.unique(tags, return_counts=True)
            lines.append(
                "Modality tag counts: "
                + ", ".join(
                    f"{int(tag)}={int(amount)}"
                    for tag, amount in zip(tag_values.tolist(), tag_counts.tolist())
                )
            )
        lines.append(f"VAE reference blocks: {len(reference_blocks)}")
        for index, block in enumerate(reference_blocks):
            lines.append(
                f"Reference {index + 1} latent: {tuple(block['latent'].shape)} "
                f"| grid={block['latent_h']}x{block['latent_w']}"
            )
        lines.extend([
            "",
            "This node uses the supplied ComfyUI CLIP implementation.",
            "For H3 Ref2VA, connect a native MiniMax H3 Qwen3-VL CLIP model.",
            "The llama.cpp chat-description test node is not a substitute.",
            "This node encodes conditioning and reference payloads; it does not run the H3 sampler.",
        ])
        report = "\\n".join(lines)
        log.info(
            "Native H3 Ref2VA Qwen3-VL conditioning encoded | images=%d | "
            "conditioning=%s | reference_latents=%d",
            count, tuple(tensor.shape), len(reference_blocks),
        )
        return (conditioning, reference_blocks, report)
