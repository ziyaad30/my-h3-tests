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

