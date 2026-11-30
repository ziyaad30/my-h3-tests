"""Qwen3-VL image-path smoke test for the MiniMax H3 Ref2VA work."""

import base64
from io import BytesIO
import logging
import os

import numpy as np
import torch
from PIL import Image

import folder_paths


log = logging.getLogger("MiniMax H3")

# Keep these selectors separate from the existing FL2VA text encoder.
folder_paths.folder_names_and_paths["h3_ref2va_qwen_gguf"] = (
    folder_paths.get_folder_paths("clip"),
    {".gguf"},
)
folder_paths.folder_names_and_paths["h3_ref2va_mmproj_gguf"] = (
    folder_paths.get_folder_paths("clip_vision"),
    {".gguf"},
)


def _files(category, marker):
    values = [
        name for name in folder_paths.get_filename_list(category)
        if marker in os.path.basename(name).lower()
    ]
    return values or [f"<put {marker} GGUF in the matching models folder>"]


class H3Ref2VAQwenVisionTest:
    """Verify that the installed Qwen3-VL GGUF + mmproj can ingest an IMAGE.

    This is a multimodal smoke test only. It does not extract the H3-required
    50th-layer hidden states and does not claim H3-Encoder compatibility.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "qwen_model": (_files("h3_ref2va_qwen_gguf", "qwen3-vl"),),
                "mmproj_model": (_files("h3_ref2va_mmproj_gguf", "mmproj-qwen3vl"),),
                "question": (
                    "STRING",
                    {
                        "default": "Describe the visible contents of this image in one concise sentence.",
                        "multiline": True,
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("vision_output", "report")
    FUNCTION = "run_vision_test"
    CATEGORY = "MiniMax H3/Ref2VA/Test"
    TITLE = "Ref2VA Qwen3-VL Vision Test"

    @torch.inference_mode()
    def run_vision_test(self, image, qwen_model, mmproj_model, question):
        if qwen_model.startswith("<put ") or mmproj_model.startswith("<put "):
            raise RuntimeError(
                "Qwen3-VL GGUF or mmproj was not found. Place the language "
                "GGUF in models/clip and mmproj GGUF in models/clip_vision, "
                "then refresh ComfyUI."
            )
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] < 3:
            raise ValueError(
                "Expected ComfyUI IMAGE shape [batch, height, width, channels]."
            )
        if image.shape[0] < 1 or not bool(torch.isfinite(image).all().item()):
            raise ValueError("IMAGE must contain at least one finite image.")

        model_path = folder_paths.get_full_path("h3_ref2va_qwen_gguf", qwen_model)
        mmproj_path = folder_paths.get_full_path("h3_ref2va_mmproj_gguf", mmproj_model)
        if model_path is None:
            raise FileNotFoundError(f"Could not resolve Qwen3-VL GGUF: {qwen_model}")
        if mmproj_path is None:
            raise FileNotFoundError(f"Could not resolve Qwen3-VL mmproj: {mmproj_model}")
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # Use the first image in the IMAGE batch; encode through the normal
        # Qwen3-VL chat handler so the mmproj is actually exercised.
        pixels = image[0, :, :, :3].detach().float().cpu().numpy()
        pixels = np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
        data_uri = "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

        try:
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import Qwen3VLChatHandler
        except ImportError as exc:
            raise RuntimeError(
                "The installed llama_cpp build does not expose "
                "Qwen3VLChatHandler. The Qwen3-VL multimodal API is required."
            ) from exc

        log.info(
            "Starting Qwen3-VL image smoke test with CPU model execution: %s",
            os.path.basename(model_path),
        )
        handler = Qwen3VLChatHandler(clip_model_path=mmproj_path)
        llm = Llama(
            model_path=model_path,
            chat_handler=handler,
            n_ctx=4096,
            n_batch=512,
            n_gpu_layers=0,
            verbose=False,
        )
        try:
            result = llm.create_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": data_uri},
                            },
                            {"type": "text", "text": question.strip()},
                        ],
                    }
                ],
                max_tokens=96,
                temperature=0.0,
            )
        finally:
            llm.close()

        answer = result["choices"][0]["message"].get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Qwen3-VL returned no text for the image.")

        report = "\n".join(
            (
                "H3 REF2VA QWEN3-VL IMAGE TEST",
                f"Image: {int(image.shape[1])}x{int(image.shape[2])}",
                f"Language model: {os.path.basename(model_path)}",
                f"Vision projector: {os.path.basename(mmproj_path)}",
                "Multimodal image request: PASS",
                "Language-model GPU layers: 0 (mmproj backend uses its configured default)",
                "Scope: Qwen3-VL-4B vision smoke test only.",
                "H3 32B 50th-layer features and H3 ClipProj: NOT TESTED.",
            )
        )
        return (answer.strip(), report)
