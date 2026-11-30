"""Qwen3-VL image-path smoke test for the MiniMax H3 Ref2VA work."""

import base64
import ctypes
from io import BytesIO
import logging
import os

import numpy as np
import torch
from PIL import Image

import folder_paths
import llama_cpp.llama_cpp as llama_binding


log = logging.getLogger("MiniMax H3")


def _inspect_multimodal_layer_output(llm):
    """Probe the same custom native output API used by the H3 text encoder.

    This only reports what the installed binding exposes for the live
    multimodal chat context. It does not assume the returned width/layer is
    the official H3-Encoder's 50th-layer representation.
    """
    native_fn = getattr(llama_binding, "llama_get_layer_output", None)
    if native_fn is None:
        return (
            "Custom llama_get_layer_output API: NOT AVAILABLE",
            "Multimodal hidden-state extraction: NOT TESTED",
        )

    try:
        ctx = llm._ctx.ctx
        token_count = ctypes.c_int32(0)
        embedding_width = ctypes.c_int32(0)
        pointer = native_fn(
            ctx,
            ctypes.byref(token_count),
            ctypes.byref(embedding_width),
        )
        if not pointer:
            return (
                "Custom llama_get_layer_output API: PRESENT",
                "Multimodal layer output: NULL",
            )
        if token_count.value <= 0 or embedding_width.value <= 0:
            return (
                "Custom llama_get_layer_output API: PRESENT",
                "Multimodal layer output: INVALID DIMENSIONS "
                f"({token_count.value}x{embedding_width.value})",
            )

        total = token_count.value * embedding_width.value
        raw = ctypes.cast(
            pointer,
            ctypes.POINTER(ctypes.c_float * total),
        ).contents
        values = np.ctypeslib.as_array(raw)
        finite = bool(np.isfinite(values).all())
        return (
            "Custom llama_get_layer_output API: PRESENT",
            f"Multimodal layer output: {token_count.value} tokens x "
            f"{embedding_width.value} features",
            f"Multimodal layer output finite: {'PASS' if finite else 'FAIL'}",
        )
    except Exception as exc:
        detail = " ".join(str(exc).split())
        if len(detail) > 240:
            detail = detail[:237] + "..."
        return (
            "Custom llama_get_layer_output API: PRESENT",
            f"Multimodal layer output probe: ERROR ({type(exc).__name__}: {detail})",
        )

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
    """Test Qwen3-VL image input and probe custom llama.cpp layer output.

    The native output probe is diagnostic only. It does not establish that
    the returned representation is H3's official 50th-layer encoder output.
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
            from llama_cpp import llama_chat_format
        except ImportError as exc:
            raise RuntimeError(
                "Could not import llama_cpp or llama_chat_format from the "
                "installed llama-cpp-python package."
            ) from exc

        # Prefer a native Qwen3-VL handler when the installed fork provides
        # one. Some builds expose Qwen25VLChatHandler instead; try it as a
        # runtime compatibility candidate, but do not assume it supports
        # Qwen3-VL until the actual image request succeeds.
        handler_class = None
        handler_name = None
        for candidate in ("Qwen3VLChatHandler", "Qwen25VLChatHandler"):
            candidate_class = getattr(llama_chat_format, candidate, None)
            if candidate_class is not None:
                handler_class = candidate_class
                handler_name = candidate
                break

        if handler_class is None:
            available = [
                name for name in dir(llama_chat_format)
                if "VL" in name and "ChatHandler" in name
            ]
            raise RuntimeError(
                "No Qwen-VL chat handler is exposed by the installed "
                "llama_cpp build. Checked Qwen3VLChatHandler and "
                "Qwen25VLChatHandler. Available VL handlers: "
                + (", ".join(available) if available else "none")
            )

        log.info(
            "Starting Qwen3-VL image smoke test with CPU model execution: %s",
            os.path.basename(model_path),
        )
        handler = handler_class(clip_model_path=mmproj_path, verbose=False)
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
            # Probe the live llama.cpp context before closing it. The H3
            # text-conditioning node uses this same custom native function.
            layer_output_report = _inspect_multimodal_layer_output(llm)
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
                f"Chat handler: {handler_name}",
                "Multimodal image request: PASS",
                *layer_output_report,
                "Language-model GPU layers: 0 (mmproj backend uses its configured default)",
                "Scope: Qwen3-VL-4B vision smoke test only.",
                "Handler compatibility: confirmed only if this image request returns successfully.",
                "H3 32B 50th-layer features and H3 ClipProj: NOT TESTED.",
            )
        )
        return (answer.strip(), report)
