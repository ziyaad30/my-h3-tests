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

# Official Ref2VA Qwen3-VL vision_config.out_hidden_size.
REF2VA_QWEN3_VL_FEATURE_WIDTH = 5120


def _inspect_multimodal_layer_output(llm):
    """Copy the native layer buffer while the prompt-prefill output is live."""
    native_fn = getattr(llama_binding, "llama_get_layer_output", None)
    if native_fn is None:
        return {"available": False}

    try:
        token_count = ctypes.c_int32(0)
        embedding_width = ctypes.c_int32(0)
        pointer = native_fn(
            llm._ctx.ctx,
            ctypes.byref(token_count),
            ctypes.byref(embedding_width),
        )
        if not pointer or token_count.value <= 0 or embedding_width.value <= 0:
            return {
                "available": True,
                "tokens": max(0, token_count.value),
                "width": max(0, embedding_width.value),
                "finite": None,
            }

        total = token_count.value * embedding_width.value
        raw = ctypes.cast(
            pointer,
            ctypes.POINTER(ctypes.c_float * total),
        ).contents
        values = np.ctypeslib.as_array(raw).copy()
        return {
            "available": True,
            "tokens": token_count.value,
            "width": embedding_width.value,
            "finite": bool(np.isfinite(values).all()),
        }
    except Exception as exc:
        detail = " ".join(str(exc).split())
        if len(detail) > 180:
            detail = detail[:177] + "..."
        return {"available": True, "error": f"{type(exc).__name__}: {detail}"}


def _capture_at_prefill(llm, messages, consume_stream):
    """Snapshot the native layer buffer before advancing the generation stream.

    Qwen25VLChatHandler evaluates the text/image prompt chunks synchronously
    before returning the completion iterator. Advancing that iterator performs
    the first generation decode, which replaces the native layer-output buffer.
    """
    stream = llm.create_chat_completion(
        messages=messages,
        max_tokens=96 if consume_stream else 1,
        temperature=0.0,
        stream=True,
    )
    try:
        # The Qwen-VL handler has completed prompt prefill by this point.
        # Do not call next(stream) first: that advances generation and changes
        # the native layer-output buffer.
        capture = _inspect_multimodal_layer_output(llm)
        first = next(stream)
        parts = []
        chunks = (first,)
        for chunk in chunks:
            choices = chunk.get("choices") or []
            if choices:
                content = choices[0].get("delta", {}).get("content")
                if isinstance(content, str):
                    parts.append(content)

        if consume_stream:
            for chunk in stream:
                choices = chunk.get("choices") or []
                if choices:
                    content = choices[0].get("delta", {}).get("content")
                    if isinstance(content, str):
                        parts.append(content)
        return "".join(parts), capture
    finally:
        if not consume_stream:
            stream.close()



class _LayerCaptureMTMDProxy:
    """Capture the native layer buffer immediately after each image chunk eval.

    The proxy is local to this handler instance; it avoids monkeypatching the
    shared mtmd_cpp module used by other ComfyUI executions.
    """

    def __init__(self, module, llm, image_captures):
        self._module = module
        self._llm = llm
        self._image_captures = image_captures

    def __getattr__(self, name):
        return getattr(self._module, name)

    def mtmd_helper_eval_chunk_single(self, *args, **kwargs):
        result = self._module.mtmd_helper_eval_chunk_single(*args, **kwargs)
        if result == 0 and len(args) >= 3:
            chunk = args[2]
            chunk_type = self._module.mtmd_input_chunk_get_type(chunk)
            if chunk_type == self._module.MTMD_INPUT_CHUNK_TYPE_IMAGE:
                chunk_tokens = self._module.mtmd_input_chunk_get_n_tokens(chunk)
                self._image_captures.append({
                    "chunk_tokens": int(chunk_tokens),
                    "snapshot": _inspect_multimodal_layer_output(self._llm),
                })
        return result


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
    """Test Qwen3-VL image input and inspect prompt-prefill layer output.

    The custom native API does not expose its layer index. A text-only
    baseline is used to detect additional multimodal token positions; this
    remains a smoke test, not proof of H3-32B encoder compatibility.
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
            # Keep the full 720-token image chunk within one native decode.
            # The previous 512 setting produced a 208-token final-batch snapshot.
            n_batch=768,
            n_gpu_layers=0,
            verbose=False,
        )
        image_chunk_captures = []
        handler._mtmd_cpp = _LayerCaptureMTMDProxy(
            handler._mtmd_cpp, llm, image_chunk_captures
        )
        try:
            image_messages = [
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
            ]
            # Capture synchronously at the first streamed token: prompt
            # prefill has completed, but generation has not advanced the
            # native layer-output buffer to a generated token.
            answer, image_capture = _capture_at_prefill(
                llm, image_messages, consume_stream=True
            )
            # A text-only baseline distinguishes ordinary prompt tokens from
            # additional multimodal image-token positions.
            _, text_capture = _capture_at_prefill(
                llm,
                [{"role": "user", "content": question.strip()}],
                consume_stream=False,
            )
        finally:
            llm.close()

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Qwen3-VL returned no text for the image.")

        if not image_capture.get("available"):
            capture_lines = (
                "Custom llama_get_layer_output API: NOT AVAILABLE",
                "Prefill capture: NOT TESTED",
                "Layer index: NOT EXPOSED",
                "Image patch tokens: NOT VERIFIED",
            )
        elif image_capture.get("error"):
            capture_lines = (
                "Custom llama_get_layer_output API: PRESENT",
                f"Prefill capture: ERROR ({image_capture['error']})",
                "Layer index: NOT EXPOSED",
                "Image patch tokens: NOT VERIFIED",
            )
        else:
            image_tokens = image_capture.get("tokens", 0)
            width = image_capture.get("width", 0)
            finite = image_capture.get("finite") is True
            baseline_tokens = text_capture.get("tokens", 0)
            baseline_width = text_capture.get("width", 0)
            baseline_finite = text_capture.get("finite") is True
            patch_status = (
                "NOT DIRECTLY IDENTIFIED by this native API; "
                "the snapshot is not a per-image-chunk capture"
            )
            capture_lines = (
                "Custom llama_get_layer_output API: PRESENT",
                f"Last prompt decode snapshot: {image_tokens} tokens x {width} features",
                f"Prompt snapshot finite: {'PASS' if finite else 'FAIL'}",
                f"Text-only last decode snapshot: {baseline_tokens} tokens x {baseline_width} features",
                f"Text-only snapshot finite: {'PASS' if baseline_finite else 'FAIL'}",
                "Layer index: NOT EXPOSED by this native API",
                f"Image patch tokens: {patch_status}",
                "Capture scope: latest native decode only; earlier prompt chunks may not be retained.",
            )

        if image_chunk_captures:
            last_image_chunk = image_chunk_captures[-1]
            image_chunk_snapshot = last_image_chunk["snapshot"]
            if image_chunk_snapshot.get("error"):
                image_chunk_lines = (
                    f"Image chunks captured: {len(image_chunk_captures)}",
                    f"Last image chunk input tokens: {last_image_chunk['chunk_tokens']}",
                    f"Image-chunk layer snapshot: ERROR ({image_chunk_snapshot['error']})",
                )
            else:
                image_chunk_lines = (
                    f"Image chunks captured: {len(image_chunk_captures)}",
                    f"Last image chunk input tokens: {last_image_chunk['chunk_tokens']}",
                    "Last image chunk native snapshot: "
                    f"{image_chunk_snapshot.get('tokens', 0)} tokens x "
                    f"{image_chunk_snapshot.get('width', 0)} features",
                    "Last image chunk snapshot finite: "
                    f"{'PASS' if image_chunk_snapshot.get('finite') is True else 'FAIL/UNAVAILABLE'}",
                    "Image-chunk scope: snapshot taken immediately after the image helper returns; "
                    "if the helper uses multiple native decodes, this is only its final decode.",
                )
        else:
            image_chunk_lines = (
                "Image chunks captured: 0",
                "Image-chunk native snapshot: NOT CAPTURED",
            )

        image_chunk_width = 0
        if image_chunk_captures:
            image_chunk_width = int(
                image_chunk_captures[-1]["snapshot"].get("width", 0) or 0
            )
        if image_chunk_width:
            width_compatibility = (
                "MATCH"
                if image_chunk_width == REF2VA_QWEN3_VL_FEATURE_WIDTH
                else "MISMATCH"
            )
            width_line = (
                f"Captured native feature width vs Ref2VA encoder width: "
                f"{image_chunk_width} vs {REF2VA_QWEN3_VL_FEATURE_WIDTH} "
                f"({width_compatibility})"
            )
        else:
            width_line = (
                "Captured native feature width vs Ref2VA encoder width: "
                f"UNAVAILABLE (Ref2VA expects {REF2VA_QWEN3_VL_FEATURE_WIDTH})"
            )

        report = "\n".join(
            (
                "H3 REF2VA QWEN3-VL IMAGE TEST",
                f"Image: {int(image.shape[1])}x{int(image.shape[2])}",
                f"Language model: {os.path.basename(model_path)}",
                f"Vision projector: {os.path.basename(mmproj_path)}",
                f"Chat handler: {handler_name}",
                "Multimodal image request: PASS",
                *capture_lines,
                *image_chunk_lines,
                width_line,
                "Ref2VA feature-width check only; layer identity and feature semantics are still unverified.",
                "llama.cpp n_batch: 768 (raised above the observed 720-token image chunk)",
                "Language-model GPU layers: 0 (mmproj backend uses its configured default)",
                "Scope: Qwen3-VL-4B vision smoke test only.",
                "Handler compatibility: confirmed only if this image request returns successfully.",
                "H3 32B 50th-layer features and H3 ClipProj: NOT TESTED.",
            )
        )
        return (answer.strip(), report)
