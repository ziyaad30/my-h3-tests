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
from safetensors.torch import load_file


log = logging.getLogger("MiniMax H3")

def _load_ref2va_projection(path):
    """Load and validate the same H3 4B ClipProj-v3.1 tensors as FL2VA."""
    weights = load_file(path, device="cpu")
    required = ("W", "mean_in", "std_in", "mean_out", "std_out", "sink_out")
    missing = [key for key in required if key not in weights]
    if missing:
        raise RuntimeError(f"ClipProj is missing tensors: {missing}")

    matrix = weights["W"].float().contiguous()
    mean_in = weights["mean_in"].float().reshape(-1).contiguous()
    std_in = weights["std_in"].float().reshape(-1).contiguous()
    mean_out = weights["mean_out"].float().reshape(-1).contiguous()
    std_out = weights["std_out"].float().reshape(-1).contiguous()
    sink_out = weights["sink_out"].float().reshape(-1).contiguous()
    del weights

    if tuple(matrix.shape) != (2560, 5120):
        raise RuntimeError(f"Unexpected ClipProj W shape: {tuple(matrix.shape)}")
    if mean_in.numel() != 2560 or std_in.numel() != 2560:
        raise RuntimeError("Invalid ClipProj input statistics")
    if (mean_out.numel() != 5120 or std_out.numel() != 5120
            or sink_out.numel() != 5120):
        raise RuntimeError("Invalid ClipProj output statistics")
    if not bool(torch.all(std_in != 0).item()):
        raise RuntimeError("ClipProj std_in contains zero values")

    return matrix, mean_in, std_in, mean_out, std_out, sink_out


# Qwen3-VL-4B hidden width consumed by the existing H3 ClipProj-v3.1.
REF2VA_CLIPPROJ_INPUT_WIDTH = 2560


def _inspect_multimodal_layer_output(llm, include_values=False):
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
        result = {
            "available": True,
            "tokens": token_count.value,
            "width": embedding_width.value,
            "finite": bool(np.isfinite(values).all()),
        }
        if include_values:
            result["values"] = torch.from_numpy(
                values.reshape(token_count.value, embedding_width.value)
            )
        return result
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
    """Capture every native text/image chunk in prompt order."""

    def __init__(self, module, llm, prompt_chunks):
        self._module = module
        self._llm = llm
        self._prompt_chunks = prompt_chunks

    def __getattr__(self, name):
        return getattr(self._module, name)

    def mtmd_helper_eval_chunk_single(self, *args, **kwargs):
        result = self._module.mtmd_helper_eval_chunk_single(*args, **kwargs)
        if result == 0 and len(args) >= 3:
            chunk = args[2]
            chunk_type = self._module.mtmd_input_chunk_get_type(chunk)
            kind = (
                "image"
                if chunk_type == self._module.MTMD_INPUT_CHUNK_TYPE_IMAGE
                else "text"
            )
            chunk_tokens = self._module.mtmd_input_chunk_get_n_tokens(chunk)
            self._prompt_chunks.append({
                "kind": kind,
                "chunk_tokens": int(chunk_tokens),
                "snapshot": _inspect_multimodal_layer_output(
                    self._llm, include_values=True
                ),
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
    """Build and inspect a raw-prompt Ref2VA Qwen3-VL conditioning sequence.

    Reuses the existing 4B ClipProj used by FL2VA. The node returns projected
    prompt embeddings plus H3 VIDEO/TEXT modality tags; it does not run H3.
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
                "clip_projection": (
                    folder_paths.get_filename_list("clip_projections")
                    or ["<put mmh3-4b-ClipProj-v3.1.safetensors in models/clip_projections>"],
                ),
            }
        }

    RETURN_TYPES = (
        "STRING", "STRING", "H3_REF2VA_VISION_FEATURES", "H3_REF2VA_CONDITIONING"
    )
    RETURN_NAMES = (
        "vision_output", "report", "projected_image_features", "conditioning_sequence"
    )
    FUNCTION = "run_vision_test"
    CATEGORY = "MiniMax H3/Ref2VA/Test"
    TITLE = "Ref2VA Qwen3-VL Vision Test"

    @torch.inference_mode()
    def run_vision_test(
        self, image, qwen_model, mmproj_model, question, clip_projection
    ):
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
        if clip_projection.startswith("<put "):
            raise RuntimeError(
                "The H3 4B ClipProj file was not found. Place "
                "mmh3-4b-ClipProj-v3.1.safetensors in "
                "ComfyUI/models/clip_projections and refresh ComfyUI."
            )
        projection_path = folder_paths.get_full_path(
            "clip_projections", clip_projection
        )
        if projection_path is None:
            raise FileNotFoundError(
                f"Could not resolve ClipProj file: {clip_projection}"
            )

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
        # H3 uses raw prompt text, not the Qwen chat template. Keep the
        # vision delimiters explicit so their token positions can be tagged.
        handler.DEFAULT_SYSTEM_MESSAGE = None
        handler.CHAT_FORMAT = (
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "{% for content in message['content'] %}"
            "{% if content['type'] == 'image_url' %}"
            "<Picture 1>: <|vision_start|>{{ content['image_url']['url'] }}<|vision_end|>"
            "{% elif content['type'] == 'text' %}"
            "{{ content['text'] }}"
            "{% endif %}"
            "{% endfor %}"
            "{% endif %}"
            "{% endfor %}"
        )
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
        prompt_chunk_captures = []
        handler._mtmd_cpp = _LayerCaptureMTMDProxy(
            handler._mtmd_cpp, llm, prompt_chunk_captures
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
            # Preserve only chunks from the multimodal request. The following
            # text-only baseline must not be appended to its conditioning.
            image_prompt_chunks = list(prompt_chunk_captures)
            prompt_chunk_captures.clear()
            # A text-only baseline distinguishes ordinary prompt tokens from
            # additional multimodal image-token positions.
            _, text_capture = _capture_at_prefill(
                llm,
                [{
                    "role": "user",
                    "content": [{"type": "text", "text": question.strip()}],
                }],
                consume_stream=False,
            )
        finally:
            llm.close()

        prompt_chunk_captures = image_prompt_chunks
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
                "NOT IDENTIFIED in this whole-prefill snapshot; "
                "the separate per-image-chunk capture is reported below"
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

        image_chunk_captures = [
            chunk for chunk in prompt_chunk_captures if chunk["kind"] == "image"
        ]
        projected_image_features = None
        projection_report = (
            f"ClipProj: {os.path.basename(projection_path)}",
            "ClipProj projection: NOT RUN (no image-chunk hidden states captured)",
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
                raw_image_features = image_chunk_snapshot.get("values")
                if (
                    isinstance(raw_image_features, torch.Tensor)
                    and image_chunk_snapshot.get("finite") is True
                    and raw_image_features.ndim == 2
                    and raw_image_features.shape[1] == 2560
                ):
                    projection = _load_ref2va_projection(projection_path)
                    matrix, mean_in, std_in, mean_out, std_out, sink_out = projection
                    normalized = (raw_image_features.float() - mean_in) / std_in
                    projected_image_features = (
                        (normalized @ matrix) * std_out + mean_out
                    ).contiguous().cpu()
                    del projection, matrix, mean_in, std_in, mean_out, std_out, sink_out
                    if (
                        projected_image_features.shape
                        != (raw_image_features.shape[0], 5120)
                        or not bool(torch.isfinite(projected_image_features).all().item())
                    ):
                        raise RuntimeError(
                            "ClipProj produced invalid image features: "
                            f"{tuple(projected_image_features.shape)}"
                        )
                    projection_report = (
                        f"ClipProj: {os.path.basename(projection_path)}",
                        "ClipProj input: 2560 features (Qwen3-VL-4B)",
                        "ClipProj output: "
                        f"{tuple(projected_image_features.shape)}",
                        "ClipProj projection: PASS (same W/statistics as H3 FL2VA encoder)",
                        "sink_out: deliberately not applied to this isolated image chunk; "
                        "it belongs at the first position of the complete conditioning sequence.",
                    )
                else:
                    projection_report = (
                        f"ClipProj: {os.path.basename(projection_path)}",
                        "ClipProj projection: NOT RUN (image snapshot is not finite 2560-wide features)",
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
                if image_chunk_width == REF2VA_CLIPPROJ_INPUT_WIDTH
                else "MISMATCH"
            )
            width_line = (
                f"Captured native feature width vs ClipProj input width: "
                f"{image_chunk_width} vs {REF2VA_CLIPPROJ_INPUT_WIDTH} "
                f"({width_compatibility})"
            )
        else:
            width_line = (
                "Captured native feature width vs ClipProj input width: "
                f"UNAVAILABLE (ClipProj expects {REF2VA_CLIPPROJ_INPUT_WIDTH})"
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
                "Native feature layer identity and equivalence to the ClipProj calibration tap remain unverified.",
                "llama.cpp n_batch: 768 (raised above the observed 720-token image chunk)",
                "Language-model GPU layers: 0 (mmproj backend uses its configured default)",
                "Scope: raw H3 Ref2VA Qwen3-VL prompt encoding and ClipProj sequence assembly.",
                "Qwen-VL mmproj image path: confirmed by successful image request.",
                *projection_report,
                "Scope: raw Ref2VA Qwen sequence and modality tags are assembled.",
                "VAE reference rows and per-token tags are wired through H3 Ref2VA Conditioning and H3 Sampler.",
                "End-to-end Ref2VA generation has not yet been run.",
            )
        )
        if projected_image_features is None:
            raise RuntimeError(
                "Qwen3-VL image request succeeded, but no finite 2560-wide image-chunk "
                "feature tensor was available for ClipProj. See the diagnostic report: "
                + report
            )

        # Reconstruct the complete H3 prompt sequence from the ordered native
        # mtmd chunks. Refuse partial snapshots: a final-decode-only buffer
        # cannot safely be concatenated into conditioning.
        ref2va_conditioning = None
        sequence_lines = [
            "H3 Ref2VA prompt format: raw text (no chat/system template)",
            "Vision delimiters: <|vision_start|> and <|vision_end|>",
        ]
        chunk_states = []
        chunk_tags = []
        chunks_valid = bool(prompt_chunk_captures)
        for chunk_index, chunk in enumerate(prompt_chunk_captures):
            snapshot = chunk["snapshot"]
            values = snapshot.get("values")
            if (
                not isinstance(values, torch.Tensor)
                or snapshot.get("finite") is not True
                or values.ndim != 2
                or values.shape[1] != REF2VA_CLIPPROJ_INPUT_WIDTH
                or values.shape[0] != chunk["chunk_tokens"]
            ):
                chunks_valid = False
                sequence_lines.append(
                    f"Prompt chunk {chunk_index + 1} ({chunk['kind']}): "
                    f"NOT USABLE (input={chunk['chunk_tokens']}, "
                    f"snapshot={snapshot.get('tokens', 0)} x "
                    f"{snapshot.get('width', 0)})"
                )
                break
            chunk_states.append(values.float().contiguous())
            chunk_tags.append(torch.full(
                (values.shape[0],),
                0 if chunk["kind"] == "image" else 1,
                dtype=torch.long,
            ))
            sequence_lines.append(
                f"Prompt chunk {chunk_index + 1}: {chunk['kind']} "
                f"{values.shape[0]} tokens"
            )

        if chunks_valid and chunk_states:
            # The text chunks immediately around an image contain the
            # <|vision_start|>/<|vision_end|> boundary tokens. H3 marks the
            # complete vision block, including both boundary tokens, VIDEO=0.
            for index, chunk in enumerate(prompt_chunk_captures):
                if chunk["kind"] != "image":
                    continue
                if index > 0 and prompt_chunk_captures[index - 1]["kind"] == "text":
                    if chunk_tags[index - 1].numel():
                        chunk_tags[index - 1][-1] = 0
                if index + 1 < len(prompt_chunk_captures):
                    if prompt_chunk_captures[index + 1]["kind"] == "text":
                        if chunk_tags[index + 1].numel():
                            chunk_tags[index + 1][0] = 0

            raw_sequence = torch.cat(chunk_states, dim=0)
            token_tags = torch.cat(chunk_tags, dim=0)
            projection = _load_ref2va_projection(projection_path)
            matrix, mean_in, std_in, mean_out, std_out, sink_out = projection
            normalized = (raw_sequence - mean_in) / std_in
            sequence_embeddings = (
                (normalized @ matrix) * std_out + mean_out
            ).contiguous()
            sequence_embeddings[0, :] = sink_out
            del projection, matrix, mean_in, std_in, mean_out, std_out, sink_out
            if (
                sequence_embeddings.shape
                != (raw_sequence.shape[0], 5120)
                or token_tags.shape != (raw_sequence.shape[0],)
                or not bool(torch.isfinite(sequence_embeddings).all().item())
            ):
                raise RuntimeError("Assembled Ref2VA conditioning sequence is invalid.")
            ref2va_conditioning = {
                "embeddings": sequence_embeddings.cpu().contiguous(),
                "token_tags": token_tags.cpu().contiguous(),
                "format": "H3_REF2VA_QWEN3VL_RAW_PROMPT",
            }
            sequence_lines.extend((
                f"Ref2VA conditioning: PASS ({raw_sequence.shape[0]} tokens x 5120)",
                f"Modality tags: VIDEO=0 ({int((token_tags == 0).sum())}), "
                f"TEXT=1 ({int((token_tags == 1).sum())})",
                "ClipProj sink_out: applied to the first token of the complete sequence",
            ))
        else:
            sequence_lines.append(
                "Ref2VA conditioning: NOT ASSEMBLED (one or more chunk snapshots "
                "were missing, partial, non-finite, or not 2560-wide)"
            )

        report = report + "\n" + "\n".join(sequence_lines)
        if ref2va_conditioning is None:
            raise RuntimeError(
                "The image smoke test passed, but a complete ordered Ref2VA "
                "conditioning sequence could not be assembled. See report: " + report
            )
        return (
            answer.strip(),
            report,
            projected_image_features,
            ref2va_conditioning,
        )



class H3Ref2VAConditioning:
    """Combine Qwen vision/text embeddings with the matching H3 VAE reference latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning_sequence": ("H3_REF2VA_CONDITIONING",),
                "reference_latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "report")
    FUNCTION = "assemble"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Conditioning"

    @torch.inference_mode()
    def assemble(self, conditioning_sequence, reference_latent):
        if not isinstance(conditioning_sequence, dict):
            raise TypeError("Expected the Ref2VA conditioning sequence output.")
        if conditioning_sequence.get("format") != "H3_REF2VA_QWEN3VL_RAW_PROMPT":
            raise ValueError("Unsupported or missing Ref2VA conditioning sequence format.")

        embeddings = conditioning_sequence.get("embeddings")
        token_tags = conditioning_sequence.get("token_tags")
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
            raise TypeError("Ref2VA embeddings must be a [tokens, 5120] tensor.")
        if embeddings.shape[0] < 1 or embeddings.shape[1] != 5120:
            raise ValueError(
                f"Expected Ref2VA embeddings [tokens, 5120], got {tuple(embeddings.shape)}."
            )
        if not bool(torch.isfinite(embeddings).all().item()):
            raise ValueError("Ref2VA Qwen embeddings contain NaN or Inf.")

        token_tags = torch.as_tensor(token_tags, dtype=torch.long).detach().cpu().reshape(-1)
        if token_tags.numel() != embeddings.shape[0]:
            raise ValueError("Ref2VA token-tag count does not match embedding count.")
        if not bool(torch.all((token_tags == 0) | (token_tags == 1)).item()):
            raise ValueError("Ref2VA token tags must contain only VIDEO=0 or TEXT=1.")

        if not isinstance(reference_latent, dict) or "samples" not in reference_latent:
            raise TypeError("Expected a ComfyUI LATENT dictionary with a 'samples' tensor.")
        latent = reference_latent["samples"]
        if not isinstance(latent, torch.Tensor) or latent.ndim != 5:
            raise TypeError("Reference VAE latent must be a 5-D tensor [1, 24, 1, H, W].")
        if (
            latent.shape[0] != 1
            or latent.shape[1] != 24
            or latent.shape[2] != 1
            or latent.shape[-2] < 2
            or latent.shape[-1] < 2
            or latent.shape[-2] % 2
            or latent.shape[-1] % 2
        ):
            raise ValueError(
                f"Expected reference VAE latent [1, 24, 1, H, W], got {tuple(latent.shape)}."
            )
        if not bool(torch.isfinite(latent).all().item()):
            raise ValueError("Reference VAE latent contains NaN or Inf.")

        latent = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        embeddings = embeddings.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tags = token_tags.contiguous()
        metadata = {
            "pooled_output": None,
            "minimax_token_tags": tags,
            "minimax_refs": [{"kind": "image", "latent": latent}],
        }
        conditioning = [[embeddings.unsqueeze(0), metadata]]
        report = "\n".join((
            "H3 REF2VA CONDITIONING ASSEMBLY",
            f"Qwen sequence: {tuple(embeddings.shape)}",
            f"Modality tags: VIDEO=0 ({int((tags == 0).sum())}), TEXT=1 ({int((tags == 1).sum())})",
            f"Reference VAE latent: {tuple(latent.shape)}",
            "Reference latent rows: ready for H3 packed-layout projection",
            "H3 sampler: not executed by this node",
        ))
        return (conditioning, report)
