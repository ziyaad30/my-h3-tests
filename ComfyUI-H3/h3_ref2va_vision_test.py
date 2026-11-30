"""Qwen3-VL image-path smoke test for the MiniMax H3 Ref2VA work."""

import base64
import ctypes
import gc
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
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        if clip_projection.startswith("<put "):
            raise RuntimeError(
                "The H3 4B ClipProj file was not found. Place "
                "mmh3-4b-ClipProj-v3.1.safetensors in "
                "ComfyUI/models/clip_projections and refresh ComfyUI."
            )

        model_path = folder_paths.get_full_path("h3_ref2va_qwen_gguf", qwen_model)
        mmproj_path = folder_paths.get_full_path("h3_ref2va_mmproj_gguf", mmproj_model)
        projection_path = folder_paths.get_full_path("clip_projections", clip_projection)
        if model_path is None:
            raise FileNotFoundError(f"Could not resolve Qwen3-VL GGUF: {qwen_model}")
        if mmproj_path is None:
            raise FileNotFoundError(f"Could not resolve Qwen3-VL mmproj: {mmproj_model}")
        if projection_path is None:
            raise FileNotFoundError(f"Could not resolve ClipProj file: {clip_projection}")

        pixels = image[0, :, :, :3].detach().float().cpu().numpy()
        pixels = np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

        try:
            from llama_cpp import Llama, llama_chat_format, llama_cpp as llama_binding_local, mtmd_cpp
        except ImportError as exc:
            raise RuntimeError(
                "The installed custom llama-cpp-python package does not expose "
                "Llama, llama_chat_format, llama_cpp, and mtmd_cpp."
            ) from exc

        required_mtmd_api = (
            "mtmd_input_text",
            "mtmd_input_chunks_init",
            "mtmd_input_chunks_free",
            "mtmd_input_chunks_size",
            "mtmd_input_chunks_get",
            "mtmd_input_chunk_get_type",
            "mtmd_input_chunk_get_tokens_text",
            "mtmd_input_chunk_get_n_tokens",
            "mtmd_tokenize",
            "mtmd_helper_eval_chunk_single",
            "mtmd_helper_bitmap_init_from_buf",
            "mtmd_bitmap_free",
            "mtmd_bitmap_p_ctypes",
        )
        missing_api = [name for name in required_mtmd_api if not hasattr(mtmd_cpp, name)]
        if missing_api:
            raise RuntimeError(
                "The installed custom llama-cpp-python mtmd binding is missing "
                "required APIs: " + ", ".join(missing_api)
            )
        if getattr(llama_binding_local, "llama_get_layer_output", None) is None:
            raise RuntimeError(
                "The installed custom llama.cpp binding does not expose "
                "llama_get_layer_output; Qwen block-24 hidden-state capture "
                "cannot run."
            )

        handler_class = getattr(llama_chat_format, "Qwen25VLChatHandler", None)
        if handler_class is None:
            raise RuntimeError(
                "The installed custom llama-cpp-python package does not expose "
                "Qwen25VLChatHandler."
            )

        class CPUQwen25VLChatHandler(handler_class):
            """Keep MTMD vision execution on CPU, matching the CPU Llama context."""

            def _init_mtmd_context(self, llama_model):
                if self.mtmd_ctx is not None:
                    return

                ctx_params = self._mtmd_cpp.mtmd_context_params_default()
                ctx_params.use_gpu = False
                ctx_params.print_timings = self.verbose
                ctx_params.n_threads = llama_model.n_threads
                ctx_params.flash_attn_type = (
                    llama_binding_local.LLAMA_FLASH_ATTN_TYPE_ENABLED
                    if (
                        llama_model.context_params.flash_attn_type
                        == llama_binding_local.LLAMA_FLASH_ATTN_TYPE_ENABLED
                    )
                    else llama_binding_local.LLAMA_FLASH_ATTN_TYPE_DISABLED
                )

                self.mtmd_ctx = self._mtmd_cpp.mtmd_init_from_file(
                    self.clip_model_path.encode(), llama_model.model, ctx_params
                )
                if self.mtmd_ctx is None:
                    raise RuntimeError(
                        f"Failed to load CPU MTMD context from: {self.clip_model_path}"
                    )
                if not self._mtmd_cpp.mtmd_support_vision(self.mtmd_ctx):
                    self._mtmd_cpp.mtmd_free(self.mtmd_ctx)
                    self.mtmd_ctx = None
                    raise RuntimeError("The CPU MTMD context does not support vision.")

                def mtmd_free():
                    if self.mtmd_ctx is not None:
                        self._mtmd_cpp.mtmd_free(self.mtmd_ctx)
                        self.mtmd_ctx = None

                self._exit_stack.callback(mtmd_free)

        log.info(
            "Starting Qwen3-VL Ref2VA chunk capture with CPU Llama and CPU MTMD execution: %s",
            os.path.basename(model_path),
        )
        handler = CPUQwen25VLChatHandler(clip_model_path=mmproj_path, verbose=False)
        handler.DEFAULT_SYSTEM_MESSAGE = None
        llm = Llama(
            model_path=model_path,
            chat_handler=handler,
            n_ctx=4096,
            n_batch=768,
            n_gpu_layers=0,
            verbose=False,
        )

        chunk_states = []
        chunk_kinds = []
        chunk_reports = []
        image_feature_parts = []
        bitmap = None
        chunks = None
        try:
            handler._init_mtmd_context(llm)
            if handler.mtmd_ctx is None:
                raise RuntimeError("Qwen-VL handler did not initialize its MTMD context.")
            bitmap = handler._create_bitmap_from_bytes(image_bytes)

            media_marker = mtmd_cpp.mtmd_default_marker().decode("utf-8")
            prompt_text = (
                "<Picture 1>: <|vision_start|>"
                + media_marker
                + "<|vision_end|>"
                + question.strip()
            )
            input_text = mtmd_cpp.mtmd_input_text()
            input_text.text = prompt_text.encode("utf-8")
            input_text.add_special = True
            input_text.parse_special = True

            chunks = mtmd_cpp.mtmd_input_chunks_init()
            if chunks is None:
                raise RuntimeError("mtmd_input_chunks_init returned NULL.")
            bitmap_array = (mtmd_cpp.mtmd_bitmap_p_ctypes * 1)(bitmap)
            tokenize_result = mtmd_cpp.mtmd_tokenize(
                handler.mtmd_ctx,
                chunks,
                ctypes.byref(input_text),
                bitmap_array,
                1,
            )
            if tokenize_result != 0:
                raise RuntimeError(
                    f"mtmd_tokenize failed with error code {tokenize_result}."
                )

            llm.reset()
            llm._ctx.kv_cache_clear()
            llm.n_tokens = 0
            n_chunks = int(mtmd_cpp.mtmd_input_chunks_size(chunks))
            if n_chunks < 3:
                raise RuntimeError(
                    "MTMD did not split the raw Ref2VA prompt into text/image/text "
                    f"chunks; it returned {n_chunks} chunk(s)."
                )

            for chunk_index in range(n_chunks):
                chunk = mtmd_cpp.mtmd_input_chunks_get(chunks, chunk_index)
                if chunk is None:
                    raise RuntimeError(
                        f"MTMD returned a null prompt chunk at index {chunk_index}."
                    )
                chunk_type = int(mtmd_cpp.mtmd_input_chunk_get_type(chunk))

                if chunk_type == mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_TEXT:
                    token_count = ctypes.c_size_t(0)
                    tokens_ptr = mtmd_cpp.mtmd_input_chunk_get_tokens_text(
                        chunk, ctypes.byref(token_count)
                    )
                    count = int(token_count.value)
                    if not tokens_ptr or count < 1:
                        raise RuntimeError(
                            f"Text prompt chunk {chunk_index + 1} contains no tokens."
                        )
                    tokens = [int(tokens_ptr[i]) for i in range(count)]
                    if llm.n_tokens + count > llm.n_ctx():
                        raise RuntimeError(
                            f"Ref2VA prompt exceeds n_ctx: "
                            f"{llm.n_tokens + count} > {llm.n_ctx()}."
                        )

                    captured_batches = []
                    for offset in range(0, count, llm.n_batch):
                        token_batch = tokens[offset:offset + llm.n_batch]
                        llm.eval(token_batch)
                        snapshot = _inspect_multimodal_layer_output(
                            llm, include_values=True
                        )
                        values = snapshot.get("values")
                        if (
                            not isinstance(values, torch.Tensor)
                            or snapshot.get("finite") is not True
                            or values.ndim != 2
                            or values.shape != (
                                len(token_batch), REF2VA_CLIPPROJ_INPUT_WIDTH
                            )
                        ):
                            raise RuntimeError(
                                "Custom llama_get_layer_output did not return the "
                                f"expected text batch at prompt chunk {chunk_index + 1}: "
                                f"expected ({len(token_batch)}, "
                                f"{REF2VA_CLIPPROJ_INPUT_WIDTH}), got "
                                f"{tuple(values.shape) if isinstance(values, torch.Tensor) else snapshot}."
                            )
                        captured_batches.append(values.float().contiguous())
                    chunk_values = torch.cat(captured_batches, dim=0)
                    chunk_states.append(chunk_values)
                    chunk_kinds.append("text")
                    chunk_reports.append(
                        f"Prompt chunk {chunk_index + 1}: TEXT, {count} tokens captured"
                    )

                elif chunk_type == mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_IMAGE:
                    count = int(mtmd_cpp.mtmd_input_chunk_get_n_tokens(chunk))
                    if count < 1:
                        raise RuntimeError(
                            f"Image prompt chunk {chunk_index + 1} contains no tokens."
                        )
                    if llm.n_tokens + count > llm.n_ctx():
                        raise RuntimeError(
                            f"Ref2VA prompt exceeds n_ctx: "
                            f"{llm.n_tokens + count} > {llm.n_ctx()}."
                        )

                    new_n_past = llama_binding_local.llama_pos(0)
                    decode_result = mtmd_cpp.mtmd_helper_eval_chunk_single(
                        handler.mtmd_ctx,
                        llm._ctx.ctx,
                        chunk,
                        llama_binding_local.llama_pos(llm.n_tokens),
                        llama_binding_local.llama_seq_id(0),
                        llm.n_batch,
                        False,
                        ctypes.byref(new_n_past),
                    )
                    if decode_result != 0:
                        raise RuntimeError(
                            f"mtmd_helper_eval_chunk_single failed for image chunk "
                            f"{chunk_index + 1}: error code {decode_result}."
                        )
                    llm.n_tokens = int(new_n_past.value)

                    snapshot = _inspect_multimodal_layer_output(
                        llm, include_values=True
                    )
                    values = snapshot.get("values")
                    if (
                        not isinstance(values, torch.Tensor)
                        or snapshot.get("finite") is not True
                        or values.ndim != 2
                        or values.shape != (
                            count, REF2VA_CLIPPROJ_INPUT_WIDTH
                        )
                    ):
                        raise RuntimeError(
                            "Your custom llama_get_layer_output did not expose the "
                            f"complete image chunk after mtmd_helper_eval_chunk_single: "
                            f"expected ({count}, {REF2VA_CLIPPROJ_INPUT_WIDTH}), got "
                            f"{tuple(values.shape) if isinstance(values, torch.Tensor) else snapshot}. "
                            "No partial image sequence will be passed to ClipProj."
                        )
                    chunk_values = values.float().contiguous()
                    chunk_states.append(chunk_values)
                    chunk_kinds.append("image")
                    image_feature_parts.append(chunk_values)
                    chunk_reports.append(
                        f"Prompt chunk {chunk_index + 1}: IMAGE, {count} tokens captured"
                    )
                else:
                    raise RuntimeError(
                        f"Unsupported MTMD prompt chunk type {chunk_type} "
                        f"at index {chunk_index}."
                    )
        finally:
            # Release native dependants before their owning model/context.
            # The chat handler registers mtmd_free() on its own ExitStack;
            # Llama owns a separate ExitStack for the GGUF model/context.
            # Both stacks must be closed explicitly, even when native image
            # evaluation raises an exception.
            chunk = None
            bitmap_array = None
            cleanup = (
                (
                    "MTMD input chunks",
                    lambda: mtmd_cpp.mtmd_input_chunks_free(chunks)
                    if chunks is not None else None,
                ),
                (
                    "MTMD image bitmap",
                    lambda: mtmd_cpp.mtmd_bitmap_free(bitmap)
                    if bitmap is not None else None,
                ),
                (
                    "MTMD context",
                    handler._exit_stack.close,
                ),
                (
                    "Qwen3-VL llama model/context",
                    llm.close,
                ),
            )
            for resource_name, release in cleanup:
                try:
                    release()
                except Exception:
                    # Keep attempting later destructors if one native
                    # release fails; report every failure explicitly.
                    log.exception("Failed to release %s.", resource_name)

            # The cleanup tuple contains bound methods and lambdas that keep
            # the native owners alive; discard it before collecting.
            cleanup = None
            release = None
            resource_name = None

            # Drop Python-side owners/wrappers as well as closing the native
            # resources. This prevents the test node instance from retaining
            # the model, handler, MTMD objects, or ctypes pointer wrappers.
            bitmap = None
            chunks = None
            input_text = None
            handler = None
            llm = None
            gc.collect()

        if not chunk_states or "image" not in chunk_kinds:
            raise RuntimeError("No image hidden-state chunk was captured for Ref2VA.")

        raw_sequence = torch.cat(chunk_states, dim=0).float().contiguous()
        token_tags = torch.cat(
            [
                torch.full(
                    (state.shape[0],),
                    0 if kind == "image" else 1,
                    dtype=torch.long,
                )
                for state, kind in zip(chunk_states, chunk_kinds)
            ],
            dim=0,
        )
        offset = 0
        for index, kind in enumerate(chunk_kinds):
            if kind == "image":
                if index > 0 and chunk_kinds[index - 1] == "text":
                    token_tags[offset - 1] = 0
                if index + 1 < len(chunk_kinds) and chunk_kinds[index + 1] == "text":
                    token_tags[offset + chunk_states[index].shape[0]] = 0
            offset += chunk_states[index].shape[0]

        matrix, mean_in, std_in, mean_out, std_out, sink_out = (
            _load_ref2va_projection(projection_path)
        )
        normalized_sequence = (raw_sequence - mean_in) / std_in
        sequence_embeddings = (
            (normalized_sequence @ matrix) * std_out + mean_out
        ).contiguous()
        sequence_embeddings[0, :] = sink_out

        raw_image_features = torch.cat(image_feature_parts, dim=0).float().contiguous()
        normalized_image = (raw_image_features - mean_in) / std_in
        projected_image_features = (
            (normalized_image @ matrix) * std_out + mean_out
        ).contiguous()
        del matrix, mean_in, std_in, mean_out, std_out, sink_out

        if (
            sequence_embeddings.shape != (raw_sequence.shape[0], 5120)
            or projected_image_features.shape != (raw_image_features.shape[0], 5120)
            or token_tags.shape != (raw_sequence.shape[0],)
            or not bool(torch.isfinite(sequence_embeddings).all().item())
            or not bool(torch.isfinite(projected_image_features).all().item())
        ):
            raise RuntimeError("ClipProj produced invalid Ref2VA sequence/image features.")

        ref2va_conditioning = {
            "embeddings": sequence_embeddings.cpu().contiguous(),
            "token_tags": token_tags.cpu().contiguous(),
            "format": "H3_REF2VA_QWEN3VL_RAW_PROMPT",
        }
        report = "\n".join((
            "H3 REF2VA QWEN3-VL IMAGE TEST",
            f"Image: {int(image.shape[1])}x{int(image.shape[2])}",
            f"Language model: {os.path.basename(model_path)}",
            f"Vision projector: {os.path.basename(mmproj_path)}",
            "Chat handler base: Qwen25VLChatHandler (custom fork, CPU MTMD override)",
            "MTMD vision backend: CPU (use_gpu=False)",
            "Prompt evaluation: PASS (custom mtmd_helper_eval_chunk_single)",
            f"Ordered prompt chunks: {len(chunk_states)}",
            *chunk_reports,
            f"Raw Qwen hidden states: {tuple(raw_sequence.shape)}",
            f"Projected image features: {tuple(projected_image_features.shape)}",
            f"ClipProj conditioning sequence: {tuple(sequence_embeddings.shape)}",
            f"Modality tags: VIDEO=0 ({int((token_tags == 0).sum())}), "
            f"TEXT=1 ({int((token_tags == 1).sum())})",
            "ClipProj sink_out: applied to the first token of the complete prompt sequence",
            "Layer capture source: custom llama_get_layer_output (Qwen block 24)",
            "Image chunk capture: validated against MTMD image token count",
            "End-to-end Ref2VA H3 generation: not yet run",
        ))
        vision_output = (
            "[Qwen3-VL image prompt evaluated; ordered hidden states captured. "
            "Natural-language generation was intentionally skipped.]"
        )
        return (
            vision_output,
            report,
            projected_image_features.cpu().contiguous(),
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
