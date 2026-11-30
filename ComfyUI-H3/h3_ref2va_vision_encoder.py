"""Qwen3-VL/mmproj integration for the MiniMax H3 Ref2VA path.

H3Ref2VAQwenVisionTest verifies image ingestion and returns a generated
vision-language description. H3Ref2VAQwenVisionConditioning instead evaluates
the H3-style raw image/prompt presentation, captures the actual Qwen3-VL-4B
hidden states through the project's modified llama_cpp binding, and applies
the existing H3 ClipProj projection. It does not generate an assistant reply.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import io
import logging
import os
import threading

import numpy as np

import torch
from PIL import Image

import folder_paths
import llama_cpp
import llama_cpp.llama_cpp as llama_binding
from llama_cpp import Llama

from .h3_text_encoder import _load_projection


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



# ---------------------------------------------------------------------------
# H3 Ref2VA: image-conditioned Qwen3-VL hidden states through llama.cpp
# ---------------------------------------------------------------------------

class _PromptEvaluated(Exception):
    """Internal stop signal: the multimodal prompt is evaluated; do not generate."""


_H3_RAW_IMAGE_CHAT_FORMAT = (
    "{% for message in messages %}"
    "{% if message.role == 'user' and message.content is iterable %}"
    "{% set ns = namespace(image=0) %}"
    "{% for content in message.content %}"
    "{% if content.type == 'image_url' %}"
    "{% set ns.image = ns.image + 1 %}"
    "<Picture {{ ns.image }}>: {{ content.image_url.url }}"
    "{% elif content.type == 'text' %}"
    "{{ content.text }}"
    "{% endif %}"
    "{% endfor %}"
    "{% endif %}"
    "{% endfor %}"
)


def _copy_layer_output(llm, expected_rows, chunk_kind):
    """Copy the custom llama_get_layer_output buffer before the next decode.

    For ordinary text evals, decoded token rows and position advances match.
    For Qwen-VL image chunks they do not: MTMD's new_n_past is a position
    count (M-RoPE), while the captured decoder hidden-state buffer contains
    one row per actual multimodal embedding token.
    """
    native_fn = getattr(llama_binding, "llama_get_layer_output", None)
    if native_fn is None:
        raise RuntimeError(
            "This node requires the same modified llama_cpp build as H3TextEncoder "
            "(llama_get_layer_output)."
        )

    token_count = ctypes.c_int32(0)
    embedding_width = ctypes.c_int32(0)
    pointer = native_fn(
        llm._ctx.ctx,
        ctypes.byref(token_count),
        ctypes.byref(embedding_width),
    )
    if not pointer:
        raise RuntimeError(
            f"llama_get_layer_output returned NULL after the {chunk_kind} chunk."
        )

    rows = int(token_count.value)
    width = int(embedding_width.value)
    if rows <= 0:
        raise RuntimeError(
            f"llama_get_layer_output returned invalid row count {rows} "
            f"after the {chunk_kind} chunk."
        )
    if width != 2560:
        raise RuntimeError(
            f"Qwen3-VL-4B hidden width must be 2560; got {width} "
            f"after {chunk_kind} chunk."
        )
    if expected_rows is not None and rows != expected_rows:
        raise RuntimeError(
            f"Text hidden-state row mismatch: expected {expected_rows}, "
            f"llama_get_layer_output returned {rows} after {chunk_kind} chunk."
        )

    count = rows * width
    raw_pointer = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_float))
    values = np.ctypeslib.as_array(raw_pointer, shape=(count,)).copy()
    hidden = torch.from_numpy(values.reshape(rows, width))
    if not bool(torch.isfinite(hidden).all().item()):
        raise FloatingPointError(
            f"Qwen3-VL produced non-finite values in the {chunk_kind} hidden states."
        )
    return hidden


class _MTMDCaptureProxy:
    """Intercept MTMD image-chunk completion without patching llama_cpp globally."""

    def __init__(self, module, llm, captures):
        self._module = module
        self._llm = llm
        self._captures = captures

    def __getattr__(self, name):
        return getattr(self._module, name)

    def mtmd_helper_eval_chunk_single(
        self, mtmd_ctx, llama_ctx, chunk, n_past, seq_id,
        n_batch, logits_last, new_n_past,
    ):
        chunk_type = self._module.mtmd_input_chunk_get_type(chunk)
        before = int(self._llm.n_tokens)
        result = self._module.mtmd_helper_eval_chunk_single(
            mtmd_ctx, llama_ctx, chunk, n_past, seq_id,
            n_batch, logits_last, new_n_past,
        )
        if result == 0 and chunk_type == self._module.MTMD_INPUT_CHUNK_TYPE_IMAGE:
            after = int(new_n_past._obj.value)
            added = after - before
            if added <= 0:
                raise RuntimeError(
                    f"MTMD image chunk did not advance the sequence: {before} -> {after}."
                )
            # Qwen-VL uses M-RoPE: new_n_past advances positions, not
            # necessarily the number of image embedding rows. Preserve both
            # counts independently; do not compare them as if they were equal.
            hidden = _copy_layer_output(
                self._llm, None, "image"
            )
            self._captures.append(("image", hidden, added))
        return result


def _encode_ref2va_qwen3vl(
    reference_images,
    prompt,
    qwen_path,
    mmproj_path,
    projection_path,
    n_gpu_layers,
):
    if not hasattr(llama_binding, "llama_get_layer_output"):
        raise RuntimeError(
            "This node requires the project's modified llama_cpp build "
            "with llama_get_layer_output."
        )
    projection = _load_projection(projection_path)
    matrix, mean_in, std_in, mean_out, std_out, sink_out = projection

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

    messages_content = []
    for index in range(int(reference_images.shape[0])):
        messages_content.append({
            "type": "image_url",
            "image_url": {
                "url": _image_to_data_url(reference_images[index], max_size=896)
            },
        })
    messages_content.append({"type": "text", "text": prompt.strip()})
    messages = [{"role": "user", "content": messages_content}]

    llm = None
    captures = []
    handler = None
    try:
        llm = Llama(
            model_path=qwen_path,
            n_gpu_layers=int(n_gpu_layers),
            n_ctx=16384,
            n_batch=512,
            verbose=False,
        )
        handler = handler_class(clip_model_path=mmproj_path, verbose=False)

        # Initialize MTMD normally so its lifetime is tied to llm.close().
        handler._init_mtmd_context(llm)
        mtmd_module = handler._mtmd_cpp
        handler._mtmd_cpp = _MTMDCaptureProxy(mtmd_module, llm, captures)

        # H3 does not use a chat transcript. Its token sequence is:
        # <Picture 1>: [vision block] ... prompt text.
        handler.CHAT_FORMAT = _H3_RAW_IMAGE_CHAT_FORMAT

        original_eval = llm.eval
        original_create_completion = llm.create_completion

        def capture_text_eval(tokens, *args, **kwargs):
            if len(tokens) > int(llm.n_batch):
                raise ValueError(
                    f"An H3 text segment has {len(tokens)} tokens, exceeding "
                    f"llama.cpp n_batch={llm.n_batch}; shorten the prompt."
                )
            before = int(llm.n_tokens)
            result = original_eval(tokens, *args, **kwargs)
            after = int(llm.n_tokens)
            added = after - before
            if added > 0:
                hidden = _copy_layer_output(llm, added, "text")
                captures.append(("text", hidden, added))
            return result

        def stop_before_generation(**kwargs):
            # Qwen25VLChatHandler has now evaluated every text and image chunk.
            # Raising here prevents a generated assistant response from
            # overwriting the prompt's hidden states.
            raise _PromptEvaluated()

        llm.eval = capture_text_eval
        llm.create_completion = stop_before_generation
        try:
            handler(
                llama=llm,
                messages=messages,
                temperature=0.0,
                max_tokens=1,
                stream=False,
            )
            raise RuntimeError(
                "The Qwen3-VL chat handler returned without reaching the "
                "pre-generation capture point."
            )
        except _PromptEvaluated:
            pass
        finally:
            llm.eval = original_eval
            llm.create_completion = original_create_completion

        if not captures:
            raise RuntimeError(
                "The multimodal handler evaluated no text or image chunks."
            )
        if not any(kind == "image" for kind, _, _ in captures):
            raise RuntimeError(
                "The multimodal handler did not expose an evaluated image chunk."
            )

        hidden_parts = [part for _, part, _ in captures]
        hidden = torch.cat(hidden_parts, dim=0).contiguous()
        if hidden.ndim != 2 or hidden.shape[1] != 2560:
            raise RuntimeError(
                f"Expected assembled Qwen3-VL hidden states [tokens, 2560], "
                f"got {tuple(hidden.shape)}."
            )

        # Match MiniMaxH3Tokenizer's image-tag convention: the image rows and
        # their immediately adjacent vision_start/vision_end tokens are tag 0.
        tags = torch.ones((hidden.shape[0],), dtype=torch.long)
        cursor = 0
        image_rows = 0
        chunk_report = []
        for kind, part, position_advance in captures:
            start = cursor
            end = cursor + int(part.shape[0])
            if kind == "image":
                tags[max(0, start - 1):min(hidden.shape[0], end + 1)] = 0
                image_rows += int(part.shape[0])
            chunk_report.append((kind, int(part.shape[0]), position_advance, start, end))
            cursor = end

        if cursor != hidden.shape[0]:
            raise RuntimeError("Internal Ref2VA chunk accounting mismatch.")

        normalized = (hidden - mean_in) / std_in
        conditioning = (normalized @ matrix) * std_out + mean_out
        conditioning[0, :] = sink_out
        if tuple(conditioning.shape) != (hidden.shape[0], 5120):
            raise RuntimeError(
                f"ClipProj returned unexpected shape {tuple(conditioning.shape)}."
            )
        if not bool(torch.isfinite(conditioning).all().item()):
            raise FloatingPointError("Ref2VA projected conditioning contains NaN or Inf.")

        return conditioning.contiguous(), tags, chunk_report, image_rows
    finally:
        if llm is not None:
            try:
                llm.close()
            finally:
                del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        del projection, matrix, mean_in, std_in, mean_out, std_out, sink_out


class H3Ref2VAQwenVisionConditioning:
    """Extract real Qwen3-VL-4B image-conditioned states and apply H3 ClipProj."""

    @classmethod
    def INPUT_TYPES(cls):
        qwen_files = folder_paths.get_filename_list("h3_qwen_vl_gguf")
        mmproj_files = folder_paths.get_filename_list("h3_qwen_vl_mmproj")
        projection_files = folder_paths.get_filename_list("clip_projections")
        if not qwen_files:
            qwen_files = ["<put Qwen3-VL-4B GGUF in models/clip>"]
        if not mmproj_files:
            mmproj_files = ["<put matching Qwen3-VL mmproj GGUF in models/clip_vision>"]
        if not projection_files:
            projection_files = ["<put 4B ClipProj in models/clip_projections>"]

        return {
            "required": {
                "reference_images": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Use the reference image to guide the generated video.",
                }),
                "qwen_model": (qwen_files,),
                "mmproj": (mmproj_files,),
                "clip_projection": (projection_files,),
                "n_gpu_layers": ("INT", {"default": 25, "min": 0, "max": 100}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "report")
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Qwen3-VL-4B Hidden States + ClipProj"

    @torch.inference_mode()
    def encode(
        self, reference_images, prompt, qwen_model, mmproj,
        clip_projection, n_gpu_layers,
    ):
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
        if qwen_model.startswith("<put ") or mmproj.startswith("<put "):
            raise RuntimeError(
                "Qwen3-VL model/mmproj files were not found. Check models/clip "
                "and models/clip_vision, then refresh ComfyUI."
            )
        if clip_projection.startswith("<put "):
            raise RuntimeError(
                "No ClipProj file was found in models/clip_projections."
            )

        qwen_path = folder_paths.get_full_path("h3_qwen_vl_gguf", qwen_model)
        mmproj_path = folder_paths.get_full_path("h3_qwen_vl_mmproj", mmproj)
        projection_path = folder_paths.get_full_path(
            "clip_projections", clip_projection
        )
        for label, path in (
            ("Qwen3-VL GGUF", qwen_path),
            ("Qwen3-VL mmproj", mmproj_path),
            ("ClipProj", projection_path),
        ):
            if path is None or not os.path.isfile(path):
                raise FileNotFoundError(f"Could not resolve {label}: {path}")

        with _VISION_LOCK:
            projected, tags, chunks, image_rows = _encode_ref2va_qwen3vl(
                reference_images,
                prompt,
                qwen_path,
                mmproj_path,
                projection_path,
                n_gpu_layers,
            )

        # Match the standard ComfyUI CONDITIONING structure and native H3
        # modality metadata consumed by the packed-sequence engine.
        cond = projected.unsqueeze(0).contiguous()
        metadata = {
            "pooled_output": None,
            "minimax_token_tags": tags,
        }
        conditioning = [[cond, metadata]]

        text_rows = int((tags == 1).sum().item())
        image_tag_rows = int((tags == 0).sum().item())
        lines = [
            "MINIMAX H3 REF2VA — QWEN3-VL-4B HIDDEN-STATE EXTRACTION",
            "=" * 72,
            f"Reference images: {count}",
            f"Input image batch: {tuple(reference_images.shape)}",
            f"Qwen3-VL model: {qwen_model}",
            f"Vision mmproj: {mmproj}",
            f"ClipProj: {clip_projection}",
            f"GPU layers: {n_gpu_layers}",
            f"Prompt: {prompt.strip()}",
            "",
            f"Captured hidden states: ({projected.shape[1]}, 2560)",
            f"Projected H3 conditioning: {tuple(cond.shape)}",
            f"Token tags: {tuple(tags.shape)}",
            f"Text-tagged rows: {text_rows}",
            f"Image-tagged rows (including boundary tokens): {image_tag_rows}",
            f"Image payload rows before boundary tags: {image_rows}",
            "",
            "EVALUATED CHUNKS (kind, hidden rows, position advance, assembled rows):",
        ]
        lines.extend(
            f"{kind}: {rows} hidden rows; position advance={positions}; assembled rows [{start}:{end}]"
            for kind, rows, positions, start, end in chunks
        )
        lines.extend([
            "",
            "No assistant response was generated.",
            "Image and text chunks were evaluated through the supplied Qwen3-VL-4B GGUF/mmproj.",
            "The existing H3 ClipProj statistics and 2560-to-5120 projection were applied.",
            "FL2VA text encoder and sampler were not modified.",
        ])
        report = "\n".join(lines)
        log.info(
            "H3 Ref2VA Qwen3-VL hidden states extracted | images=%d | rows=%d | "
            "image_rows=%d | conditioning=%s",
            count, projected.shape[0], image_rows, tuple(cond.shape),
        )
        return (conditioning, report)
