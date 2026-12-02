"""LTX-2 19B distilled Gemma3 feature extraction for ComfyUI.

This module implements the verified first two text-conditioning stages:
Gemma3 GGUF all-layer capture and the V1 aggregate projection. The AV
embeddings connectors are deliberately a separate, subsequent stage.
"""
from __future__ import annotations

import ctypes
import html
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

GEMMA_LAYERS = 49
GEMMA_HIDDEN = 3840
AGGREGATE_INPUT = GEMMA_LAYERS * GEMMA_HIDDEN
AGGREGATE_KEY = "text_embedding_projection.aggregate_embed.weight"
VIDEO_PREFIX = "model.diffusion_model.video_embeddings_connector."
AUDIO_PREFIX = "model.diffusion_model.audio_embeddings_connector."


def is_ftfy_available():
    try:
        import ftfy  # noqa: F401
        return True
    except ImportError:
        return False


_ASCII_PUNCTUATION = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ",
})


def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Prompt must be a string")
    if is_ftfy_available():
        import ftfy
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.translate(_ASCII_PUNCTUATION).strip()


def whitespace_clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prompt_clean(text: str) -> str:
    return whitespace_clean(basic_clean(text))


@dataclass
class LTX2GemmaHandle:
    llm: object
    connector_path: str
    aggregate_shape: tuple[int, int]
    video_tensor_count: int
    audio_tensor_count: int


def load_gemma(model_path: str, connector_path: str, gpu_layers: int,
               context: int, batch: int, llama_wheel_path: str = "") -> LTX2GemmaHandle:
    model = Path(model_path)
    connector = Path(connector_path)
    if not model.is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {model}")
    if not connector.is_file():
        raise FileNotFoundError(f"LTX connector checkpoint not found: {connector}")

    with safe_open(str(connector), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        if AGGREGATE_KEY not in keys:
            raise KeyError(f"Missing required tensor: {AGGREGATE_KEY}")
        aggregate_shape = tuple(sf.get_slice(AGGREGATE_KEY).get_shape())
        if aggregate_shape != (GEMMA_HIDDEN, AGGREGATE_INPUT):
            raise ValueError(
                f"Aggregate projection shape {aggregate_shape}; expected "
                f"{(GEMMA_HIDDEN, AGGREGATE_INPUT)}"
            )
        video_count = sum(k.startswith(VIDEO_PREFIX) for k in keys)
        audio_count = sum(k.startswith(AUDIO_PREFIX) for k in keys)
        if (video_count, audio_count) != (29, 29):
            raise ValueError(
                "Unexpected distilled AV connector inventory: "
                f"video={video_count}, audio={audio_count}; expected 29 each"
            )

    if llama_wheel_path.strip():
        wheel_dir = str(Path(llama_wheel_path).resolve())
        if not Path(wheel_dir).is_dir():
            raise FileNotFoundError(f"llama_cpp wheel target directory not found: {wheel_dir}")
        if wheel_dir not in sys.path:
            sys.path.insert(0, wheel_dir)

    from llama_cpp import Llama
    from llama_cpp import llama_cpp as binding

    if llama_wheel_path.strip():
        try:
            Path(binding.__file__).resolve().relative_to(Path(wheel_dir))
        except ValueError as exc:
            raise RuntimeError(
                "llama_cpp was already imported from a different location. "
                "Restart ComfyUI and set llama_wheel_path before another node imports llama_cpp."
            ) from exc

    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError(
            "Installed llama_cpp lacks llama_get_gemma3_layer_outputs. "
            "Install the LTX Gemma capture wheel into the ComfyUI Python environment."
        )

    llm = Llama(
        model_path=str(model),
        n_gpu_layers=int(gpu_layers),
        n_ctx=int(context),
        n_batch=int(batch),
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    return LTX2GemmaHandle(
        llm=llm,
        connector_path=str(connector),
        aggregate_shape=aggregate_shape,
        video_tensor_count=video_count,
        audio_tensor_count=audio_count,
    )


def encode_features(handle: LTX2GemmaHandle, prompt: str, output_chunk: int = 64):
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    if output_chunk < 1:
        raise ValueError("Output chunk must be at least 1")

    prompt = prompt_clean(prompt)
    if not prompt:
        raise ValueError("Prompt is empty after cleaning")

    llm = handle.llm
    tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
    if not tokens:
        raise RuntimeError("Gemma tokenizer returned no tokens")

    # This Llama instance is reused across ComfyUI executions. Clear the
    # previous prompt's KV cache before evaluating a new, independent prompt.
    reset = getattr(llm, "reset", None)
    if not callable(reset):
        raise RuntimeError("Installed llama_cpp Llama instance does not expose reset()")
    reset()
    llm.eval(tokens)

    from llama_cpp import llama_cpp as binding
    n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
    ptr = binding.llama_get_gemma3_layer_outputs(
        llm._ctx.ctx,
        ctypes.byref(n_layers),
        ctypes.byref(n_tokens),
        ctypes.byref(n_embd),
    )
    actual = (n_layers.value, n_tokens.value, n_embd.value)
    expected = (GEMMA_LAYERS, len(tokens), GEMMA_HIDDEN)
    if not ptr:
        raise RuntimeError("Gemma native layer capture returned NULL")
    if actual != expected:
        raise RuntimeError(f"Gemma capture shape {actual}; expected {expected}")

    count = n_layers.value * n_tokens.value * n_embd.value
    captured = np.ctypeslib.as_array(ptr, shape=(count,))
    states_np = captured.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
    del captured
    if not np.isfinite(states_np).all():
        raise RuntimeError("Gemma capture contains NaN or Inf")

    # Native layout [T,L,D] -> official LTX V1 layout [B,T,D,L].
    states = torch.from_numpy(states_np).permute(0, 2, 1).unsqueeze(0).contiguous()
    mean = states.mean(dim=(1, 2), keepdim=True)
    minimum = states.amin(dim=(1, 2), keepdim=True)
    maximum = states.amax(dim=(1, 2), keepdim=True)
    normalized = (8.0 * (states - mean) / (maximum - minimum + 1e-6))
    normalized = normalized.reshape(1, n_tokens.value, AGGREGATE_INPUT).to(torch.float16)

    if not torch.cuda.is_available():
        raise RuntimeError("LTX-2 aggregate projection requires CUDA; CPU fallback is disabled")
    device = torch.device("cuda")
    x = normalized.to(device)
    output = torch.empty((1, n_tokens.value, GEMMA_HIDDEN), dtype=torch.float16, device="cpu")

    # Stream output rows so the 1.44 GB aggregate matrix is never fully resident
    # in VRAM. Only a small row chunk is copied from the safetensors file.
    with safe_open(handle.connector_path, framework="pt", device="cpu") as sf:
        weight_slice = sf.get_slice(AGGREGATE_KEY)
        for start in range(0, GEMMA_HIDDEN, output_chunk):
            end = min(start + output_chunk, GEMMA_HIDDEN)
            weight = weight_slice[start:end].to(device=device, dtype=torch.float16)
            with torch.inference_mode():
                projected = F.linear(x, weight)
            output[:, :, start:end] = projected.to(device="cpu")
            del weight, projected
            torch.cuda.synchronize()

    if not torch.isfinite(output).all():
        raise RuntimeError("Aggregate projection produced NaN or Inf")

    # The mask is all-valid here: this node encodes one unpadded prompt.
    mask = torch.ones((1, n_tokens.value), dtype=torch.bool)
    return output, mask
