"""LTX-2 Test 050: Gemma 3 GGUF + llama-cpp-python smoke test.

This test validates model loading, tokenizer/BOS handling and a complete
prompt prefill through the user's installed llama-cpp-python build. It does
not claim to produce LTX conditioning: multi-layer Gemma capture and the
LTX feature extractor/text connector are separate follow-up work.
"""

import atexit
import ctypes
import os
import threading

import numpy as np
import time

import folder_paths
from llama_cpp import Llama
import llama_cpp.llama_cpp as binding


folder_paths.folder_names_and_paths["ltx2_gemma_gguf"] = (
    folder_paths.get_folder_paths("text_encoders"),
    {".gguf"},
)

_LOCK = threading.RLock()
_CACHED_LLM = None
_CACHED_KEY = None


def _close_cached():
    global _CACHED_LLM, _CACHED_KEY
    with _LOCK:
        llm = _CACHED_LLM
        _CACHED_LLM = None
        _CACHED_KEY = None
        if llm is not None:
            try:
                llm.close()
            finally:
                del llm


atexit.register(_close_cached)


def _metadata_int(metadata, key):
    value = metadata.get(key)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _get_llm(model_path, n_ctx, n_batch, n_gpu_layers):
    global _CACHED_LLM, _CACHED_KEY

    key = (os.path.abspath(model_path), n_ctx, n_batch, n_gpu_layers)
    if _CACHED_LLM is not None and _CACHED_KEY != key:
        _close_cached()

    if _CACHED_LLM is None:
        _CACHED_LLM = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_gpu_layers=n_gpu_layers,
            use_mmap=True,
            verbose=False,
        )
        _CACHED_KEY = key

    return _CACHED_LLM


class LTX2GemmaGGUFTest:
    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("ltx2_gemma_gguf")
        if not models:
            models = ["<put Gemma 3 GGUF in models/text_encoders>"]

        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A red fox walks through a snowy pine forest at sunrise.",
                }),
                "gemma_model": (models,),
                "gpu_layers": ("INT", {
                    "default": 8, "min": 1, "max": 48, "step": 1,
                }),
                "context_length": ("INT", {
                    "default": 512, "min": 128, "max": 4096, "step": 128,
                }),
                "batch_size": ("INT", {
                    "default": 128, "min": 16, "max": 512, "step": 16,
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("test_report",)
    FUNCTION = "run_test"
    CATEGORY = "LTX-2/Diagnostics"
    TITLE = "LTX-2 Gemma GGUF Smoke Test (Test 050)"

    def run_test(self, prompt, gemma_model, gpu_layers, context_length, batch_size):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if gemma_model.startswith("<put "):
            raise RuntimeError(
                "Gemma GGUF was not found. Put it in ComfyUI/models/text_encoders "
                "and refresh ComfyUI."
            )

        model_path = folder_paths.get_full_path("ltx2_gemma_gguf", gemma_model)
        if model_path is None or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Could not resolve Gemma GGUF: {gemma_model}")

        with _LOCK:
            llm = None
            try:
                llm = _get_llm(
                    model_path,
                    int(context_length),
                    int(batch_size),
                    int(gpu_layers),
                )

                metadata = llm.metadata or {}
                architecture = metadata.get("general.architecture", "unknown")
                if architecture != "gemma3":
                    raise RuntimeError(
                        f"Expected GGUF architecture 'gemma3', got {architecture!r}."
                    )

                prefix = f"{architecture}."
                hidden_size = _metadata_int(metadata, prefix + "embedding_length")
                block_count = _metadata_int(metadata, prefix + "block_count")
                vocab_size = _metadata_int(metadata, "tokenizer.ggml.vocab_size")

                llm.reset()
                tokens = llm.tokenize(
                    prompt.strip().encode("utf-8"),
                    add_bos=True,
                    special=False,
                )
                if not tokens:
                    raise RuntimeError("Gemma tokenizer returned no tokens.")
                if len(tokens) > int(context_length):
                    raise ValueError(
                        f"Prompt has {len(tokens)} tokens; context length is "
                        f"{context_length}."
                    )

                started = time.perf_counter()
                llm.eval(tokens)
                elapsed = time.perf_counter() - started

                if llm.n_tokens != len(tokens):
                    raise RuntimeError(
                        f"Decoder token count mismatch: evaluated {llm.n_tokens}, "
                        f"expected {len(tokens)}."
                    )

                capture_binding = hasattr(binding, "llama_get_layer_output")
                lines = [
                    "[LTX-2 TEST 050] Gemma GGUF load + tokenizer + decoder prefill passed",
                    f"MODEL: {os.path.basename(model_path)}",
                    f"ARCHITECTURE: {architecture}",
                    f"HIDDEN SIZE: {hidden_size if hidden_size is not None else 'not reported'}",
                    f"DECODER BLOCKS: {block_count if block_count is not None else 'not reported'}",
                    f"VOCAB SIZE: {vocab_size if vocab_size is not None else 'not reported'}",
                    f"TOKENS: {len(tokens)}",
                    f"BOS TOKEN ID: {tokens[0]}",
                    f"GPU LAYERS REQUESTED: {gpu_layers}",
                    f"CONTEXT: {context_length} | BATCH: {batch_size}",
                    f"LLAMA PREFILL: {elapsed:.3f} sec",
                    f"LLAMA CPP LAYER API PRESENT: {capture_binding}",
                    "LTX MULTI-LAYER CAPTURE: NOT TESTED",
                    "NOTE: the currently published custom binding documents "
                    "llama_get_layer_output as Qwen3-VL block-24 capture; it is "
                    "not evidence of Gemma all-layer capture.",
                    "NEXT: add Gemma3 all-layer activation capture, then validate "
                    "the LTX feature extractor and distilled text connector.",
                ]
                report = "\n".join(lines)
                print("\n" + report + "\n", flush=True)
                return (report,)

            except Exception:
                if _CACHED_LLM is not None:
                    _close_cached()
                raise


class LTX2GemmaLayer24CaptureTest:
    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("ltx2_gemma_gguf")
        if not models:
            models = ["<put Gemma 3 GGUF in models/text_encoders>"]
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A red fox walks through a snowy pine forest at sunrise.",
                }),
                "gemma_model": (models,),
                "gpu_layers": ("INT", {"default": 8, "min": 1, "max": 48}),
                "context_length": ("INT", {"default": 512, "min": 128, "max": 4096, "step": 128}),
                "batch_size": ("INT", {"default": 128, "min": 16, "max": 512, "step": 16}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("test_report",)
    FUNCTION = "run_test"
    CATEGORY = "LTX-2/Diagnostics"
    TITLE = "LTX-2 Gemma Layer-24 Capture (Test 051)"

    def run_test(self, prompt, gemma_model, gpu_layers, context_length, batch_size):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if gemma_model.startswith("<put "):
            raise RuntimeError("Gemma GGUF not found in ComfyUI/models/text_encoders.")
        model_path = folder_paths.get_full_path("ltx2_gemma_gguf", gemma_model)
        if model_path is None or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Could not resolve Gemma GGUF: {gemma_model}")

        with _LOCK:
            try:
                llm = _get_llm(model_path, int(context_length), int(batch_size), int(gpu_layers))
                if not hasattr(binding, "llama_get_layer_output"):
                    raise RuntimeError("Custom llama_cpp binding has no llama_get_layer_output symbol.")

                metadata = llm.metadata or {}
                if metadata.get("general.architecture") != "gemma3":
                    raise RuntimeError(
                        f"Expected Gemma3 GGUF, got {metadata.get('general.architecture')!r}."
                    )

                tokens = llm.tokenize(prompt.strip().encode("utf-8"), add_bos=True, special=False)
                if not tokens:
                    raise RuntimeError("Tokenizer returned no tokens.")
                if len(tokens) > int(context_length):
                    raise ValueError(f"{len(tokens)} tokens exceed context length {context_length}.")

                llm.reset()
                started = time.perf_counter()
                llm.eval(tokens)
                prefill_seconds = time.perf_counter() - started

                n_tokens = ctypes.c_int32(0)
                n_embd = ctypes.c_int32(0)
                captured_ptr = binding.llama_get_layer_output(
                    llm._ctx.ctx,
                    ctypes.byref(n_tokens),
                    ctypes.byref(n_embd),
                )

                lines = [
                    "[LTX-2 TEST 051] Gemma3 fixed layer-24 capture probe",
                    f"MODEL: {os.path.basename(model_path)}",
                    f"PROMPT TOKENS: {len(tokens)} | BOS: {tokens[0]}",
                    f"PREFILL: {prefill_seconds:.3f} sec",
                ]

                if not captured_ptr:
                    lines.extend([
                        "CAPTURE: NULL",
                        "RESULT: native layer-24 hook did not return an activation for Gemma3.",
                        "ALL-LAYER CAPTURE: NOT AVAILABLE",
                        "NEXT: extend the native llama.cpp graph hook; Python cannot recover discarded intermediate activations.",
                    ])
                else:
                    rows = int(n_tokens.value)
                    cols = int(n_embd.value)
                    if rows <= 0 or cols <= 0:
                        raise RuntimeError(
                            f"Capture returned invalid dimensions: tokens={rows}, hidden={cols}."
                        )
                    values = np.ctypeslib.as_array(
                        captured_ptr, shape=(rows * cols,)
                    ).copy().reshape(rows, cols)
                    finite = bool(np.isfinite(values).all())
                    expected_hidden = int(metadata.get("gemma3.embedding_length", 0) or 0)
                    expected_shape = (len(tokens), expected_hidden)
                    lines.extend([
                        f"CAPTURE SHAPE: ({rows}, {cols})",
                        f"EXPECTED GEMMA SHAPE: {expected_shape}",
                        f"FINITE: {finite}",
                        f"MIN: {float(values.min()):.7g}",
                        f"MAX: {float(values.max()):.7g}",
                        f"MEAN: {float(values.mean()):.7g}",
                        f"RMS: {float(np.sqrt(np.mean(values.astype(np.float64) ** 2))):.7g}",
                        f"SHAPE MATCH: {(rows, cols) == expected_shape}",
                        "CAPTURE SEMANTICS: fixed block-24 output only; not all 49 hidden-state tensors.",
                        "ALL-LAYER CAPTURE: NOT AVAILABLE",
                    ])
                    if not finite:
                        raise RuntimeError("Layer-24 capture contains NaN or Inf values.")

                report = "\\n".join(lines)
                print("\\n" + report + "\\n", flush=True)
                return (report,)

            except Exception:
                if _CACHED_LLM is not None:
                    _close_cached()
                raise



NODE_CLASS_MAPPINGS = {
    "LTX2GemmaGGUFTest": LTX2GemmaGGUFTest,
    "LTX2GemmaLayer24CaptureTest": LTX2GemmaLayer24CaptureTest,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GemmaGGUFTest": "LTX-2 Gemma GGUF Smoke Test (Test 050)",
    "LTX2GemmaLayer24CaptureTest": "LTX-2 Gemma Layer-24 Capture (Test 051)",
}
