"""Temporary, compact diagnostic for H3 LoRA adapter compatibility.

Connect the MODEL after the prototype LoRA loader. The node tests one selected
transformer block using tiny CPU tensors and returns a short report string.
It does not denoise, load the model onto CUDA, or modify the MODEL.
"""
from __future__ import annotations

import torch


class H3LoRADiagnostic_TEMP:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "block_index": ("INT", {"default": 10, "min": 0, "max": 49}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "diagnose"
    CATEGORY = "MiniMax H3/Temporary"
    TITLE = "TEMP - H3 LoRA Compatibility Test"
    OUTPUT_NODE = True

    @staticmethod
    def _test_block(adapter, index):
        block = adapter.load_block("blocks", index, "cpu")
        if block is None:
            return "NO_TARGETS"

        cases = (
            ("qkv", "add_qkv", (2, 5376), (2, 21504)),
            ("out", "add_linear", (2, 7168), (2, 5376), "out_proj"),
            ("fc1", "add_linear", (2, 5376), (2, 28672), "fc1"),
            ("fc2", "add_linear", (2, 14336), (2, 5376), "fc2"),
        )
        passed = []
        for case in cases:
            label, method_name, input_shape, output_shape, *extra = case
            x = torch.zeros(input_shape, dtype=torch.float32)
            output = torch.zeros(output_shape, dtype=torch.float32)
            method = getattr(block, method_name)
            if extra:
                method(extra[0], x, output)
            else:
                method(x, output)
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(label + "_NONFINITE")
            passed.append(label)
        return "BLOCK_OK:" + ",".join(passed)

    @staticmethod
    def _test_globals(adapter):
        method = getattr(adapter, "load_global", None)
        if not callable(method):
            return "NO_GLOBAL_API"
        tested = []
        for target, in_width, out_width in (
            ("audio_patch_proj", 32, 5376),
            ("final_layer.audio_out", 5376, 32),
        ):
            factor = method(target, "cpu")
            if factor is None:
                continue
            x = torch.zeros((2, in_width), dtype=torch.float32)
            output = torch.zeros((2, out_width), dtype=torch.float32)
            factor.add(x, output)
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError("GLOBAL_NONFINITE")
            tested.append(target)
        return "GLOBAL_OK:" + (",".join(tested) if tested else "none_present")

    def diagnose(self, model, block_index):
        try:
            lora = getattr(model, "h3_lora", None)
            if lora is None:
                return ("FAIL: no H3 LoRA attached to MODEL",)
            adapters = tuple(getattr(lora, "adapters", (lora,)))
            results = []
            for number, adapter in enumerate(adapters, 1):
                label = type(adapter).__name__
                try:
                    block_result = self._test_block(adapter, int(block_index))
                    global_result = self._test_globals(adapter)
                    results.append(
                        f"{number}:{label} {block_result} {global_result}"
                    )
                except Exception as exc:
                    message = str(exc).replace("\\n", " ").replace("|", "/")
                    if len(message) > 180:
                        message = message[:177] + "..."
                    results.append(
                        f"{number}:{label} FAIL:{type(exc).__name__}:{message}"
                    )
            report = (
                f"H3 LoRA TEST | block={int(block_index)} | "
                + " || ".join(results)
            )
            print("[H3 TEMP TEST] " + report, flush=True)
            return (report,)
        except Exception as exc:
            report = f"H3 LoRA TEST | FAIL:{type(exc).__name__}:{str(exc)[:180]}"
            print("[H3 TEMP TEST] " + report, flush=True)
            return (report,)
