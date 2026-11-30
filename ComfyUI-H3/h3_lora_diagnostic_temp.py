"""Temporary compact H3 LoRA diagnostic. CPU-only; no denoising or model mutation."""
from __future__ import annotations
import torch


class H3LoRADiagnostic_TEMP:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "diagnose"
    CATEGORY = "MiniMax H3/Temporary"
    TITLE = "TEMP - H3 LoRA Compatibility Test (All Blocks)"
    OUTPUT_NODE = True

    @staticmethod
    def _exercise(block, index):
        cases = (
            ("qkv", "add_qkv", (2, 5376), (2, 21504), None),
            ("out", "add_linear", (2, 7168), (2, 5376), "out_proj"),
            ("fc1", "add_linear", (2, 5376), (2, 28672), "fc1"),
            ("fc2", "add_linear", (2, 14336), (2, 5376), "fc2"),
        )
        passed = []
        generator = torch.Generator(device="cpu").manual_seed(4100 + int(index))
        for label, method_name, in_shape, out_shape, projection in cases:
            x = torch.randn(in_shape, generator=generator, dtype=torch.float32)
            output = torch.zeros(out_shape, dtype=torch.float32)
            method = getattr(block, method_name)
            if projection is None:
                method(x, output)
            else:
                method(projection, x, output)
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(label + "_NONFINITE")
            if not bool(torch.count_nonzero(output).item()):
                raise RuntimeError(label + "_ZERO_DELTA")
            passed.append(label)
        return ",".join(passed)

    @staticmethod
    def _globals(adapter):
        method = getattr(adapter, "load_global", None)
        if not callable(method):
            return "NO_GLOBAL_API"
        passed = []
        generator = torch.Generator(device="cpu").manual_seed(991)
        for target, width_in, width_out in (
            ("audio_patch_proj", 32, 5376),
            ("final_layer.audio_out", 5376, 32),
        ):
            factor = method(target, "cpu")
            if factor is None:
                continue
            x = torch.randn((2, width_in), generator=generator)
            output = torch.zeros((2, width_out), dtype=torch.float32)
            factor.add(x, output)
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError(target + "_NONFINITE")
            if not bool(torch.count_nonzero(output).item()):
                raise RuntimeError(target + "_ZERO_DELTA")
            passed.append(target)
            del factor, x, output
        return ",".join(passed) if passed else "none_present"

    def diagnose(self, model):
        try:
            lora = getattr(model, "h3_lora", None)
            if lora is None:
                return ("FAIL: no H3 LoRA attached to MODEL",)
            adapters = tuple(getattr(lora, "adapters", (lora,)))
            reports = []
            for number, adapter in enumerate(adapters, 1):
                label = type(adapter).__name__
                passed_blocks = []
                failures = []
                for index in range(50):
                    try:
                        block = adapter.load_block("blocks", index, "cpu")
                        if block is None:
                            failures.append(f"{index}:NO_BLOCK")
                            continue
                        result = self._exercise(block, index)
                        passed_blocks.append(index)
                        del block
                    except Exception as exc:
                        message = str(exc).replace("\\n", " ").replace("|", "/")
                        if len(message) > 70:
                            message = message[:67] + "..."
                        failures.append(f"{index}:{type(exc).__name__}:{message}")
                try:
                    global_result = self._globals(adapter)
                except Exception as exc:
                    global_result = f"FAIL:{type(exc).__name__}:{str(exc)[:70]}"
                ranges = []
                if passed_blocks:
                    start = previous = passed_blocks[0]
                    for value in passed_blocks[1:]:
                        if value != previous + 1:
                            ranges.append(f"{start}-{previous}" if start != previous else str(start))
                            start = value
                        previous = value
                    ranges.append(f"{start}-{previous}" if start != previous else str(start))
                block_summary = ",".join(ranges) if ranges else "none"
                fail_summary = ";".join(failures[:4]) if failures else "none"
                if len(failures) > 4:
                    fail_summary += f";+{len(failures)-4} more"
                reports.append(
                    f"{number}:{label} BLOCKS_OK:{len(passed_blocks)}/50[{block_summary}] "
                    f"FAIL:{fail_summary} GLOBAL:{global_result}"
                )
            report = "H3 LoRA TEST | " + " || ".join(reports)
        except Exception as exc:
            report = f"H3 LoRA TEST | FAIL:{type(exc).__name__}:{str(exc)[:160]}"
        print("[H3 TEMP TEST] " + report, flush=True)
        return (report,)
