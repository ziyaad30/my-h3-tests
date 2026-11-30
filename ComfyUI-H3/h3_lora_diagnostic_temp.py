"""Temporary independent H3 LoRA checkpoint inventory and compatibility probe.

This node bypasses both production LoRA loader nodes. It prints the complete
recognized tensor inventory, missing factors for discovered blocks, and then
tries the existing Mystic and Turbo adapter validators without modifying them.
"""
from __future__ import annotations

import re
from pathlib import Path

from safetensors import safe_open


BLOCK_TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
GLOBAL_TARGETS = ("audio_patch_proj", "final_layer.audio_out")
FACTOR_SUFFIXES = {
    "A": (
        ".lora_A.default.weight", ".lora_A.weight",
        ".lora_down.weight", ".lora_down",
        ".lora.down.weight", ".lora.down", ".down.weight",
    ),
    "B": (
        ".lora_B.default.weight", ".lora_B.weight",
        ".lora_up.weight", ".lora_up",
        ".lora.up.weight", ".lora.up", ".up.weight",
    ),
}


def _factor_identity(key):
    for side, suffixes in FACTOR_SUFFIXES.items():
        for suffix in suffixes:
            if key.endswith(suffix):
                return key[:-len(suffix)], side
    return None, None


def _missing_ranges(present, total=50):
    missing = sorted(set(range(total)) - set(present))
    if not missing:
        return "none"
    ranges = []
    start = previous = missing[0]
    for value in missing[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


class H3LoRADiagnostic_TEMP:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        files = [
            name for name in folder_paths.get_filename_list("loras")
            if name.lower().endswith(".safetensors")
        ]
        if not files:
            files = ["<put H3 LoRA in models/loras>"]
        return {
            "required": {
                "lora_name": (files,),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01
                }),
                "mystic_alpha": ("FLOAT", {
                    "default": 16.0, "min": 0.001, "max": 128.0, "step": 0.5
                }),
                "mystic_swap_fc1_halves": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("H3_LORA", "STRING")
    RETURN_NAMES = ("adapter", "report")
    FUNCTION = "load_and_probe"
    CATEGORY = "MiniMax H3/Temporary"
    TITLE = "TEMP - Independent H3 LoRA Load Test"
    OUTPUT_NODE = True

    @staticmethod
    def _checkpoint_summary(path):
        path = Path(path)
        with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
            shapes = {
                key: tuple(checkpoint.get_slice(key).get_shape())
                for key in checkpoint.keys()
            }

        lines = [
            f"FILE: {path.name}",
            f"TENSOR_COUNT: {len(shapes)}",
        ]
        blocks = {}
        globals_found = {}
        unclassified = []

        for key, shape in sorted(shapes.items()):
            prefix, side = _factor_identity(key)
            if prefix is None:
                unclassified.append((key, shape))
                continue
            match = re.fullmatch(r"diffusion_model\\.blocks\\.(\\d+)\\.(.+)", prefix)
            if match:
                index, target = int(match.group(1)), match.group(2)
                blocks.setdefault(index, {}).setdefault(target, {})[side] = (key, shape)
                continue
            if prefix.startswith("diffusion_model."):
                target = prefix[len("diffusion_model."):]
                globals_found.setdefault(target, {})[side] = (key, shape)
                continue
            unclassified.append((key, shape))

        lines.append(
            f"BLOCKS_WITH_TENSORS: {len(blocks)}; "
            f"INDICES: {', '.join(map(str, sorted(blocks))) or 'none'}"
        )
        lines.append(f"MISSING_BLOCK_INDICES_0_49: {_missing_ranges(blocks)}")

        for index in sorted(blocks):
            targets = blocks[index]
            lines.append(f"BLOCK {index}:")
            for target in BLOCK_TARGETS:
                factors = targets.get(target, {})
                a = factors.get("A")
                b = factors.get("B")
                a_text = f"{a[0]} {a[1]}" if a else "MISSING"
                b_text = f"{b[0]} {b[1]}" if b else "MISSING"
                lines.append(f"  {target}: A={a_text}; B={b_text}")
            extras = sorted(set(targets) - set(BLOCK_TARGETS))
            for target in extras:
                lines.append(f"  UNEXPECTED TARGET {target}: {targets[target]}")

        lines.append("GLOBAL TARGETS:")
        for target in GLOBAL_TARGETS:
            factors = globals_found.get(target, {})
            a = factors.get("A")
            b = factors.get("B")
            a_text = f"{a[0]} {a[1]}" if a else "MISSING"
            b_text = f"{b[0]} {b[1]}" if b else "MISSING"
            lines.append(f"  {target}: A={a_text}; B={b_text}")

        other_globals = sorted(set(globals_found) - set(GLOBAL_TARGETS))
        for target in other_globals:
            lines.append(f"  UNEXPECTED GLOBAL {target}: {globals_found[target]}")

        lines.append(f"UNCLASSIFIED_TENSORS: {len(unclassified)}")
        for key, shape in unclassified:
            lines.append(f"  {key} {shape}")

        keys = list(shapes)
        return lines, keys

    @staticmethod
    def _probe_adapter(adapter):
        block = adapter.load_block("blocks", 0, "cpu")
        if block is None:
            raise RuntimeError("Adapter returned no transformer block 0.")
        for method in ("add_qkv", "add_linear"):
            if not callable(getattr(block, method, None)):
                raise TypeError(f"Block adapter is missing callable {method}().")

        details = [
            f"ADAPTER_CLASS: {type(adapter).__name__}",
            f"BLOCK_0_CLASS: {type(block).__name__}",
            "BLOCK_0_INTERFACE: load_block + add_qkv + add_linear = PASS",
        ]
        if callable(getattr(adapter, "load_global", None)):
            for target in GLOBAL_TARGETS:
                factor = adapter.load_global(target, device="cpu")
                if not callable(getattr(factor, "add", None)):
                    raise TypeError(f"Global adapter {target} has no callable add().")
                details.append(f"GLOBAL_{target}: load PASS")
        return details

    def load_and_probe(
        self, lora_name, strength, mystic_alpha, mystic_swap_fc1_halves
    ):
        import folder_paths
        from .h3_lora import H3TurboLoRA
        from .h3_mystic_lora import H3MysticLoRA

        if lora_name.startswith("<put "):
            return (None, "FAIL: No safetensors LoRA found in ComfyUI/models/loras.")
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            return (None, f"FAIL: Could not resolve LoRA file: {lora_name}")

        path = Path(path)
        report = ["H3 INDEPENDENT TEMPORARY LORA LOAD TEST"]
        try:
            summary, keys = self._checkpoint_summary(path)
            report.extend(summary)
            report.append(
                "SIGNATURES: "
                f"turbo={any(k.startswith('transformer_blocks.0.attn.to_q.') for k in keys)}, "
                f"mystic={any(k.startswith('diffusion_model.blocks.0.attn.qkv_proj.') for k in keys)}"
            )
        except Exception as exc:
            report.append(f"CHECKPOINT_READ_FAIL: {type(exc).__name__}: {exc}")
            return (None, "\\n".join(report))

        attempts = (
            (
                "Mystic adapter",
                lambda: H3MysticLoRA(
                    path, strength=float(strength), alpha=float(mystic_alpha),
                    swap_fc1=bool(mystic_swap_fc1_halves),
                ),
            ),
            (
                "Turbo adapter",
                lambda: H3TurboLoRA(
                    path, strength=float(strength), allow_compatible_filename=True,
                ),
            ),
        )
        for label, construct in attempts:
            try:
                adapter = construct()
                report.append(f"{label.upper()}_VALIDATION: PASS")
                report.extend(self._probe_adapter(adapter))
                report.append("RESULT: LOAD AND CPU BLOCK PROBE PASSED")
                print("[H3 TEMP LOAD TEST]\\n" + "\\n".join(report), flush=True)
                return (adapter, "\\n".join(report))
            except Exception as exc:
                report.append(f"{label.upper()}_VALIDATION: FAIL")
                report.append(f"  {type(exc).__name__}: {exc}")

        report.append("RESULT: NO SUPPORTED ADAPTER COULD LOAD THIS CHECKPOINT")
        print("[H3 TEMP LOAD TEST]\\n" + "\\n".join(report), flush=True)
        return (None, "\\n".join(report))
