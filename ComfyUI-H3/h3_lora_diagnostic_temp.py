"""Temporary independent H3 LoRA loader/compatibility probe.

This node deliberately bypasses H3LoRALoader and H3LoRALoader_prototype.
It opens the selected safetensors checkpoint itself, tries the supported
adapter implementations, validates the complete checkpoint, and probes
block 0 (plus Mystic global audio targets) on CPU.
"""
from __future__ import annotations

from pathlib import Path

from safetensors import safe_open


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
            keys = sorted(checkpoint.keys())
            metadata = checkpoint.metadata() or {}
            lines = [
                f"FILE: {path.name}",
                f"TENSOR_COUNT: {len(keys)}",
                f"METADATA: {metadata!r}",
                "FIRST_TENSORS:",
            ]
            for key in keys[:16]:
                lines.append(f"  {key} {tuple(checkpoint.get_slice(key).get_shape())}")
            if len(keys) > 16:
                lines.append(f"  ... {len(keys) - 16} more tensors")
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
            for target in ("audio_patch_proj", "final_layer.audio_out"):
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
            return (None, "\n".join(report))

        attempts = (
            (
                "Mystic adapter",
                lambda: H3MysticLoRA(
                    path,
                    strength=float(strength),
                    alpha=float(mystic_alpha),
                    swap_fc1=bool(mystic_swap_fc1_halves),
                ),
            ),
            (
                "Turbo adapter",
                lambda: H3TurboLoRA(
                    path,
                    strength=float(strength),
                    allow_compatible_filename=True,
                ),
            ),
        )

        errors = []
        for label, construct in attempts:
            try:
                adapter = construct()
                report.append(f"{label.upper()}_VALIDATION: PASS")
                report.extend(self._probe_adapter(adapter))
                report.append("RESULT: LOAD AND CPU BLOCK PROBE PASSED")
                print("[H3 TEMP LOAD TEST] " + " | ".join(report), flush=True)
                return (adapter, "\n".join(report))
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                report.append(f"{label.upper()}_VALIDATION: FAIL")
                report.append(f"  {type(exc).__name__}: {exc}")

        report.append("RESULT: NO SUPPORTED ADAPTER COULD LOAD THIS CHECKPOINT")
        print("[H3 TEMP LOAD TEST] " + " | ".join(report), flush=True)
        return (None, "\n".join(report))
