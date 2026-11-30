"""Temporary CPU-only H3 LoRA checkpoint inspector and adapter diagnostic."""
from __future__ import annotations

import torch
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
            "required": {"model": ("MODEL",)},
            "optional": {"lora_name": (files,)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "diagnose"
    CATEGORY = "MiniMax H3/Temporary"
    TITLE = "TEMP - H3 LoRA Checkpoint Inspector"
    OUTPUT_NODE = True

    @staticmethod
    def _inspect_checkpoint(lora_name):
        import folder_paths
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            raise FileNotFoundError(f"Could not resolve LoRA: {lora_name}")

        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            metadata = f.metadata() or {}
            lines = [
                f"FILE:{lora_name}",
                f"TENSORS:{len(keys)}",
                "METADATA:" + (repr(metadata)[:500] if metadata else "none"),
            ]
            roots = {}
            for key in keys:
                root = key.split(".", 1)[0]
                roots[root] = roots.get(root, 0) + 1
            lines.append("ROOTS:" + ",".join(
                f"{name}={count}" for name, count in sorted(roots.items())
            ))

            # Summarise factor naming and target paths without dumping hundreds of keys.
            suffix_counts = {}
            targets = {}
            block_indices = set()
            for key in keys:
                if "lora" in key.lower() or key.lower().endswith((".up", ".down")):
                    suffix = key.rsplit(".", 1)[-1]
                    suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
                    marker = ".lora_"
                    if marker in key:
                        target = key.split(marker, 1)[0]
                    else:
                        target = key.rsplit(".", 1)[0]
                    targets[target] = targets.get(target, 0) + 1
                import re
                for match in re.finditer(r"(?:blocks|transformer_blocks)\.(\d+)", key):
                    block_indices.add(int(match.group(1)))

            lines.append("FACTOR_SUFFIXES:" + (
                ",".join(f"{k}={v}" for k, v in sorted(suffix_counts.items()))
                if suffix_counts else "none_detected"
            ))
            lines.append(
                "BLOCK_INDICES:" + (
                    f"{min(block_indices)}-{max(block_indices)} ({len(block_indices)} unique)"
                    if block_indices else "none_detected"
                )
            )
            lines.append("TARGET_PATHS:")
            for target, count in sorted(targets.items())[:32]:
                lines.append(f"  {target} [{count} factor(s)]")
            if len(targets) > 32:
                lines.append(f"  ... {len(targets)-32} more target paths")

            lines.append("SAMPLE_TENSORS:")
            for key in keys[:24]:
                lines.append(f"  {key} {tuple(f.get_slice(key).get_shape())}")
            if len(keys) > 24:
                lines.append(f"  ... {len(keys)-24} more tensors")

            # Explicitly show signatures used by the current production detector.
            turbo = any(k.startswith("transformer_blocks.0.attn.to_q.") for k in keys)
            mystic = any(k.startswith("diffusion_model.blocks.0.attn.qkv_proj.") for k in keys)
            lines.append(f"CURRENT_DETECTOR: turbo={turbo}, mystic={mystic}")
            return "\n".join(lines)

    def diagnose(self, model, lora_name=None):
        try:
            if lora_name and not lora_name.startswith("<put H3 LoRA"):
                report = "H3 LORA CHECKPOINT INSPECTION\n" + self._inspect_checkpoint(lora_name)
            else:
                report = "H3 LORA CHECKPOINT INSPECTION\nNo checkpoint selected; showing attached model adapters only."
            lora = getattr(model, "h3_lora", None)
            if lora is None:
                report += "\nATTACHED_MODEL: no H3 LoRA attached"
            else:
                adapters = tuple(getattr(lora, "adapters", (lora,)))
                report += "\nATTACHED_MODEL: " + ",".join(
                    type(adapter).__name__ for adapter in adapters
                )
        except Exception as exc:
            report = f"H3 LORA CHECKPOINT INSPECTION | FAIL:{type(exc).__name__}:{str(exc)[:240]}"
        print("[H3 TEMP TEST] " + report, flush=True)
        return (report,)
