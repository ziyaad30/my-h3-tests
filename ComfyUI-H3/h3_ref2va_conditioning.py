"""Single-block Ref2VA + Turbo LoRA execution diagnostic.

Uses the real Ref2VA GGUF block and the connected H3 Turbo LoRA. No image
preprocessing, VAE work, sampling, or full-model generation is performed.
"""

from __future__ import annotations

import logging
import math

import torch

from .h3_transformer_ops import H3TransformerBlock, read_checkpoint_vector


log = logging.getLogger("MiniMax H3")


class _MeasuredLoRABlock:
    """Measure the actual adapter deltas while the transformer block runs."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.measurements = {}

    @staticmethod
    def _measure(name, before, after):
        delta = after - before
        value = delta.float()
        rms = torch.sqrt(torch.mean(value.square())).item()
        maximum = value.abs().max().item()
        if not math.isfinite(rms) or not math.isfinite(maximum):
            raise FloatingPointError(f"Non-finite LoRA delta in {name}")
        return rms, maximum

    def add_qkv(self, x, output):
        before = output.clone()
        self.adapter.add_qkv(x, output)
        self.measurements["qkv"] = self._measure("qkv", before, output)
        return output

    def add_linear(self, name, x, output):
        before = output.clone()
        self.adapter.add_linear(name, x, output)
        self.measurements[name] = self._measure(name, before, output)
        return output


class H3Ref2VALoRADiagnostic:
    """Execute one real Ref2VA transformer block with the connected Turbo LoRA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ref2va_model": ("H3_REF2VA_MODEL",),
                "lora": ("H3_LORA",),
                "block_index": ("INT", {"default": 0, "min": 0, "max": 49}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run_diagnostic"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA + Turbo LoRA Single-Block Test"

    @torch.inference_mode()
    def run_diagnostic(self, ref2va_model, lora, block_index=0):
        if getattr(ref2va_model, "closed", True):
            raise RuntimeError("Ref2VA model handle is closed or invalid.")
        gguf = getattr(ref2va_model, "gguf", None)
        if gguf is None:
            raise TypeError("Input is not a valid H3 Ref2VA model handle.")
        if not callable(getattr(lora, "load_block", None)):
            raise TypeError("Input does not implement the H3 LoRA block interface.")
        if not 0 <= int(block_index) < 50:
            raise ValueError("Ref2VA transformer block index must be in [0, 49].")

        lock = getattr(ref2va_model, "execution_lock", None)
        if lock is None:
            raise TypeError("Ref2VA model handle has no execution lock.")

        with lock:
            if getattr(ref2va_model, "closed", True) or ref2va_model.gguf is None:
                raise RuntimeError("Ref2VA model was closed before diagnostic execution.")

            # CPU execution deliberately avoids competing with the user's
            # 4-GB GPU workload. Projection weights remain streamed from GGUF.
            block = H3TransformerBlock(
                gguf,
                int(block_index),
                device="cpu",
                row_tile=128,
                token_tile=1,
                query_chunk=1,
                key_chunk=1,
                lora=lora,
            )
            if block.lora is None:
                raise RuntimeError("The selected LoRA supplied no adapter for this block.")

            measured = _MeasuredLoRABlock(block.lora)
            block.lora = measured

            hidden = torch.full((1, 5376), 0.01, dtype=torch.float32)
            modulation = torch.zeros((1, 6, 5376), dtype=torch.float32)
            modulation[:, 2, :] = 0.1
            modulation[:, 5, :] = 0.1
            adaln_indices = torch.zeros((1,), dtype=torch.long)
            positions = torch.zeros((1, 3), dtype=torch.float32)
            inv_freq = read_checkpoint_vector(gguf, "rope.inv_freq")

            output = block(
                hidden,
                modulation,
                adaln_indices,
                positions,
                inv_freq,
            )

            expected = {"qkv", "out_proj", "fc1", "fc2"}
            missing = sorted(expected - set(measured.measurements))
            if missing:
                raise RuntimeError(
                    "Transformer execution did not exercise LoRA targets: "
                    + ", ".join(missing)
                )
            inactive = [
                name for name, (rms, _) in measured.measurements.items()
                if rms <= 0.0
            ]
            if inactive:
                raise RuntimeError(
                    "LoRA produced zero measured deltas for: "
                    + ", ".join(inactive)
                )
            if output.shape != hidden.shape or not torch.isfinite(output).all().item():
                raise FloatingPointError("Ref2VA block output is invalid.")

            lines = [
                "MINIMAX H3 REF2VA + TURBO LORA SINGLE-BLOCK TEST",
                "=" * 68,
                f"Ref2VA checkpoint: {ref2va_model.path}",
                f"LoRA checkpoint: {getattr(lora, 'path', '<adapter>').name if hasattr(getattr(lora, 'path', None), 'name') else getattr(lora, 'path', '<adapter>')}",
                f"LoRA strength: {getattr(lora, 'strength', 'provided by adapter')}",
                f"Transformer block: {int(block_index)} / 49",
                "Execution device: CPU (streamed GGUF projections)",
                f"Input shape: {tuple(hidden.shape)}",
                f"Output shape: {tuple(output.shape)}",
                "",
                "MEASURED NON-ZERO LORA DELTAS",
                "-" * 68,
            ]
            for name in ("qkv", "out_proj", "fc1", "fc2"):
                rms, maximum = measured.measurements[name]
                lines.append(f"{name}: RMS={rms:.8g} | max_abs={maximum:.8g}")
            lines.extend([
                "",
                "PASS: the connected LoRA was loaded for this Ref2VA block.",
                "PASS: the real Ref2VA transformer block executed.",
                "PASS: QKV, attention output, FC1 and FC2 LoRA deltas were applied and measured.",
                "Scope: one synthetic token through one transformer block; no full generation.",
            ])

            report = "\n".join(lines)
            log.info(
                "Ref2VA Turbo LoRA diagnostic passed for block %d using %s",
                int(block_index),
                getattr(lora, "path", "<adapter>"),
            )
            return (report,)
