"""Composition layer for applying multiple MiniMax H3 LoRA adapters together.

Each underlying adapter keeps responsibility for its own checkpoint format,
projection mapping, scaling, and memory-bounded factor loading. This module
only combines their runtime deltas at the shared H3 adapter interface.
"""
from __future__ import annotations


class H3CombinedBlock:
    """Combine the per-block adapters loaded by multiple H3 LoRAs."""

    def __init__(self, blocks):
        self.blocks = tuple(block for block in blocks if block is not None)
        self._print_diagnostics = False
        self.print_diagnostics = False

    @property
    def print_diagnostics(self):
        return self._print_diagnostics

    @print_diagnostics.setter
    def print_diagnostics(self, enabled):
        self._print_diagnostics = bool(enabled)
        for block in getattr(self, "blocks", ()):
            if hasattr(block, "print_diagnostics"):
                block.print_diagnostics = self._print_diagnostics

    def add_qkv(self, x, output):
        for block in self.blocks:
            method = getattr(block, "add_qkv", None)
            if not callable(method):
                raise TypeError(
                    f"{type(block).__name__} does not implement add_qkv()"
                )
            method(x, output)
        return output

    def add_linear(self, name, x, output):
        for block in self.blocks:
            method = getattr(block, "add_linear", None)
            if not callable(method):
                raise TypeError(
                    f"{type(block).__name__} does not implement add_linear()"
                )
            method(name, x, output)
        return output


class H3CombinedGlobal:
    """Combine global projection factors (currently audio input/output)."""

    def __init__(self, factors):
        self.factors = tuple(factor for factor in factors if factor is not None)

    def add(self, x, output):
        for factor in self.factors:
            method = getattr(factor, "add", None)
            if not callable(method):
                raise TypeError(
                    f"{type(factor).__name__} does not implement add()"
                )
            method(x, output)
        return output


class H3LoRAStack:
    """One H3_LORA-compatible object backed by multiple independent adapters."""

    def __init__(self, *adapters):
        flattened = []
        seen = set()

        def append(adapter):
            if adapter is None:
                return
            nested = getattr(adapter, "adapters", None)
            candidates = nested if nested is not None else (adapter,)
            for candidate in candidates:
                if candidate is None or id(candidate) in seen:
                    continue
                if not callable(getattr(candidate, "load_block", None)):
                    raise TypeError(
                        f"{type(candidate).__name__} is not a compatible H3 LoRA adapter"
                    )
                seen.add(id(candidate))
                flattened.append(candidate)

        for adapter in adapters:
            append(adapter)

        if not flattened:
            raise ValueError("H3 LoRA Stack requires at least one connected adapter")

        self.adapters = tuple(flattened)

    def load_block(self, scope, index, device):
        loaded = [
            adapter.load_block(scope, index, device)
            for adapter in self.adapters
        ]
        active = [block for block in loaded if block is not None]
        if not active:
            return None
        if len(active) == 1:
            return active[0]
        return H3CombinedBlock(active)

    def load_global(self, target, device="cpu"):
        loaded = []
        for adapter in self.adapters:
            method = getattr(adapter, "load_global", None)
            if callable(method):
                factor = method(target, device)
                if factor is not None:
                    loaded.append(factor)
        if not loaded:
            return None
        if len(loaded) == 1:
            return loaded[0]
        return H3CombinedGlobal(loaded)


class H3LoRAStackNode:
    """ComfyUI node that combines two H3 LoRA loader outputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_1": ("H3_LORA",),
                "lora_2": ("H3_LORA",),
            }
        }

    RETURN_TYPES = ("H3_LORA",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "stack"
    CATEGORY = "MiniMax H3/Model"
    TITLE = "H3 LoRA Stack"

    def stack(self, lora_1, lora_2):
        return (H3LoRAStack(lora_1, lora_2),)
