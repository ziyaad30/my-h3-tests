"""Rank-16 fused-projection Mystic-style H3 LoRA adapter.

This adapter is deliberately separate from H3TurboLoRA. It reads one
transformer block at a time and optionally keeps the two small audio-head
adapters resident on CPU. The checkpoint's non-standard training metadata is
ignored; alpha is supplied explicitly by the loader node.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors import safe_open

HIDDEN = 5376
ATTENTION = 7168
FFN = 14336
RANK = 16

BLOCK_TARGETS = {
    "attn.qkv_proj": (HIDDEN, 3 * ATTENTION),
    "attn.out_proj": (ATTENTION, HIDDEN),
    "mlp.fc1": (HIDDEN, 2 * FFN),
    "mlp.fc2": (FFN, HIDDEN),
}
GLOBAL_TARGETS = {
    "audio_patch_proj": (32, HIDDEN),
    "final_layer.audio_out": (HIDDEN, 32),
}


class H3MysticFactor:
    def __init__(self, a, b, scale, device):
        self.a = a
        self.b = b
        self.scale = float(scale)
        self.device = torch.device(device)

    @torch.inference_mode()
    def add(self, x, output):
        if x.device != self.device or output.device != self.device:
            raise RuntimeError("Mystic LoRA input/output device mismatch")
        if x.ndim != 2 or x.shape[1] != self.a.shape[1]:
            raise ValueError(
                f"Mystic LoRA input shape {tuple(x.shape)} does not match "
                f"[tokens,{self.a.shape[1]}]"
            )
        delta = torch.matmul(torch.matmul(x, self.a.t()), self.b.t())
        if delta.shape != output.shape:
            raise ValueError(
                f"Mystic LoRA delta {tuple(delta.shape)} != output {tuple(output.shape)}"
            )
        output.add_(delta, alpha=self.scale)
        return output


class H3MysticBlock:
    def __init__(self, factors):
        self.factors = factors
        self.print_diagnostics = False

    @torch.inference_mode()
    def add_qkv(self, x, output):
        factor = self.factors.get("attn.qkv_proj")
        return output if factor is None else factor.add(x, output)

    @torch.inference_mode()
    def add_linear(self, name, x, output):
        target = {
            "out_proj": "attn.out_proj",
            "fc1": "mlp.fc1",
            "fc2": "mlp.fc2",
        }.get(name)
        if target is None:
            raise KeyError(f"Unknown Mystic H3 projection: {name}")
        factor = self.factors.get(target)
        return output if factor is None else factor.add(x, output)


class H3MysticLoRA:
    """Validated rank-16 H3 adapter with block-streamed factor loading."""

    def __init__(
        self,
        path: str | Path,
        strength: float = 1.0,
        alpha: float = 16.0,
        swap_fc1: bool = False,
    ):
        self.path = Path(path)
        self.strength = float(strength)
        self.alpha = float(alpha)
        self.swap_fc1 = bool(swap_fc1)

        if not self.path.is_file():
            raise FileNotFoundError(f"Mystic H3 LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")

        self.scale = self.alpha / RANK * self.strength
        self._validate()

    @staticmethod
    def _prefix(index, target):
        return f"diffusion_model.blocks.{int(index)}.{target}"

    @staticmethod
    def _global_prefix(target):
        return f"diffusion_model.{target}"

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

    def _expected(self):
        prefixes = {}
        for index in range(50):
            for target, (in_width, out_width) in BLOCK_TARGETS.items():
                prefixes[self._prefix(index, target)] = (
                    (RANK, in_width), (out_width, RANK)
                )
        for target, (in_width, out_width) in GLOBAL_TARGETS.items():
            prefixes[self._global_prefix(target)] = (
                (RANK, in_width), (out_width, RANK)
            )
        return prefixes

    def _validate(self):
        expected = self._expected()
        self._factor_keys = {}
        block_pair_count = 0
        global_pair_count = 0
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            used = set()
            for prefix, shapes in expected.items():
                resolved = []
                for side, shape in zip(("A", "B"), shapes):
                    candidates = [
                        prefix + suffix for suffix in self.FACTOR_SUFFIXES[side]
                        if prefix + suffix in actual
                    ]
                    if len(candidates) > 1:
                        raise ValueError(
                            f"Mystic H3 LoRA has ambiguous {side} factors "
                            f"for {prefix}: {candidates}"
                        )
                    if not candidates:
                        resolved.append(None)
                        continue
                    name = candidates[0]
                    actual_shape = tuple(f.get_slice(name).get_shape())
                    if actual_shape != shape:
                        raise ValueError(
                            f"Mystic H3 LoRA shape mismatch for {name}: "
                            f"{actual_shape} != {shape}"
                        )
                    resolved.append(name)
                    used.add(name)

                if resolved == [None, None]:
                    continue
                if None in resolved:
                    raise ValueError(
                        f"Mystic H3 LoRA contains an unpaired A/B factor for {prefix}: "
                        f"{resolved}"
                    )
                self._factor_keys[prefix] = tuple(resolved)
                if prefix.startswith("diffusion_model.blocks."):
                    block_pair_count += 1
                else:
                    global_pair_count += 1

            unexpected = sorted(actual - used)
            if unexpected:
                raise ValueError(
                    "Mystic H3 LoRA contains unsupported extra tensors: "
                    f"{unexpected[:12]}"
                )

        if block_pair_count == 0:
            raise ValueError(
                "Mystic H3 LoRA contains no supported transformer-block adapters."
            )
        print(
            f"[H3 Mystic LoRA] Validated {self.path.name}: "
            f"{block_pair_count} block targets across "
            f"{len({prefix.split('.')[2] for prefix in self._factor_keys if prefix.startswith('diffusion_model.blocks.')})} "
            f"blocks, {global_pair_count} global targets, rank={RANK}, "
            f"alpha={self.alpha:g}, strength={self.strength:g}, "
            f"scale={self.scale:g}, FC1 half-swap={'on' if self.swap_fc1 else 'off'}",
            flush=True,
        )

    def _load_factor(self, prefix, target, device):
        in_width, out_width = (
            BLOCK_TARGETS[target] if target in BLOCK_TARGETS
            else GLOBAL_TARGETS[target]
        )
        try:
            a_name, b_name = self._factor_keys[prefix]
        except KeyError as exc:
            raise KeyError(f"Mystic H3 LoRA target was not validated: {prefix}") from exc
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            a = f.get_tensor(a_name).to(device=device, dtype=torch.float32)
            b = f.get_tensor(b_name).to(device=device, dtype=torch.float32)
        if tuple(a.shape) != (RANK, in_width) or tuple(b.shape) != (out_width, RANK):
            raise RuntimeError(f"Mystic LoRA factors changed after validation: {prefix}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f"Non-finite Mystic LoRA factors: {prefix}")
        if target == "mlp.fc1" and self.swap_fc1:
            first, second = b.chunk(2, dim=0)
            b = torch.cat((second, first), dim=0).contiguous()
        return H3MysticFactor(a.contiguous(), b.contiguous(), self.scale, device)

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device):
        if scope == "token_refiner":
            # This checkpoint contains no token-refiner adapters.
            return None
        if scope != "blocks" or not 0 <= int(index) < 50:
            raise ValueError(f"Unsupported Mystic H3 LoRA block: {scope}/{index}")
        factors = {}
        for target in BLOCK_TARGETS:
            prefix = self._prefix(index, target)
            if prefix in self._factor_keys:
                factors[target] = self._load_factor(prefix, target, device)
        return H3MysticBlock(factors) if factors else None

    @torch.inference_mode()
    def load_global(self, target: str, device="cpu"):
        if target not in GLOBAL_TARGETS:
            raise KeyError(f"Unknown Mystic H3 global target: {target}")
        prefix = self._global_prefix(target)
        if prefix not in self._factor_keys:
            return None
        return self._load_factor(prefix, target, device)


class H3MysticLoRALoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        files = [
            name for name in folder_paths.get_filename_list("loras")
            if name.lower().endswith(".safetensors")
        ]
        if not files:
            files = ["<put Mystic H3 LoRA in models/loras>"]
        return {
            "required": {
                "lora_name": (files,),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01}),
                "alpha": ("FLOAT", {"default": 16.0, "min": 0.001, "max": 128.0, "step": 0.5}),
                "swap_fc1_halves": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("H3_LORA",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "load_lora"
    CATEGORY = "MiniMax H3/Model"
    TITLE = "H3 Mystic LoRA Loader"

    def load_lora(self, lora_name, strength, alpha, swap_fc1_halves):
        import folder_paths
        if lora_name.startswith("<put "):
            raise RuntimeError("No safetensors LoRA found in ComfyUI/models/loras.")
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            raise FileNotFoundError(f"Could not resolve Mystic LoRA: {lora_name}")
        return (H3MysticLoRA(
            path,
            strength=float(strength),
            alpha=float(alpha),
            swap_fc1=bool(swap_fc1_halves),
        ),)
