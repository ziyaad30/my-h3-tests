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

            # Use identical synthetic inputs for an unadapted baseline and
            # the connected LoRA block. This measures the LoRA's net effect
            # on the actual transformer-block output, not only its projection
            # adapter tensors.
            hidden = torch.full((1, 5376), 0.01, dtype=torch.float32)
            modulation = torch.zeros((1, 6, 5376), dtype=torch.float32)
            modulation[:, 2, :] = 0.1
            modulation[:, 5, :] = 0.1
            adaln_indices = torch.zeros((1,), dtype=torch.long)
            positions = torch.zeros((1, 3), dtype=torch.float32)
            inv_freq = read_checkpoint_vector(gguf, "rope.inv_freq")

            # CPU execution deliberately avoids competing with the user's
            # 4-GB GPU workload. Projection weights remain streamed from GGUF.
            baseline_block = H3TransformerBlock(
                gguf,
                int(block_index),
                device="cpu",
                row_tile=128,
                token_tile=1,
                query_chunk=1,
                key_chunk=1,
                lora=None,
            )
            baseline_output = baseline_block(
                hidden.clone(),
                modulation.clone(),
                adaln_indices.clone(),
                positions.clone(),
                inv_freq.clone(),
            )
            if (
                baseline_output.shape != hidden.shape
                or not torch.isfinite(baseline_output).all().item()
            ):
                raise FloatingPointError("Unadapted Ref2VA block output is invalid.")
            baseline_output_rms = torch.sqrt(
                baseline_output.float().square().mean()
            ).item()
            if not math.isfinite(baseline_output_rms):
                raise FloatingPointError("Unadapted Ref2VA block RMS is non-finite.")
            del baseline_block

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
            connected_strength = float(getattr(lora, "strength", 1.0))
            if not math.isfinite(connected_strength) or connected_strength <= 0.0:
                raise ValueError(
                    "The connected LoRA strength must be greater than zero "
                    "for a meaningful gain sweep."
                )

            # Sweep relative to the connected loader strength. Reuse the
            # already-loaded factors and scale their contribution linearly;
            # no repeated safetensors reads or extra model copies are needed.
            sweep = (0.5, 1.0, 1.5, 2.0)
            base_scales = dict(block.lora.adapter.scales)
            sweep_results = []
            output = None
            for multiplier in sweep:
                effective_strength = connected_strength * multiplier
                block.lora.adapter.scales = {
                    name: value * multiplier
                    for name, value in base_scales.items()
                }
                measured.measurements.clear()
                current_output = block(
                    hidden.clone(),
                    modulation.clone(),
                    adaln_indices.clone(),
                    positions.clone(),
                    inv_freq.clone(),
                )
                if (
                    current_output.shape != hidden.shape
                    or not torch.isfinite(current_output).all().item()
                ):
                    raise FloatingPointError(
                        f"Ref2VA block output is invalid at LoRA strength "
                        f"{effective_strength:g}."
                    )

                output_delta = current_output.float() - baseline_output.float()
                delta_rms = torch.sqrt(output_delta.square().mean()).item()
                delta_max = output_delta.abs().max().item()
                baseline_rms = torch.sqrt(
                    baseline_output.float().square().mean()
                ).item()
                current_rms = torch.sqrt(
                    current_output.float().square().mean()
                ).item()
                relative_delta = (
                    100.0 * delta_rms / max(baseline_rms, 1e-12)
                )
                if (
                    not math.isfinite(delta_rms)
                    or not math.isfinite(delta_max)
                    or delta_rms <= 0.0
                ):
                    raise FloatingPointError(
                        f"LoRA strength {effective_strength:g} produced no "
                        "finite, non-zero final block-output change."
                    )

                expected = {"qkv", "out_proj", "fc1", "fc2"}
                missing = sorted(expected - set(measured.measurements))
                if missing:
                    raise RuntimeError(
                        f"Transformer execution at strength {effective_strength:g} "
                        "did not exercise LoRA targets: " + ", ".join(missing)
                    )
                inactive = [
                    name for name, (rms, _) in measured.measurements.items()
                    if rms <= 0.0
                ]
                if inactive:
                    raise RuntimeError(
                        f"LoRA produced zero adapter deltas at strength "
                        f"{effective_strength:g}: " + ", ".join(inactive)
                    )

                sweep_results.append({
                    "multiplier": multiplier,
                    "strength": effective_strength,
                    "output": current_output,
                    "output_rms": current_rms,
                    "delta_rms": delta_rms,
                    "delta_max": delta_max,
                    "relative_delta": relative_delta,
                    "measurements": dict(measured.measurements),
                })
                output = current_output

            # Restore the exact scale of the connected loader after the sweep.
            block.lora.adapter.scales = base_scales
            selected = next(
                result for result in sweep_results
                if math.isclose(result["multiplier"], 1.0)
            )
            output = selected["output"]
            output_rms = selected["output_rms"]
            output_delta_rms = selected["delta_rms"]
            output_delta_max = selected["delta_max"]
            relative_output_delta = selected["relative_delta"]
            measured.measurements = selected["measurements"]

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
                f"Unadapted output RMS: {baseline_output_rms:.8g}",
                "",
                "LORA STRENGTH SWEEP (same block and identical inputs)",
                "-" * 68,
                *[
                    (
                        f"strength={item['strength']:.4g} "
                        f"({item['multiplier']:.2f}x connected): "
                        f"output_RMS={item['output_rms']:.8g} | "
                        f"delta_RMS={item['delta_rms']:.8g} | "
                        f"delta_max_abs={item['delta_max']:.8g} | "
                        f"delta_vs_baseline={item['relative_delta']:.6f}%"
                    )
                    for item in sweep_results
                ],
                "",
                f"Connected-strength output RMS: {output_rms:.8g}",
                f"Connected-strength net output delta RMS: {output_delta_rms:.8g}",
                f"Connected-strength net output delta max_abs: {output_delta_max:.8g}",
                f"Connected-strength net output delta / baseline RMS: {relative_output_delta:.6f}%",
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
                "PASS: the real Ref2VA transformer block executed with and without LoRA.",
                "PASS: QKV, attention output, FC1 and FC2 LoRA deltas were applied and measured.",
                "PASS: all four non-zero strengths changed the final block output versus the unadapted baseline.",
                "PASS: LoRA gain was measured at 0.5x, 1.0x, 1.5x and 2.0x the connected strength.",
                "Scope: one synthetic token through one transformer block; no full generation.",
            ])

            report = "\n".join(lines)
            log.info(
                "Ref2VA Turbo LoRA diagnostic passed for block %d using %s",
                int(block_index),
                getattr(lora, "path", "<adapter>"),
            )
            return (report,)


class H3Ref2VAImageReferenceEncode:
    """Wrap an already-resized ComfyUI IMAGE as a Ref2VA reference block.

    Image sizing is intentionally delegated to the existing MiniMax H3 Size
    node and ComfyUI resize nodes. This node performs VAE encoding only.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vae": ("VAE",),
            }
        }

    RETURN_TYPES = ("H3_REF2VA_REFS", "STRING")
    RETURN_NAMES = ("reference_blocks", "report")
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Image Reference Encode"

    @torch.inference_mode()
    def encode(self, image, vae):
        if not isinstance(image, torch.Tensor):
            raise TypeError("Ref2VA image input must be a ComfyUI IMAGE tensor.")
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
            raise ValueError(
                "Expected an already-resized IMAGE [batch,height,width,channels>=3]; "
                f"received {tuple(image.shape)}"
            )

        height, width = int(image.shape[1]), int(image.shape[2])
        if width % 32 or height % 32:
            raise ValueError(
                f"Image dimensions must already be multiples of 32; got {width}x{height}. "
                "Use MiniMax H3 Size and a ComfyUI resize node before this encoder."
            )

        latent = vae.encode(image[:1, :, :, :3])
        if not isinstance(latent, torch.Tensor):
            raise TypeError(
                "The supplied VAE returned a non-tensor latent: "
                f"{type(latent).__name__}"
            )
        if latent.numel() == 0 or not torch.isfinite(latent).all().item():
            raise FloatingPointError(
                "Ref2VA image VAE encoding returned an empty or non-finite latent."
            )

        block = {
            "kind": "image",
            "latent_h": height // 16,
            "latent_w": width // 16,
            "latent": latent,
        }
        report = "\n".join([
            "MINIMAX H3 REF2VA IMAGE REFERENCE ENCODE",
            "=" * 64,
            f"Input image: {width} x {height} (used unchanged)",
            f"VAE latent shape: {tuple(latent.shape)}",
            f"VAE latent dtype: {latent.dtype}",
            f"Reference latent grid: {block['latent_h']} x {block['latent_w']}",
            f"Latent finite: {torch.isfinite(latent).all().item()}",
            "",
            "No resizing or dimension calculation was performed.",
            "Sizing is expected from MiniMax H3 Size and ComfyUI resize nodes.",
        ])
        log.info(
            "Ref2VA image reference encoded without resizing: %dx%d -> %s",
            width, height, tuple(latent.shape),
        )
        return ([block], report)


class H3Ref2VALoRADepthProfile(H3Ref2VALoRADiagnostic):
    """Measure the connected Turbo LoRA at early, middle, and final depth."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ref2va_model": ("H3_REF2VA_MODEL",),
                "lora": ("H3_LORA",),
            }
        }

    FUNCTION = "run_profile"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA + Turbo LoRA Depth Profile"

    @torch.inference_mode()
    def run_profile(self, ref2va_model, lora):
        reports = []
        for block_index in (0, 24, 49):
            report = super().run_diagnostic(
                ref2va_model,
                lora,
                block_index=block_index,
            )[0]
            reports.append(report)
        return ("\n\n".join(reports),)



class H3Ref2VALoRATailChainDiagnostic:
    """Compare baseline and adapted execution across consecutive tail blocks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ref2va_model": ("H3_REF2VA_MODEL",),
                "lora": ("H3_LORA",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run_chain"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA + Turbo LoRA Tail-Chain Test (Blocks 47-49)"

    @torch.inference_mode()
    def run_chain(self, ref2va_model, lora):
        if getattr(ref2va_model, "closed", True):
            raise RuntimeError("Ref2VA model handle is closed or invalid.")
        gguf = getattr(ref2va_model, "gguf", None)
        if gguf is None:
            raise TypeError("Input is not a valid H3 Ref2VA model handle.")
        if not callable(getattr(lora, "load_block", None)):
            raise TypeError("Input does not implement the H3 LoRA block interface.")

        lock = getattr(ref2va_model, "execution_lock", None)
        if lock is None:
            raise TypeError("Ref2VA model handle has no execution lock.")

        with lock:
            if getattr(ref2va_model, "closed", True) or ref2va_model.gguf is None:
                raise RuntimeError("Ref2VA model was closed before diagnostic execution.")

            seed = torch.full((1, 5376), 0.01, dtype=torch.float32)
            modulation = torch.zeros((1, 6, 5376), dtype=torch.float32)
            modulation[:, 2, :] = 0.1
            modulation[:, 5, :] = 0.1
            adaln_indices = torch.zeros((1,), dtype=torch.long)
            positions = torch.zeros((1, 3), dtype=torch.float32)
            inv_freq = read_checkpoint_vector(gguf, "rope.inv_freq")

            # First execute the same consecutive tail blocks without LoRA.
            baseline_hidden = seed.clone()
            baseline_outputs = {}
            for index in (47, 48, 49):
                block = H3TransformerBlock(
                    gguf, index, device="cpu", row_tile=128,
                    token_tile=1, query_chunk=1, key_chunk=1, lora=None,
                )
                baseline_hidden = block(
                    baseline_hidden, modulation.clone(), adaln_indices.clone(),
                    positions.clone(), inv_freq.clone(),
                )
                if baseline_hidden.shape != seed.shape or not torch.isfinite(baseline_hidden).all().item():
                    raise FloatingPointError(f"Baseline tail block {index} output is invalid.")
                baseline_outputs[index] = baseline_hidden.clone()
                del block

            # Replay the exact same seed through the same blocks with LoRA.
            adapted_hidden = seed.clone()
            adapted_measurements = {}
            adapted_outputs = {}
            for index in (47, 48, 49):
                block = H3TransformerBlock(
                    gguf, index, device="cpu", row_tile=128,
                    token_tile=1, query_chunk=1, key_chunk=1, lora=lora,
                )
                if block.lora is None:
                    raise RuntimeError(f"The connected LoRA supplied no adapter for block {index}.")
                measured = _MeasuredLoRABlock(block.lora)
                block.lora = measured
                adapted_hidden = block(
                    adapted_hidden, modulation.clone(), adaln_indices.clone(),
                    positions.clone(), inv_freq.clone(),
                )
                if adapted_hidden.shape != seed.shape or not torch.isfinite(adapted_hidden).all().item():
                    raise FloatingPointError(f"LoRA tail block {index} output is invalid.")

                missing = {"qkv", "out_proj", "fc1", "fc2"} - set(measured.measurements)
                if missing:
                    raise RuntimeError(
                        f"Block {index} did not exercise LoRA targets: {', '.join(sorted(missing))}"
                    )
                adapted_measurements[index] = dict(measured.measurements)
                adapted_outputs[index] = adapted_hidden.clone()
                del block

            strength = float(getattr(lora, "strength", 1.0))
            if not math.isfinite(strength) or strength <= 0:
                raise ValueError("Connected LoRA strength must be finite and greater than zero.")

            lines = [
                "MINIMAX H3 REF2VA + TURBO LORA THREE-BLOCK TAIL-CHAIN TEST",
                "=" * 68,
                f"Ref2VA checkpoint: {ref2va_model.path}",
                f"LoRA checkpoint: {getattr(lora, 'path', '<adapter>')}",
                f"LoRA strength: {strength:g}",
                "Transformer blocks: 47 -> 48 -> 49",
                "Execution device: CPU (streamed GGUF projections)",
                f"Seed input shape: {tuple(seed.shape)}",
                "",
                "BASELINE VS ADAPTED OUTPUT AT EACH CONSECUTIVE BLOCK",
                "-" * 68,
            ]
            for index in (47, 48, 49):
                base = baseline_outputs[index].float()
                adapted = adapted_outputs[index].float()
                delta = adapted - base
                base_rms = torch.sqrt(base.square().mean()).item()
                adapted_rms = torch.sqrt(adapted.square().mean()).item()
                delta_rms = torch.sqrt(delta.square().mean()).item()
                delta_max = delta.abs().max().item()
                if not all(math.isfinite(v) for v in (base_rms, adapted_rms, delta_rms, delta_max)):
                    raise FloatingPointError(f"Non-finite comparison at tail block {index}.")
                lines.extend([
                    f"Block {index}: baseline_RMS={base_rms:.8g} | adapted_RMS={adapted_rms:.8g}",
                    f"          chain_delta_RMS={delta_rms:.8g} | delta_max_abs={delta_max:.8g} | delta_vs_baseline={100.0 * delta_rms / max(base_rms, 1e-12):.6f}%",
                    "          adapter deltas: " + " | ".join(
                        f"{name}={adapted_measurements[index][name][0]:.8g}"
                        for name in ("qkv", "out_proj", "fc1", "fc2")
                    ),
                ])

            final_delta = adapted_outputs[49].float() - baseline_outputs[49].float()
            final_delta_rms = torch.sqrt(final_delta.square().mean()).item()
            if final_delta_rms <= 0 or not math.isfinite(final_delta_rms):
                raise FloatingPointError("The adapted three-block tail chain produced no finite output change.")

            lines.extend([
                "",
                "PASS: baseline and LoRA paths used the same synthetic seed and consecutive blocks.",
                "PASS: LoRA adapters were exercised at blocks 47, 48 and 49.",
                "PASS: the final comparison includes propagated changes from earlier blocks in this three-block chain.",
                "Scope: three consecutive tail blocks from a synthetic seed; not a full 50-block model pass or generation.",
            ])
            log.info("Ref2VA Turbo LoRA three-block tail-chain diagnostic passed at strength %.4g", strength)
            return ("\n".join(lines),)



class H3Ref2VAImageReferencePackingTest:
    """Validate Ref2VA image-reference rows in the packed target sequence."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "reference_blocks": ("H3_REF2VA_REFS",),
                "width": ("INT", {"default": 1152, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 640, "min": 32, "max": 4096, "step": 32}),
                "frames": ("INT", {"default": 22, "min": 5, "max": 1000, "step": 17}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run_test"
    CATEGORY = "MiniMax H3/Ref2VA"
    TITLE = "H3 Ref2VA Image Reference Packed-Sequence Test"

    @staticmethod
    def _spatial_grid(latent_h, latent_w):
        sqrt_area = math.sqrt(latent_h * latent_w)

        def axis(dim):
            ratio = dim / sqrt_area
            count = dim // 2
            return (
                torch.arange(count, dtype=torch.float64) * (ratio / count)
                + (1.0 - ratio) / 2.0
            ) * 32.0

        h_axis, w_axis = axis(latent_h), axis(latent_w)
        hh, ww = torch.meshgrid(h_axis, w_axis, indexing="ij")
        return torch.stack((hh.reshape(-1), ww.reshape(-1)), dim=-1), w_axis

    @torch.inference_mode()
    def run_test(self, conditioning, reference_blocks, width, height, frames, fps):
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise TypeError("Expected non-empty H3 CONDITIONING.")
        entry = conditioning[0]
        if not isinstance(entry, (list, tuple)) or not entry:
            raise TypeError("Malformed CONDITIONING entry.")
        text = entry[0]
        if (
            not isinstance(text, torch.Tensor)
            or text.ndim != 3
            or text.shape[0] != 1
            or text.shape[2] != 5120
            or text.shape[1] < 1
        ):
            shape = tuple(text.shape) if isinstance(text, torch.Tensor) else type(text).__name__
            raise ValueError(f"Expected text conditioning [1, tokens, 5120], got {shape}")
        if not bool(torch.isfinite(text).all().item()):
            raise FloatingPointError("Text conditioning contains NaN or Inf.")
        if not isinstance(reference_blocks, (list, tuple)) or not reference_blocks:
            raise ValueError("At least one encoded image reference is required.")
        if len(reference_blocks) > 9:
            raise ValueError("Ref2VA supports at most 9 image references.")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Target width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Target frames must be 5 + 17*n (for example 5, 22, 39).")
        if not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError("FPS must be positive and finite.")

        target_h, target_w = height // 16, width // 16
        if target_h % 2 or target_w % 2:
            raise ValueError("Target latent dimensions must be even.")
        target_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        audio_t = round(frames / float(fps) * 40.0)
        if audio_t < 1:
            raise ValueError("Target audio latent length is invalid.")

        text_count = int(text.shape[1])
        reference_layout = []
        reference_video_rows = 0
        rotary_time = float(text_count)
        for index, block in enumerate(reference_blocks):
            if not isinstance(block, dict) or block.get("kind") != "image":
                raise TypeError(
                    f"Reference {index + 1} is not an encoded image block; "
                    "this test currently covers image references only."
                )
            latent = block.get("latent")
            latent_h, latent_w = block.get("latent_h"), block.get("latent_w")
            if not isinstance(latent, torch.Tensor):
                raise TypeError(f"Reference {index + 1} has no tensor latent.")
            if (
                not isinstance(latent_h, int)
                or not isinstance(latent_w, int)
                or latent_h <= 0
                or latent_w <= 0
                or latent_h % 2
                or latent_w % 2
            ):
                raise ValueError(f"Reference {index + 1} has invalid latent grid.")
            expected = (1, 24, 1, latent_h, latent_w)
            if tuple(latent.shape) != expected:
                raise ValueError(
                    f"Reference {index + 1} latent shape must be {expected}; "
                    f"got {tuple(latent.shape)}."
                )
            if not bool(torch.isfinite(latent).all().item()):
                raise FloatingPointError(f"Reference {index + 1} latent contains NaN or Inf.")
            rows = (latent_h // 2) * (latent_w // 2)
            reference_layout.append({
                "index": index + 1,
                "rows": rows,
                "rotary_time": rotary_time,
                "latent_h": latent_h,
                "latent_w": latent_w,
            })
            reference_video_rows += rows
            # An image reference occupies exactly one rotary-time slot.
            rotary_time += 1.0

        target_audio_rows = audio_t * 2
        target_video_rows = target_t * (target_h // 2) * (target_w // 2)
        sequence_length = (
            text_count + reference_video_rows + target_audio_rows + target_video_rows
        )

        # Materialize the same packed positional layout used by Ref2VA:
        # [text | ordered image references | target audio | target video].
        position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
        position_ids[:text_count, 0] = torch.arange(text_count, dtype=torch.float64)
        cursor = text_count
        for item in reference_layout:
            grid, _ = self._spatial_grid(item["latent_h"], item["latent_w"])
            count = item["rows"]
            position_ids[cursor:cursor + count, 0] = item["rotary_time"]
            position_ids[cursor:cursor + count, 1:] = grid
            cursor += count

        target_grid, target_width_axis = self._spatial_grid(target_h, target_w)
        audio_start = cursor
        audio_end = audio_start + target_audio_rows
        audio_times = rotary_time + torch.arange(audio_t, dtype=torch.float64)
        position_ids[audio_start:audio_end, 0] = audio_times.repeat(2)
        position_ids[audio_start:audio_end, 2] = torch.cat((
            torch.full((audio_t,), float(target_width_axis[0]), dtype=torch.float64),
            torch.full((audio_t,), float(target_width_axis[-1]), dtype=torch.float64),
        ))

        video_start = audio_end
        frame_spans = [
            (5.0 / 3.0) * (1, 4, 4, 4, 4)[i % 5]
            for i in range(target_t)
        ]
        frame_times = rotary_time + torch.cat((
            torch.zeros(1, dtype=torch.float64),
            torch.tensor(frame_spans[:-1], dtype=torch.float64).cumsum(0),
        ))
        position_ids[video_start:, 0] = frame_times.repeat_interleave(target_grid.shape[0])
        position_ids[video_start:, 1:] = target_grid.repeat(target_t, 1)

        tags = torch.empty(sequence_length, dtype=torch.long)
        tags[:text_count] = 1
        tags[text_count:audio_start] = 0
        tags[audio_start:audio_end] = 2
        tags[video_start:] = 0

        if cursor != audio_start or video_start + target_video_rows != sequence_length:
            raise RuntimeError("Ref2VA packed row boundaries are inconsistent.")
        if position_ids.shape != (sequence_length, 3):
            raise RuntimeError("Ref2VA position-id shape is inconsistent.")
        if not bool(torch.isfinite(position_ids).all().item()):
            raise FloatingPointError("Ref2VA position IDs contain NaN or Inf.")
        if tags.shape != (sequence_length,):
            raise RuntimeError("Ref2VA modality-tag count is inconsistent.")

        lines = [
            "MINIMAX H3 REF2VA IMAGE REFERENCE PACKED-SEQUENCE TEST",
            "=" * 66,
            f"Text tokens: {text_count}",
            f"Image references: {len(reference_layout)}",
        ]
        for item in reference_layout:
            lines.append(
                f"Reference {item['index']}: latent grid={item['latent_h']}x{item['latent_w']} | "
                f"packed rows={item['rows']} | rotary time={item['rotary_time']:g}"
            )
        lines.extend([
            f"Target: {width}x{height}, {frames} frames at {fps:g} FPS",
            f"Target video latent grid: {target_h}x{target_w}x{target_t}",
            f"Target audio latent length: {audio_t}",
            f"Packed order: text [{0}:{text_count}] | image references "
            f"[{text_count}:{audio_start}] | target audio [{audio_start}:{audio_end}] | "
            f"target video [{video_start}:{sequence_length}]",
            f"Total packed rows: {sequence_length}",
            f"Position IDs: {tuple(position_ids.shape)} ({position_ids.dtype})",
            f"Modality tags: {tuple(tags.shape)}",
            f"All positions finite: {bool(torch.isfinite(position_ids).all().item())}",
            "",
            "PASS: encoded image-reference latent geometry is valid.",
            "PASS: image references occupy ordered conditioning rows before target audio/video.",
            "PASS: each image reference advances the shared rotary clock by one slot.",
            "PASS: target audio and video rows follow the reference blocks.",
            "Scope: image-reference packing/layout only; no transformer denoising or generation.",
        ])
        log.info(
            "Ref2VA image-reference packed layout validated: %d references, %d rows",
            len(reference_layout), sequence_length,
        )
        return ("\n".join(lines),)
