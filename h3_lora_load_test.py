#!/usr/bin/env python3
"""Inspect H3 LoRA checkpoints without assuming the 4-step Turbo schema.

Edit LORA_PATHS in main() and run this file directly from PyCharm.

This is a checkpoint-inspection/structural-compatibility test, not a promise
that every LoRA format can be applied by the current streamed H3 inference
engine. It inventories tensors, pairs common LoRA A/B naming conventions,
infers ranks and checks discovered dimensions against known H3 projections.

Recognized pair-name patterns include:
  *.lora_A[.default].weight / *.lora_B[.default].weight
  *.lora_down[.weight] / *.lora_up[.weight]
  *.lora.down[.weight] / *.lora.up[.weight]
  *.down.weight / *.up.weight

Unknown tensors are reported, never silently discarded. No model, CUDA,
denoising, VAE, or fixed-rank Turbo loader is required.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


# Linear dimensions are (input_width, output_width), derived from the H3
# transformer implementation. A match is evidence of dimensional fit only;
# it does not prove that a tensor targets the corresponding module.
H3_PROJECTIONS = {
    "attention": (5376, 7168),
    "mlp_fc1": (5376, 28672),
    "mlp_fc2": (14336, 5376),
}

PAIR_SUFFIXES = (
    (re.compile(r"^(.*)\.lora_A(?:\.default)?\.weight$"), "A"),
    (re.compile(r"^(.*)\.lora_B(?:\.default)?\.weight$"), "B"),
    (re.compile(r"^(.*)\.lora_down(?:\.weight)?$"), "A"),
    (re.compile(r"^(.*)\.lora_up(?:\.weight)?$"), "B"),
    (re.compile(r"^(.*)\.lora\.down(?:\.weight)?$"), "A"),
    (re.compile(r"^(.*)\.lora\.up(?:\.weight)?$"), "B"),
    (re.compile(r"^(.*)\.down\.weight$"), "A"),
    (re.compile(r"^(.*)\.up\.weight$"), "B"),
)
ALPHA_SUFFIX = re.compile(r"^(.*)\.(?:alpha|lora_alpha)$")


def parse_factor_key(key: str):
    for pattern, side in PAIR_SUFFIXES:
        match = pattern.match(key)
        if match:
            return match.group(1), side
    return None


def shape_of(checkpoint, key):
    return tuple(checkpoint.get_slice(key).get_shape())


def classify_dimensions(a_shape, b_shape):
    if len(a_shape) != 2 or len(b_shape) != 2:
        return "not a pair of matrices"

    rank_a, input_width = a_shape
    output_width, rank_b = b_shape

    if rank_a != rank_b:
        if a_shape[0] == b_shape[0]:
            return "possible transposed/exporter-specific layout"
        return f"rank mismatch (A rank {rank_a}, B rank {rank_b})"

    matches = [
        name for name, (expected_in, expected_out) in H3_PROJECTIONS.items()
        if input_width == expected_in and output_width == expected_out
    ]
    if matches:
        return "dimension match: " + ", ".join(matches)

    return (
        f"rank={rank_a}, input={input_width}, output={output_width}; "
        "does not match a currently catalogued H3 projection"
    )


def summarize_factor_layout(factors, alpha_keys, pair_shapes):
    """Print a compact, heuristic view of layer and projection-name coverage."""
    families = defaultdict(lambda: {"layers": set(), "targets": Counter(), "count": 0})
    namespaces = Counter()
    unparsed_tails = Counter()
    alpha_matches = 0
    target_examples = {}

    for prefix, pair in factors.items():
        parts = prefix.split(".")
        namespaces[parts[0] if parts else "(empty)"] += 1
        if prefix in alpha_keys:
            alpha_matches += 1

        layer_pos = None
        for index in range(len(parts) - 1):
            marker = parts[index].lower()
            if re.fullmatch(r"(?:[a-z0-9_]*)(?:blocks|layers|layer|stages)", marker) and parts[index + 1].isdigit():
                layer_pos = index + 1

        if layer_pos is None:
            unparsed_tails[".".join(parts[-3:])] += 1
            continue

        family = parts[layer_pos - 1]
        layer_id = int(parts[layer_pos])
        target = ".".join(parts[layer_pos + 1:]) or "(no target suffix)"
        if target not in target_examples and prefix in pair_shapes:
            target_examples[target] = (prefix, pair_shapes[prefix])
        group = families[family]
        group["layers"].add(layer_id)
        group["targets"][target] += 1
        group["count"] += 1

    print("\nName/layout coverage (heuristic; based only on tensor-key text):")
    print(f"  Pairs with matching per-prefix alpha tensor: {alpha_matches}/{len(factors)}")
    print("  Top-level namespaces:")
    for name, count in namespaces.most_common(12):
        print(f"    {name}: {count} pairs")

    if families:
        print("  Layer families and target coverage:")
        for family, info in sorted(families.items()):
            layer_ids = sorted(info["layers"])
            if len(layer_ids) <= 16:
                layer_text = ", ".join(map(str, layer_ids))
            else:
                layer_text = (
                    f"{layer_ids[0]}..{layer_ids[-1]} "
                    f"({len(layer_ids)} distinct indices)"
                )
            print(
                f"    {family}: {info['count']} pairs across "
                f"{len(layer_ids)} layer indices [{layer_text}]"
            )
            for target, count in info["targets"].most_common(24):
                print(f"      {target}: {count}")
            remaining = len(info["targets"]) - 24
            if remaining > 0:
                print(f"      ... {remaining} additional target names")
    else:
        print("  No conventional <layer-family>.<numeric-index> pattern detected.")

    # Show one concrete factor-shape example for every distinct projection target.
    # This avoids dumping hundreds of repetitive tensor names while exposing the
    # dimensions needed to assess fused versus separate projection layouts.
    if target_examples:
        print("  Representative target factor shapes:")
        for target, (prefix, shapes) in sorted(target_examples.items()):
            a_key, a_shape, b_key, b_shape = shapes
            print(f"    {target}")
            print(f"      prefix: {prefix}")
            print(f"      A {a_shape} | B {b_shape}")

    if unparsed_tails:
        print("  Prefixes without a recognized layer index (last 3 components):")
        for tail, count in unparsed_tails.most_common(20):
            print(f"    {tail}: {count}")
        remaining = len(unparsed_tails) - 20
        if remaining > 0:
            print(f"    ... {remaining} additional prefix patterns")

        print("  Representative non-layer target factor shapes:")
        for prefix in sorted(factors):
            parts = prefix.split(".")
            has_layer = any(
                re.fullmatch(r"(?:[a-z0-9_]*)(?:blocks|layers|layer|stages)", parts[i].lower())
                and parts[i + 1].isdigit()
                for i in range(len(parts) - 1)
            )
            if not has_layer and prefix in pair_shapes:
                a_key, a_shape, b_key, b_shape = pair_shapes[prefix]
                print(f"    {prefix}")
                print(f"      A {a_shape} | B {b_shape}")


def inspect_file(path: Path, show_details: bool = False, verbose: bool = False) -> bool:
    print("\n" + "=" * 78)
    print(f"CHECKPOINT: {path}")
    print("=" * 78)

    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        keys = list(checkpoint.keys())

        print(f"Tensor count: {len(keys)}")
        if metadata:
            print("Metadata fields:")
            for key in sorted(metadata):
                print(f"  {key} = {metadata[key]}")
        else:
            print("Metadata fields: (none)")

        if show_details:
            print("Metadata detail:")
            if metadata:
                for key in sorted(metadata):
                    print(f"  {key} = {metadata[key]}")
            else:
                print("  (none)")

        factors = defaultdict(dict)
        alpha_keys = {}
        unrecognized = []

        for key in keys:
            parsed = parse_factor_key(key)
            if parsed:
                prefix, side = parsed
                factors[prefix][side] = key
                continue

            alpha_match = ALPHA_SUFFIX.match(key)
            if alpha_match:
                alpha_keys[alpha_match.group(1)] = key
            else:
                unrecognized.append(key)

        paired = 0
        incomplete = 0
        dimension_matches = 0
        ranks = Counter()
        pair_errors = []
        pair_shapes = {}

        if show_details:
            print("\nDiscovered LoRA factors:")
        if not factors:
            print("  No recognized A/B factor naming pattern found.")

        for prefix in sorted(factors):
            pair = factors[prefix]

            if "A" not in pair or "B" not in pair:
                incomplete += 1
                print(
                    f"  INCOMPLETE {prefix}: "
                    f"A={pair.get('A', 'MISSING')} "
                    f"B={pair.get('B', 'MISSING')}"
                )
                continue

            a_key, b_key = pair["A"], pair["B"]
            a_shape = shape_of(checkpoint, a_key)
            b_shape = shape_of(checkpoint, b_key)
            result = classify_dimensions(a_shape, b_shape)
            pair_shapes[prefix] = (a_key, a_shape, b_key, b_shape)
            paired += 1

            if result.startswith("dimension match:"):
                dimension_matches += 1

            if (
                len(a_shape) == 2
                and len(b_shape) == 2
                and a_shape[0] == b_shape[1]
            ):
                ranks[a_shape[0]] += 1

            if show_details:
                alpha_key = alpha_keys.get(prefix)
                alpha_text = "not found"
                if alpha_key:
                    alpha_tensor = checkpoint.get_tensor(alpha_key).float()
                    if (
                        alpha_tensor.numel() == 1
                        and torch.isfinite(alpha_tensor).all()
                    ):
                        alpha_text = (
                            f"{float(alpha_tensor.item()):g} ({alpha_key})"
                        )
                    else:
                        alpha_text = f"INVALID shape/value ({alpha_key})"

                print(f"  {prefix}")
                print(f"    A: {a_key} {a_shape}")
                print(f"    B: {b_key} {b_shape}")
                print(f"    {result}")
                print(f"    alpha: {alpha_text}")

            if len(a_shape) != 2 or len(b_shape) != 2:
                pair_errors.append(f"{prefix}: factors must both be 2D")
            elif a_shape[0] != b_shape[1]:
                pair_errors.append(f"{prefix}: factor ranks do not agree")

        print("\nInventory summary:")
        print(f"  Recognized factor groups: {len(factors)}")
        print(f"  Complete A/B pairs:       {paired}")
        print(f"  Incomplete groups:        {incomplete}")
        print(f"  H3 dimension matches:     {dimension_matches}")
        print(f"  Rank distribution:        {dict(sorted(ranks.items())) or '(none)'}")
        print(f"  Unclassified tensors:     {len(unrecognized)}")

        summarize_factor_layout(factors, alpha_keys, pair_shapes)

        if show_details and unrecognized:
            print("\nUnclassified tensor keys:")
            for key in unrecognized if verbose else unrecognized[:30]:
                print(f"  {key}")
            if not verbose and len(unrecognized) > 30:
                print(
                    f"  ... {len(unrecognized) - 30} more "
                    "(set VERBOSE = True in main())"
                )

        if pair_errors:
            print("\nStructural problems:")
            for error in pair_errors:
                print(f"  ERROR: {error}")

        structural_pass = bool(paired and not incomplete and not pair_errors)
        print(f"  Structural result:       {'PASS' if structural_pass else 'REVIEW'}")

        if show_details:
            print("\nAssessment:")
            if paired and not incomplete and not pair_errors:
                print("  PASS: recognized factor pairs are structurally well-formed.")
            else:
                print("  REVIEW: one or more factor groups are missing or malformed.")

            if dimension_matches:
                print("  Some factor pairs match known H3 projection dimensions.")
            else:
                print("  No factor pair matched the catalogued H3 projection dimensions.")

        return bool(paired and not incomplete and not pair_errors)


def main():
    # Add/remove checkpoint paths here. No command-line arguments needed.
    LORA_PATHS = [
        Path(r"C:\path\to\your\first_lora.safetensors"),
        Path(r"C:\path\to\your\second_lora.safetensors"),
    ]

    # False prints only concise per-checkpoint summaries.
    # True prints every recognized factor pair, including tensor names/shapes.
    SHOW_DETAILS = False

    # Used only when SHOW_DETAILS is True: print all unknown tensor keys.
    VERBOSE = False

    all_passed = True
    inspected = 0

    for path in LORA_PATHS:
        if not path.is_file():
            print(f"ERROR: checkpoint not found: {path}")
            all_passed = False
            continue

        inspected += 1
        try:
            result = inspect_file(path, SHOW_DETAILS, VERBOSE)
            all_passed = result and all_passed
        except Exception as exc:
            print(f"ERROR inspecting {path}: {type(exc).__name__}: {exc}")
            all_passed = False

    print("\n" + "=" * 78)
    if inspected == 0:
        print("OVERALL RESULT: NO CHECKPOINTS INSPECTED")
        print("Edit LORA_PATHS in main() with real .safetensors paths.")
    else:
        print(
            "OVERALL RESULT:",
            "STRUCTURAL PASS" if all_passed else "REVIEW REQUIRED",
        )
    print("Structural inspection is not proof of inference-engine support.")
    print("=" * 78)


if __name__ == "__main__":
    main()
