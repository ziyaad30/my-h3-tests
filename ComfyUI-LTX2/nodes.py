"""ComfyUI entry nodes for the LTX-2 experiment."""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict

import folder_paths

from .gguf_inspect import GGUFReader


def _list_diffusion_gguf_files():
    """List GGUFs directly from diffusion-model folders, independent of extension filters."""
    found = set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if filename.lower().endswith(".gguf"):
                    relative = os.path.relpath(os.path.join(current, filename), root)
                    found.add(relative.replace("\\", "/"))
    return sorted(found, key=str.casefold)


def _resolve_diffusion_gguf(checkpoint):
    """Resolve a dropdown-relative GGUF path without relying on extension filtering."""
    for root in folder_paths.get_folder_paths("diffusion_models"):
        root_abs = os.path.abspath(root)
        candidate = os.path.abspath(os.path.join(root_abs, checkpoint))
        try:
            if os.path.commonpath((root_abs, candidate)) != root_abs:
                continue
        except ValueError:
            continue
        if os.path.isfile(candidate) and candidate.lower().endswith(".gguf"):
            return candidate
    raise FileNotFoundError(
        f"GGUF not found in ComfyUI diffusion-model folders: {checkpoint}"
    )


def _structure_report(reader, max_samples=3):
    """Summarize transformer layout from tensor names and shapes; never load tensor payloads."""
    tensors = reader.tensors
    block_members = defaultdict(list)
    outside = []
    for name, dims, kind, _offset in tensors:
        match = re.search(r"(?:^|\.)transformer_blocks\.(\d+)\.(.*)", name)
        if match:
            block_members[int(match.group(1))].append((name, dims, kind, match.group(2)))
        else:
            outside.append((name, dims, kind))

    block_ids = sorted(block_members)
    modality_blocks = Counter()
    categories = {
        "ATTENTION": ("attn", "attention", "to_q", "to_k", "to_v", "to_out", "q_proj", "k_proj", "v_proj"),
        "FEED-FORWARD": ("feed_forward", "feedforward", ".ff", "mlp", "fc1", "fc2", "gate_proj", "up_proj", "down_proj"),
        "MODULATION/NORM": ("scale_shift", "adaln", "ada_ln", "norm"),
        "PROJECTIONS": ("proj_in", "proj_out", "patch", "embed", "connector"),
    }
    category_items = defaultdict(list)
    category_counts = Counter()
    branch_counts = Counter()

    for block_id in block_ids:
        members = block_members[block_id]
        names = " ".join(item[0].lower() for item in members)
        has_audio = "audio" in names
        has_video = "video" in names
        if has_audio and has_video:
            modality_blocks["mixed"] += 1
        elif has_audio:
            modality_blocks["audio"] += 1
        elif has_video:
            modality_blocks["video"] += 1
        else:
            modality_blocks["shared/unspecified"] += 1

        for name, dims, kind, suffix in members:
            low = suffix.lower()
            branch = "audio" if "audio" in low else ("video" if "video" in low else "shared")
            branch_counts[branch] += 1
            for category, needles in categories.items():
                if any(needle in low for needle in needles):
                    category_counts[category] += 1
                    if len(category_items[category]) < max_samples:
                        category_items[category].append((name, dims, kind))
                    break

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 002 | tensors: {len(tensors)} | transformer blocks: {len(block_ids)}",
        f"BLOCK INDEX RANGE: {block_ids[0]}..{block_ids[-1]}" if block_ids else "BLOCKS: none detected",
        "BLOCK CLASSIFICATION: " + ", ".join(
            f"{key}={modality_blocks[key]}" for key in ("audio", "video", "mixed", "shared/unspecified")
            if modality_blocks[key]
        ),
        "TENSOR BRANCH COUNTS: " + ", ".join(
            f"{key}={branch_counts[key]}" for key in ("audio", "video", "shared")
        ),
    ]

    for key in ("general.architecture", "general.file_type"):
        if key in reader.metadata:
            lines.append(f"{key}: {reader.metadata[key]}")
    ltx_metadata = [(key, value) for key, value in reader.metadata.items()
                    if key.startswith("ltxv.")]
    for key, value in ltx_metadata[:12]:
        lines.append(f"{key}: {value}")

    lines.append("CATEGORY COUNTS: " + ", ".join(
        f"{key}={category_counts[key]}" for key in categories if category_counts[key]
    ))
    for category in categories:
        samples = category_items.get(category, [])
        if samples:
            lines.append(f"{category} SAMPLES:")
            for name, dims, kind in samples:
                lines.append(f"  {name} {list(dims)} {reader_type_name(kind)}")

    top_level = [item for item in outside if "." not in item[0]]
    lines.append(f"NON-BLOCK TENSORS: {len(outside)} (top-level names: {len(top_level)})")
    for name, dims, kind in top_level[:8]:
        lines.append(f"  {name} {list(dims)} {reader_type_name(kind)}")
    return "\n".join(lines)


def reader_type_name(kind):
    from .gguf_inspect import GGML_TYPES
    return GGML_TYPES.get(kind, f"TYPE_{kind}")


class LTX2GGUFInspect:
    @classmethod
    def INPUT_TYPES(cls):
        gguf_files = _list_diffusion_gguf_files()
        if not gguf_files:
            gguf_files = ["<no .gguf files found in diffusion_models>"]
        return {
            "required": {
                "checkpoint": (gguf_files, {
                    "tooltip": "Select an LTX-2 GGUF from models/diffusion_models."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    CATEGORY = "LTX-2/Diagnostics"
    OUTPUT_NODE = True

    def inspect(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = reader.report(max_tensors=12)
        print("[LTX-2 TEST 001] GGUF header inspection passed")
        print(f"[LTX-2 TEST 001] {len(reader.tensors)} tensors | GGUF v{reader.version}")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2StructureInspect(LTX2GGUFInspect):
    RETURN_NAMES = ("structure_report",)
    FUNCTION = "inspect_structure"

    def inspect_structure(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _structure_report(reader)
        print("[LTX-2 TEST 002] Transformer structure inspection passed")
        block_count = len({int(match.group(1)) for tensor in reader.tensors if (match := re.search(r"(?:^|\.)transformer_blocks\.(\d+)\.", tensor[0]))})
        print(f"[LTX-2 TEST 002] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}


def _inventory_report(reader):
    """Report exact per-block tensor paths and shape frequencies without reading weights."""
    block_re = re.compile(r"^(.*?transformer_blocks)\\.(\\d+)\\.(.+)$")
    path_counts = Counter()
    path_shapes = defaultdict(Counter)
    module_counts = Counter()
    shape_counts = Counter()
    outside = []

    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if not match:
            outside.append((name, dims, kind))
            continue
        suffix = match.group(3)
        normalized = re.sub(r"(^|\\.)\\d+(?=\\.)", r"\\1#", suffix)
        path_counts[normalized] += 1
        path_shapes[normalized][(dims, kind)] += 1
        module_counts[suffix.split(".", 1)[0]] += 1
        shape_counts[(dims, kind)] += 1

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 003 | {len(reader.tensors)} tensors | {sum(module_counts.values())} in transformer blocks",
        f"BLOCKS: {len({int(m.group(1)) for name, *_ in reader.tensors if (m := re.search(r'transformer_blocks\\.(\\d+)', name))})}",
        "BLOCK MODULES (exact first path component):",
    ]
    for module, count in module_counts.most_common():
        lines.append(f"  {module}: {count}")

    lines.append("NORMALIZED TENSOR PATHS (path count; shape/type variants):")
    for path, count in path_counts.most_common(100):
        variants = path_shapes[path]
        shape_text = "; ".join(
            f"{list(dims)} {reader_type_name(kind)} x{n}"
            for (dims, kind), n in variants.most_common(4)
        )
        lines.append(f"  {path}: {count} | {shape_text}")

    lines.append(f"NON-BLOCK TENSORS ({len(outside)}):")
    for name, dims, kind in outside:
        lines.append(f"  {name} {list(dims)} {reader_type_name(kind)}")
    return "\\n".join(lines)


class LTX2TensorInventory(LTX2GGUFInspect):
    RETURN_NAMES = ("tensor_inventory",)
    FUNCTION = "inspect_inventory"

    def inspect_inventory(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _inventory_report(reader)
        block_count = len({int(match.group(1)) for tensor in reader.tensors if (match := re.search(r"transformer_blocks\\.(\\d+)\\.", tensor[0]))})
        print("[LTX-2 TEST 003] Exact tensor inventory passed")
        print(f"[LTX-2 TEST 003] {len(reader.tensors)} tensors | {block_count} blocks | {sum(1 for t in reader.tensors if 'transformer_blocks.' not in t[0])} non-block tensors")
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "LTX2GGUFInspect": LTX2GGUFInspect,
    "LTX2StructureInspect": LTX2StructureInspect,
    "LTX2TensorInventory": LTX2TensorInventory,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GGUFInspect": "LTX-2 GGUF Inspect (Test 001)",
    "LTX2StructureInspect": "LTX-2 Structure Inspect (Test 002)",
    "LTX2TensorInventory": "LTX-2 Tensor Inventory (Test 003)",
}
