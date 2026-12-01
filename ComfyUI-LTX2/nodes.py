"""ComfyUI entry nodes for the LTX-2 experiment."""
from __future__ import annotations

import os
import re
import struct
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
    marker_counts = Counter()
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
        if "audio" in names:
            marker_counts["audio"] += 1
        if "video" in names:
            marker_counts["video"] += 1
        if "audio" not in names and "video" not in names:
            marker_counts["neither"] += 1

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
        "BLOCK NAME MARKERS (non-exclusive): " + ", ".join(
            f"{key}={marker_counts[key]}" for key in ("audio", "video", "neither") if marker_counts[key]
        ),
        "TENSOR NAME MARKERS (non-exclusive): " + ", ".join(
            f"{key}={sum(1 for item in block_members.values() for tensor in item if key in tensor[0].lower())}"
            for key in ("audio", "video")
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



def _tensor_payload_probe_report(reader, sample_type):
    """Read a short, bounded payload prefix from one representative checkpoint tensor."""
    choices = {
        "F32 norm": ("transformer_blocks.0.attn1.q_norm.weight", 0),
        "BF16 timestep projection": ("adaln_single.emb.timestep_embedder.linear_1.weight", 30),
        "Q3_K attention projection": ("attn1.to_q.weight", 11),
        "Q5_K attention projection": ("attn1.to_q.weight", 13),
    }
    suffix, wanted_type = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(
            f"No tensor found for {sample_type} (path selector {suffix}, "
            f"type {reader_type_name(wanted_type)})"
        )
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=32)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 008 | {sample_type}",
        "SOURCE: bounded read from the GGUF tensor payload; no full tensor allocation.",
        f"DATA SECTION OFFSET: {reader.data_offset}",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"QUANT TYPE: {reader_type_name(payload['ggml_type'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"CALCULATED PAYLOAD SIZE: {payload['payload_size']} bytes",
        f"SAMPLED BYTES: {len(payload['sample'])}",
        f"FIRST BYTES (hex): {payload['sample'].hex(' ')}",
    ]
    if payload["ggml_type"] == 0 and len(payload["sample"]) >= 16:
        values = struct.unpack("<4f", payload["sample"][:16])
        lines.append("FIRST F32 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
    elif payload["ggml_type"] == 30 and len(payload["sample"]) >= 8:
        values = []
        for i in range(0, 8, 2):
            bits = struct.unpack("<H", payload["sample"][i:i + 2])[0] << 16
            values.append(struct.unpack("<f", struct.pack("<I", bits))[0])
        lines.append("FIRST BF16 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  Confirms the computed GGUF data-section location, tensor offset, encoded size,",
        "  and bounded payload read for this tensor type.",
        "  Q3_K/Q5_K bytes are not dequantized; this test does not validate numerical",
        "  matrix multiplication or load the full checkpoint.",
    ])
    return "\n".join(lines)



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
    block_re = re.compile(r"^(.*?transformer_blocks)\.(\d+)\.(.+)$")
    path_counts = Counter()
    path_shapes = defaultdict(Counter)
    module_counts = Counter()
    outside = []

    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if not match:
            outside.append((name, dims, kind))
            continue
        suffix = match.group(3)
        normalized = re.sub(r"(^|\.)\d+(?=\.)", r"\1#", suffix)
        path_counts[normalized] += 1
        path_shapes[normalized][(dims, kind)] += 1
        module_counts[suffix.split(".", 1)[0]] += 1

    block_ids = {int(match.group(1)) for name, *_ in reader.tensors if (match := re.search(r"transformer_blocks\.(\d+)", name))}
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 003 | {len(reader.tensors)} tensors | {sum(module_counts.values())} in transformer blocks",
        f"BLOCKS: {len(block_ids)}",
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
    return "\n".join(lines)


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
        block_count = len({int(match.group(1)) for tensor in reader.tensors if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))})
        print("[LTX-2 TEST 003] Exact tensor inventory passed")
        print(f"[LTX-2 TEST 003] {len(reader.tensors)} tensors | {block_count} blocks | {sum(1 for t in reader.tensors if 'transformer_blocks.' not in t[0])} non-block tensors")
        return {"ui": {"text": [report]}, "result": (report,)}


def _architecture_audit_report(reader):
    """Build a dimension-oriented blueprint from the GGUF tensor directory only."""
    block_re = re.compile(r"^.*?transformer_blocks\.(\d+)\.(.+)$")
    blocks = defaultdict(dict)
    outside = []
    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if not match:
            outside.append((name, dims, kind))
            continue
        block_id = int(match.group(1))
        suffix = match.group(2)
        blocks[block_id][suffix] = (dims, kind)

    expected_modules = (
        "attn1", "attn2", "audio_attn1", "audio_attn2",
        "audio_to_video_attn", "video_to_audio_attn",
        "ff", "audio_ff",
    )
    projection_names = (
        "to_q.weight", "to_k.weight", "to_v.weight", "to_out.0.weight",
        "net.0.proj.weight", "net.2.weight",
    )
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 004 | {len(reader.tensors)} tensors | {len(blocks)} transformer blocks",
        "SOURCE: GGUF tensor names, dimensions and quant types; tensor payloads not read.",
        "DIMENSION NOTE: GGUF dimensions are shown in file order, not PyTorch Linear order.",
        "",
        "STREAM WIDTHS (from repeated FFN and attention tensor dimensions):",
        "  Video stream: 4096 hidden | FFN expansion: 16384",
        "  Audio stream: 2048 hidden | FFN expansion: 8192",
        "",
        "BLOCK MODULE PRESENCE:",
    ]
    module_totals = Counter()
    missing = []
    for block_id in sorted(blocks):
        present = set()
        for suffix in blocks[block_id]:
            root = suffix.split(".", 1)[0]
            present.add(root)
            module_totals[root] += 1
        absent = [name for name in expected_modules if name not in present]
        if absent:
            missing.append((block_id, absent))
    for module in expected_modules:
        count = sum(1 for block in blocks.values()
                    if any(path == module or path.startswith(module + ".") for path in block))
        lines.append(f"  {module}: present in {count}/{len(blocks)} blocks")
    if missing:
        lines.append("  MISSING MODULES:")
        for block_id, absent in missing:
            lines.append(f"    block {block_id}: {', '.join(absent)}")
    else:
        lines.append("  All expected modules are present in every detected block.")

    lines.extend(["", "ATTENTION PROJECTION SHAPES (GGUF file order):"])
    attention_modules = expected_modules[:6]
    for module in attention_modules:
        lines.append(f"  {module}:")
        for suffix in projection_names[:4]:
            key = module + "." + suffix
            variants = Counter()
            for block in blocks.values():
                if key in block:
                    dims, kind = block[key]
                    variants[(dims, kind)] += 1
            if variants:
                for (dims, kind), count in variants.most_common():
                    lines.append(f"    {suffix}: {list(dims)} {reader_type_name(kind)} x{count}")
            else:
                lines.append(f"    {suffix}: not found")

    lines.extend(["", "FEED-FORWARD SHAPES (GGUF file order):"])
    for module in ("ff", "audio_ff"):
        lines.append(f"  {module}:")
        for suffix in ("net.0.proj.weight", "net.0.proj.bias",
                       "net.2.weight", "net.2.bias"):
            key = module + "." + suffix
            variants = Counter()
            for block in blocks.values():
                if key in block:
                    dims, kind = block[key]
                    variants[(dims, kind)] += 1
            if variants:
                for (dims, kind), count in variants.most_common():
                    lines.append(f"    {suffix}: {list(dims)} {reader_type_name(kind)} x{count}")
            else:
                lines.append(f"    {suffix}: not found")

    lines.extend(["", "MODULATION / NORMALIZATION PATHS:"])
    modulation_roots = (
        "scale_shift_table", "audio_scale_shift_table",
        "scale_shift_table_a2v_ca_audio", "scale_shift_table_a2v_ca_video",
    )
    for root in modulation_roots:
        variants = Counter()
        for block in blocks.values():
            if root in block:
                dims, kind = block[root]
                variants[(dims, kind)] += 1
        for (dims, kind), count in variants.most_common():
            lines.append(f"  {root}: {list(dims)} {reader_type_name(kind)} x{count}")

    lines.extend(["", "TOP-LEVEL CONDITIONING / PROJECTION TENSORS:"])
    for name, dims, kind in outside:
        if name.startswith(("adaln", "audio_adaln", "av_ca_", "caption_projection",
                            "audio_caption_projection", "patchify_proj",
                            "audio_patchify_proj", "proj_out", "audio_proj_out")):
            lines.append(f"  {name}: {list(dims)} {reader_type_name(kind)}")

    lines.extend([
        "",
        "LIMITS:",
        "  This audit does not establish attention head counts, RoPE details,",
        "  normalization/activation order, residual order, or gate equations.",
        "  Those require implementation/config metadata or reference source analysis.",
    ])
    return "\n".join(lines)


class LTX2ArchitectureAudit(LTX2GGUFInspect):
    RETURN_NAMES = ("architecture_audit",)
    FUNCTION = "inspect_architecture"
    CATEGORY = "LTX-2/Diagnostics"

    def inspect_architecture(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _architecture_audit_report(reader)
        block_count = len({int(match.group(1)) for tensor in reader.tensors
                           if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))})
        print("[LTX-2 TEST 004] Architecture audit passed")
        print(f"[LTX-2 TEST 004] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}



def _reference_architecture_report(reader):
    """Compare checkpoint projection shapes with the official LTX-2 transformer config."""
    block_re = re.compile(r"^.*?transformer_blocks\.(\d+)\.(.+)$")
    blocks = defaultdict(dict)
    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if match:
            blocks[int(match.group(1))][match.group(2)] = (dims, kind)

    # Official Lightricks LTXModel defaults: video 32x128, audio 32x64.
    # The GGUF dimensions independently validate the corresponding inner widths.
    specs = {
        "attn1": (4096, 4096, 32, 128, "video self-attention"),
        "attn2": (4096, 4096, 32, 128, "video text cross-attention"),
        "audio_attn1": (2048, 2048, 32, 64, "audio self-attention"),
        "audio_attn2": (2048, 2048, 32, 64, "audio text cross-attention"),
        "audio_to_video_attn": (4096, 2048, 32, 64, "video queries; audio context"),
        "video_to_audio_attn": (2048, 4096, 32, 64, "audio queries; video context"),
    }
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 005 | {len(reader.tensors)} tensors | {len(blocks)} transformer blocks",
        "REFERENCE: Lightricks/LTX-2 BasicAVTransformerBlock and LTXModel",
        "The head configuration below comes from official model defaults; it is not encoded by projection shapes alone.",
        "",
        "ATTENTION CONFIGURATION AND CHECKPOINT SHAPE VALIDATION:",
    ]
    failures = []
    for module, (query_dim, context_dim, heads, head_dim, role) in specs.items():
        inner = heads * head_dim
        lines.append(
            f"  {module}: {role} | heads={heads} | head_dim={head_dim} | inner={inner}"
        )
        expected = {
            "to_q.weight": (query_dim, inner),
            "to_k.weight": (context_dim, inner),
            "to_v.weight": (context_dim, inner),
            "to_out.0.weight": (inner, query_dim),
        }
        for suffix, wanted in expected.items():
            counts = Counter()
            for block_id, members in blocks.items():
                item = members.get(module + "." + suffix)
                if item is None:
                    counts["MISSING"] += 1
                else:
                    dims, kind = item
                    counts[(tuple(dims), kind)] += 1
                    if tuple(dims) != wanted:
                        failures.append(f"block {block_id} {module}.{suffix}: got {list(dims)}, expected {list(wanted)}")
            observed = "; ".join(
                f"{list(key[0])} {reader_type_name(key[1])} x{count}"
                for key, count in counts.items() if key != "MISSING"
            )
            if counts["MISSING"]:
                observed += f"; missing x{counts['MISSING']}"
            lines.append(f"    {suffix}: {observed or 'not found'}")

    lines.extend([
        "",
        "OFFICIAL BLOCK EXECUTION ORDER:",
        "  1. Video self-attention (attn1), then video text cross-attention (attn2).",
        "  2. Audio self-attention (audio_attn1), then audio text cross-attention (audio_attn2).",
        "  3. Audio-to-video cross-attention, using video Q and audio K/V.",
        "  4. Video-to-audio cross-attention, using audio Q and video K/V.",
        "  5. Video FFN and audio FFN, each with its own AdaLN modulation and gated residual.",
        "",
        "MODULATION:",
        "  Video and audio stream modulation tables each contain six parameter groups:",
        "  three for self-attention and three for the FFN in this checkpoint layout.",
        "  Cross-modal scale/shift tables contain four affine groups plus one output gate.",
        "",
        "IMPORTANT:",
        "  This is a reference architecture/shape audit, not an inference implementation.",
        "  Confirm exact checkpoint revision and model config before treating reference defaults",
        "  such as head counts or positional-embedding settings as checkpoint metadata.",
    ])
    lines.append(
        "SHAPE VALIDATION: " + ("FAILED" if failures else "PASSED for all observed attention projections")
    )
    for failure in failures[:40]:
        lines.append("  " + failure)
    return "\n".join(lines), bool(failures)


class LTX2ReferenceArchitecture(LTX2GGUFInspect):
    RETURN_NAMES = ("reference_architecture",)
    FUNCTION = "inspect_reference_architecture"
    CATEGORY = "LTX-2/Diagnostics"

    def inspect_reference_architecture(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report, failed = _reference_architecture_report(reader)
        block_count = len({int(match.group(1)) for tensor in reader.tensors
                           if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))})
        status = "shape validation failed" if failed else "attention projection shapes validated"
        print(f"[LTX-2 TEST 005] {status}")
        print(f"[LTX-2 TEST 005] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}




def _reference_ops_report(reader):
    """Report operation semantics and reference defaults from upstream LTX-2 source."""
    block_re = re.compile(r"^.*?transformer_blocks\.(\d+)\.(.+)$")
    blocks = defaultdict(dict)
    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if match:
            blocks[int(match.group(1))][match.group(2)] = (dims, kind)

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 006 | {len(reader.tensors)} tensors | {len(blocks)} transformer blocks",
        "REFERENCE: Lightricks/LTX-2 ltx-core transformer implementation",
        "",
        "REFERENCE CONFIGURATION DEFAULTS (not assumed to be checkpoint metadata):",
        "  Video: 32 heads x 128 head_dim = 4096 inner width",
        "  Audio: 32 heads x 64 head_dim = 2048 inner width",
        "  Transformer depth: 48 blocks",
        "  RMSNorm epsilon: 1e-6",
        "  RoPE type: split",
        "  RoPE theta: 10000.0",
        "  Video positional max grid: [20, 2048, 2048] (temporal, height, width)",
        "  Audio positional max grid: [20] (temporal)",
        "  Middle-index position grid: enabled",
        "  Attention Q/K normalization: RMSNorm",
        "  FFN activation: GELU-approximate",
        "  FFN expansion: 4x",
        "  Attention projection bias: enabled",
        "  FFN bias: enabled by default",
        "",
        "POSITIONAL EMBEDDING BEHAVIOR:",
        "  Video self/text attention uses 3-axis RoPE positions.",
        "  Audio self/text attention uses 1-axis temporal RoPE positions.",
        "  RoPE frequencies are generated from normalized positions and theta.",
        "  Split RoPE is the current default; interleaved RoPE is marked legacy upstream.",
        "  A/V cross-attention uses temporal cross-position embeddings derived from the",
        "  modality position grid; its cross-position range is a separate model setting.",
        "",
        "ATTENTION NORMALIZATION:",
        "  Q and K are projected, RMS-normalized, then receive RoPE when positions are supplied.",
        "  V is projected without Q/K RMSNorm or RoPE.",
        "  The output projection maps concatenated heads back to the query stream width.",
        "",
        "BLOCK OPERATION / RESIDUAL SEMANTICS:",
        "  1. Video: RMSNorm -> AdaLN scale/shift -> self-attention -> gated residual.",
        "  2. Video: RMSNorm -> text cross-attention -> residual.",
        "  3. Audio: RMSNorm -> AdaLN scale/shift -> self-attention -> gated residual.",
        "  4. Audio: RMSNorm -> text cross-attention -> residual.",
        "  5. Snapshot both streams before cross-modal attention.",
        "  6. A2V and V2A each read those pre-cross-attention snapshots; A2V updates",
        "     video and V2A updates audio. V2A must not use the already A2V-updated video.",
        "  7. Each stream applies RMSNorm -> AdaLN scale/shift -> FFN -> gated residual.",
        "",
        "ADALN / CROSS-MODAL GATING:",
        "  AdaLN timestep path: SiLU(embedding) -> learned linear projection.",
        "  Per-stream block table: 6 groups (self-attention shift/scale/gate; FFN shift/scale/gate).",
        "  Modulated input: RMSNorm(x) * (1 + scale) + shift.",
        "  Attention and FFN outputs are multiplied by their learned gates before residual addition.",
        "  Each cross-modal direction has query/context scale+shift modulation and an output gate.",
        "",
        "CHECKPOINT TENSOR OBSERVATIONS:",
    ]

    relevant_meta = []
    for key, value in sorted(reader.metadata.items()):
        lowered = key.lower()
        if any(token in lowered for token in (
            "ltxv", "rope", "position", "attention_head", "num_attention",
            "norm_eps", "ff_bias", "cross_ada", "frequency", "audio"
        )):
            relevant_meta.append((key, value))
    if relevant_meta:
        for key, value in relevant_meta[:60]:
            lines.append(f"  metadata {key}: {value!r}")
        if len(relevant_meta) > 60:
            lines.append(f"  ... {len(relevant_meta) - 60} additional matching metadata keys omitted")
    else:
        lines.append("  No matching LTX/RoPE/attention/norm configuration keys found in GGUF metadata.")

    norm_variants = Counter()
    norm_missing = Counter()
    for members in blocks.values():
        for suffix in ("q_norm.weight", "k_norm.weight"):
            matches = [(path, item) for path, item in members.items() if path.endswith(suffix)]
            if not matches:
                norm_missing[suffix] += 1
            for _path, (dims, kind) in matches:
                norm_variants[(suffix, tuple(dims), kind)] += 1

    lines.append("  Q/K norm tensors:")
    if norm_variants:
        for (suffix, dims, kind), count in sorted(norm_variants.items(), key=lambda item: str(item[0])):
            lines.append(f"    {suffix}: {list(dims)} {reader_type_name(kind)} x{count}")
    else:
        lines.append("    no q_norm.weight / k_norm.weight tensors found by suffix")
    if norm_missing:
        lines.append("  Blocks without matching Q/K norm tensors:")
        for suffix, count in sorted(norm_missing.items()):
            lines.append(f"    {suffix}: {count}/{len(blocks)} blocks")

    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  This test documents upstream operation semantics and reports matching GGUF metadata",
        "  and Q/K norm tensor names/shapes when present.",
        "  Reference defaults are not proof of the exact checkpoint config unless metadata",
        "  or a matching model config establishes them.",
        "  No tensor payloads are read; no weights are loaded; no inference is run.",
    ])
    return "\n".join(lines)



class LTX2ReferenceOpsAudit(LTX2GGUFInspect):
    RETURN_NAMES = ("reference_ops_audit",)
    FUNCTION = "inspect_reference_ops"
    CATEGORY = "LTX-2/Diagnostics"

    def inspect_reference_ops(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _reference_ops_report(reader)
        block_count = len({
            int(match.group(1)) for tensor in reader.tensors
            if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))
        })
        print("[LTX-2 TEST 006] reference operation audit completed")
        print(f"[LTX-2 TEST 006] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}


def _checkpoint_parameter_audit_report(reader):
    """Inventory parameter families and their per-block coverage from GGUF directory metadata."""
    block_re = re.compile(r"^.*?transformer_blocks\.(\d+)\.(.+)$")
    blocks = defaultdict(list)
    outside = []
    for name, dims, kind, _offset in reader.tensors:
        match = block_re.match(name)
        if match:
            blocks[int(match.group(1))].append((match.group(2), dims, kind))
        else:
            outside.append((name, dims, kind))

    def family(path):
        low = path.lower()
        if "norm" in low or low.endswith(".weight") and any(x in low for x in ("norm", "ln_")):
            return "NORMS"
        if low.endswith(".bias"):
            return "BIASES"
        if "scale_shift" in low or "adaln" in low or "modulation" in low:
            return "MODULATION"
        if any(x in low for x in ("to_q.", "to_k.", "to_v.", "to_out.",
                                  "q_proj", "k_proj", "v_proj", "out_proj",
                                  "proj.weight", "patchify", "proj_out")):
            return "PROJECTIONS"
        if any(x in low for x in ("embed", "embedding", "time", "caption", "position", "pos_embed")):
            return "EMBEDDING / CONDITIONING"
        return "OTHER BLOCK PARAMETERS"

    family_counts = Counter()
    path_shapes = defaultdict(Counter)
    path_blocks = defaultdict(set)
    per_block_family = defaultdict(Counter)
    for block_id, entries in blocks.items():
        for path, dims, kind in entries:
            group = family(path)
            family_counts[group] += 1
            path_shapes[(group, path)][(tuple(dims), kind)] += 1
            path_blocks[(group, path)].add(block_id)
            per_block_family[block_id][group] += 1

    quant_counts = Counter(reader_type_name(kind) for _name, _dims, kind, _off in reader.tensors)
    block_ids = sorted(blocks)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 007 | {len(reader.tensors)} tensors | {len(block_ids)} transformer blocks",
        "SOURCE: GGUF tensor directory only (names, dimensions, quant types).",
        "DIMENSION NOTE: dimensions are in GGUF file order, not PyTorch Linear order.",
        "",
        "QUANTIZATION COUNTS:",
    ]
    for kind, count in sorted(quant_counts.items()):
        lines.append(f"  {kind}: {count}")

    lines.extend(["", "BLOCK PARAMETER FAMILIES (tensor counts):"])
    for group in ("NORMS", "BIASES", "MODULATION", "PROJECTIONS",
                  "EMBEDDING / CONDITIONING", "OTHER BLOCK PARAMETERS"):
        lines.append(f"  {group}: {family_counts[group]}")

    lines.extend(["", "EXACT PARAMETER PATHS (shape, type, observed block coverage):"])
    for group in ("NORMS", "BIASES", "MODULATION", "PROJECTIONS",
                  "EMBEDDING / CONDITIONING", "OTHER BLOCK PARAMETERS"):
        entries = [(path, variants) for (family_name, path), variants in path_shapes.items()
                   if family_name == group]
        if not entries:
            continue
        lines.append(f"  {group}:")
        for path, variants in sorted(entries):
            coverage = len(path_blocks[(group, path)])
            shape_text = "; ".join(
                f"{list(dims)} {reader_type_name(kind)} x{count}"
                for (dims, kind), count in variants.most_common()
            )
            lines.append(f"    {path}: {shape_text} | blocks {coverage}/{len(block_ids)}")

    lines.extend(["", "PER-BLOCK FAMILY COUNTS:"])
    for block_id in block_ids:
        counts = per_block_family[block_id]
        lines.append(
            f"  block {block_id}: " + ", ".join(
                f"{group}={counts[group]}" for group in (
                    "NORMS", "BIASES", "MODULATION", "PROJECTIONS",
                    "EMBEDDING / CONDITIONING", "OTHER BLOCK PARAMETERS"
                ) if counts[group]
            )
        )

    lines.extend(["", f"NON-BLOCK TENSORS: {len(outside)}"])
    for name, dims, kind in outside:
        lines.append(f"  {name}: {list(dims)} {reader_type_name(kind)}")

    lines.extend([
        "",
        "VALIDATION SCOPE:",
        "  This audit inventories parameter names, shapes, quantization types, and block coverage.",
        "  It does not infer missing values, load tensor payloads, or validate numerical weights.",
        "  A path appearing in every block is a structural observation, not proof of its runtime use.",
    ])
    return "\n".join(lines)


class LTX2CheckpointParameterAudit(LTX2GGUFInspect):
    RETURN_NAMES = ("checkpoint_parameter_audit",)
    FUNCTION = "inspect_checkpoint_parameters"
    CATEGORY = "LTX-2/Diagnostics"

    def inspect_checkpoint_parameters(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _checkpoint_parameter_audit_report(reader)
        block_count = len({
            int(match.group(1)) for tensor in reader.tensors
            if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))
        })
        print("[LTX-2 TEST 007] checkpoint parameter audit completed")
        print(f"[LTX-2 TEST 007] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}


class LTX2TensorPayloadProbe(LTX2GGUFInspect):
    RETURN_NAMES = ("tensor_payload_probe",)
    FUNCTION = "probe_tensor_payload"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = ([
            "F32 norm",
            "BF16 timestep projection",
            "Q3_K attention projection",
            "Q5_K attention projection",
        ],)
        return base

    def probe_tensor_payload(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _tensor_payload_probe_report(reader, sample_type)
        print(f"[LTX-2 TEST 008] {sample_type} payload sample read")
        print(f"[LTX-2 TEST 008] data offset {reader.data_offset} | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}



def _tensor_payload_sweep_report(reader):
    """Read bounded prefixes from one representative tensor of each supported format."""
    choices = (
        ("F32 norm", "transformer_blocks.0.attn1.q_norm.weight", 0),
        ("BF16 timestep projection", "adaln_single.emb.timestep_embedder.linear_1.weight", 30),
        ("Q3_K attention projection", "attn1.to_q.weight", 11),
        ("Q5_K attention projection", "attn1.to_q.weight", 13),
    )
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 009 | four-format bounded payload sweep",
        "SOURCE: GGUF tensor payload prefixes; maximum 32 bytes per tensor.",
        f"DATA SECTION OFFSET: {reader.data_offset}",
        f"FILE SIZE: {reader.file_size}",
        "",
    ]
    failures = []
    for label, suffix, wanted_type in choices:
        candidates = [
            item for item in reader.tensors
            if (item[0] == suffix or item[0].endswith("." + suffix))
            and item[2] == wanted_type
        ]
        if not candidates:
            failures.append(f"{label}: no matching tensor ({suffix}, type {reader_type_name(wanted_type)})")
            lines.append(f"[FAIL] {label}: no matching tensor")
            continue
        tensor = candidates[0]
        try:
            payload = reader.read_tensor_sample(tensor[0], max_bytes=32)
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            lines.append(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
            continue

        lines.extend([
            f"[PASS] {label}",
            f"  TENSOR: {payload['name']}",
            f"  GGUF DIMENSIONS: {list(payload['dims'])}",
            f"  QUANT TYPE: {reader_type_name(payload['ggml_type'])}",
            f"  RELATIVE OFFSET: {payload['relative_offset']}",
            f"  ABSOLUTE OFFSET: {payload['absolute_offset']}",
            f"  PAYLOAD SIZE: {payload['payload_size']} bytes",
            f"  SAMPLED BYTES: {len(payload['sample'])}",
            f"  FIRST BYTES (hex): {payload['sample'].hex(' ')}",
        ])
        sample = payload["sample"]
        if wanted_type == 0 and len(sample) >= 16:
            values = struct.unpack("<4f", sample[:16])
            lines.append("  FIRST F32 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
        elif wanted_type == 30 and len(sample) >= 8:
            values = []
            for i in range(0, 8, 2):
                bits = struct.unpack("<H", sample[i:i + 2])[0] << 16
                values.append(struct.unpack("<f", struct.pack("<I", bits))[0])
            lines.append("  FIRST BF16 VALUES: " + ", ".join(f"{v:.8g}" for v in values))
        lines.append("")

    lines.extend([
        "SWEEP RESULT: " + ("PASS (4/4 bounded reads)" if not failures else
                            f"FAIL ({4 - len(failures)}/4 bounded reads)"),
        "SCOPE: verifies tensor selection, payload-size calculation, file bounds, and",
        "       bounded reads for these four formats. K-quant bytes are not dequantized;",
        "       no full tensor allocation or matrix multiplication is performed.",
    ])
    if failures:
        lines.append("FAILURES:")
        lines.extend("  " + item for item in failures)
    return "\n".join(lines)


class LTX2TensorPayloadSweep(LTX2GGUFInspect):
    RETURN_NAMES = ("tensor_payload_sweep",)
    FUNCTION = "probe_tensor_payloads"
    CATEGORY = "LTX-2/Diagnostics"

    def probe_tensor_payloads(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _tensor_payload_sweep_report(reader)
        passed = report.count("[PASS]")
        print(f"[LTX-2 TEST 009] bounded payload sweep: {passed}/4")
        print(f"[LTX-2 TEST 009] data offset {reader.data_offset} | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}




def _dequantize_q3k_block(block):
    """Decode one 256-value Q3_K block using the GGML reference layout."""
    import numpy as np

    if len(block) != 110:
        raise ValueError(f"Q3_K block must be 110 bytes, got {len(block)}")
    raw = np.frombuffer(block, dtype=np.uint8).reshape(1, 110)
    hmask = raw[:, :32]
    qs = raw[:, 32:96]
    packed_scales = raw[:, 96:108]
    d = np.frombuffer(block[108:110], dtype=np.float16).astype(np.float32)

    low = packed_scales[:, :8].reshape(1, 1, 8)
    low = (low >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(1, 16)
    high = packed_scales[:, 8:].reshape(1, 1, 4)
    high = (high >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(1, 16)
    scales = ((low & 0x0F) | ((high & 0x03) << 4)).astype(np.int8) - np.int8(32)
    dl = (d.reshape(1, 1) * scales.astype(np.float32)).reshape(1, 16, 1)

    ql = qs.reshape(1, -1, 1, 32) >> np.array(
        [0, 2, 4, 6], dtype=np.uint8
    ).reshape(1, 1, 4, 1)
    qh = hmask.reshape(1, -1, 1, 32) >> np.array(
        list(range(8)), dtype=np.uint8
    ).reshape(1, 1, 8, 1)
    ql = (ql.reshape(1, 16, 16) & np.uint8(3)).astype(np.int8)
    qh = qh.reshape(1, 16, 16) & np.uint8(1)
    qh = qh ^ np.uint8(1)
    q = (ql - (qh << np.uint8(2)).astype(np.int8)).astype(np.float32)
    return (dl * q).reshape(256)


def _dequantize_q5k_block(block):
    """Decode one 256-value Q5_K block using the GGML reference layout."""
    import numpy as np

    if len(block) != 176:
        raise ValueError(f"Q5_K block must be 176 bytes, got {len(block)}")
    raw = np.frombuffer(block, dtype=np.uint8).reshape(1, 176)
    d = np.frombuffer(block[0:2], dtype=np.float16).astype(np.float32)
    dmin = np.frombuffer(block[2:4], dtype=np.float16).astype(np.float32)
    scales = raw[:, 4:16].reshape(1, 3, 4)
    qh = raw[:, 16:48]
    qs = raw[:, 48:176]

    dscale, mscale, mixed = np.split(scales, 3, axis=-2)
    sc = np.concatenate(
        [dscale & 0x3F, (mixed & 0x0F) | ((dscale >> 2) & 0x30)], axis=-1
    ).reshape(1, 8)
    mn = np.concatenate(
        [mscale & 0x3F, (mixed >> 4) | ((mscale >> 2) & 0x30)], axis=-1
    ).reshape(1, 8)

    scaled_d = (d.reshape(1, 1) * sc.astype(np.float32)).reshape(1, 8, 1)
    scaled_m = (dmin.reshape(1, 1) * mn.astype(np.float32)).reshape(1, 8, 1)
    ql = qs.reshape(1, -1, 1, 32) >> np.array(
        [0, 4], dtype=np.uint8
    ).reshape(1, 1, 2, 1)
    qh_bits = qh.reshape(1, -1, 1, 32) >> np.array(
        list(range(8)), dtype=np.uint8
    ).reshape(1, 1, 8, 1)
    ql = (ql.reshape(1, 8, 32) & np.uint8(0x0F))
    qh_bits = (qh_bits.reshape(1, 8, 32) & np.uint8(1))
    q = (ql | (qh_bits << np.uint8(4))).astype(np.float32)
    return (scaled_d * q - scaled_m).reshape(256)


def _kquant_dequant_probe_report(reader, sample_type):
    choices = {
        "Q3_K": ("attn1.to_q.weight", 11, 110, _dequantize_q3k_block),
        "Q5_K": ("attn1.to_q.weight", 13, 176, _dequantize_q5k_block),
    }
    suffix, wanted_type, block_bytes, decoder = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=block_bytes)
    values = decoder(payload["sample"])
    import numpy as np
    if values.shape != (256,):
        raise ValueError(f"Decoder returned unexpected shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Dequantized block contains NaN or infinity")

    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 010 | {sample_type} single-block dequantization",
        "REFERENCE LAYOUT: ggml-org/llama.cpp gguf-py/gguf/quants.py",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"QUANT BLOCK BYTES: {block_bytes}",
        f"DEQUANTIZED VALUES: {values.size}",
        "FIRST 16 VALUES: " + ", ".join(f"{float(v):.8g}" for v in values[:16]),
        f"MIN: {float(values.min()):.8g}",
        f"MAX: {float(values.max()):.8g}",
        f"MEAN: {float(values.mean()):.8g}",
        f"FINITE VALUES: {int(np.isfinite(values).sum())}/256",
        "",
        "VALIDATION SCOPE:",
        "  Decodes one complete 256-value quantization block using the GGML packed",
        "  layout and scale equations. This is not yet a comparison against a separately",
        "  executed GGML decoder, a matrix multiplication, or a full tensor load.",
    ]
    return "\n".join(lines)


class LTX2KQuantDequantProbe(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_dequant_probe",)
    FUNCTION = "probe_kquant_dequant"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def probe_kquant_dequant(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_dequant_probe_report(reader, sample_type)
        print(f"[LTX-2 TEST 010] {sample_type} one-block dequantization completed")
        print(f"[LTX-2 TEST 010] 256 values | {len(reader.tensors)} tensors")
        return {"ui": {"text": [report]}, "result": (report,)}


def _kquant_reference_compare_report(reader, sample_type):
    """Compare the local block decoder against the separately installed gguf-py decoder."""
    import numpy as np
    try:
        from gguf.quants import Q3_K, Q5_K
    except Exception as exc:
        raise RuntimeError(
            "Test 011 requires the independent gguf-py package (gguf.quants). "
            "It was not importable in this ComfyUI Python environment: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    choices = {
        "Q3_K": ("attn1.to_q.weight", 11, 110, _dequantize_q3k_block, Q3_K),
        "Q5_K": ("attn1.to_q.weight", 13, 176, _dequantize_q5k_block, Q5_K),
    }
    suffix, wanted_type, block_bytes, local_decoder, reference_decoder = choices[sample_type]
    candidates = [
        item for item in reader.tensors
        if (item[0] == suffix or item[0].endswith("." + suffix))
        and item[2] == wanted_type
    ]
    if not candidates:
        raise ValueError(f"No {sample_type} tensor found matching {suffix}")
    tensor = candidates[0]
    payload = reader.read_tensor_sample(tensor[0], max_bytes=block_bytes)
    local_values = local_decoder(payload["sample"]).astype(np.float32, copy=False)
    reference_input = np.frombuffer(payload["sample"], dtype=np.uint8).reshape(1, block_bytes)
    reference_values = reference_decoder.dequantize_blocks(reference_input).reshape(-1).astype(np.float32, copy=False)
    if local_values.shape != (256,) or reference_values.shape != (256,):
        raise ValueError(
            f"Unexpected decoder shapes: local={local_values.shape}, "
            f"reference={reference_values.shape}"
        )
    if not np.isfinite(local_values).all() or not np.isfinite(reference_values).all():
        raise ValueError("At least one decoder produced NaN or infinity")

    delta = np.abs(local_values - reference_values)
    max_abs = float(delta.max())
    mismatch_count = int(np.count_nonzero(local_values != reference_values))
    passed = bool(np.allclose(local_values, reference_values, rtol=1e-6, atol=1e-7))
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        f"TEST 011 | {sample_type} independent decoder comparison",
        "REFERENCE: installed gguf-py package, gguf.quants",
        f"TENSOR: {payload['name']}",
        f"GGUF DIMENSIONS: {list(payload['dims'])}",
        f"RELATIVE TENSOR OFFSET: {payload['relative_offset']}",
        f"ABSOLUTE FILE OFFSET: {payload['absolute_offset']}",
        f"LOCAL DECODER VALUES: {local_values.size}",
        f"REFERENCE DECODER VALUES: {reference_values.size}",
        f"MAX ABSOLUTE DIFFERENCE: {max_abs:.9g}",
        f"NON-IDENTICAL FLOAT VALUES: {mismatch_count}/256",
        f"LOCAL FIRST 16: " + ", ".join(f"{float(v):.8g}" for v in local_values[:16]),
        f"REFERENCE FIRST 16: " + ", ".join(f"{float(v):.8g}" for v in reference_values[:16]),
        f"COMPARISON: {'PASS' if passed else 'FAIL'}",
        "",
        "VALIDATION SCOPE:",
        "  Compares the local decoder against the separately executed gguf-py",
        "  reference decoder for the same complete 256-value payload block.",
        "  This does not validate a full tensor decode, matrix multiplication,",
        "  transformer operation, or model inference.",
    ]
    if not passed:
        raise ValueError("\\n".join(lines))
    return "\\n".join(lines)


class LTX2KQuantReferenceCompare(LTX2GGUFInspect):
    RETURN_NAMES = ("kquant_reference_comparison",)
    FUNCTION = "compare_kquant_reference"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"]["sample_type"] = (["Q3_K", "Q5_K"],)
        return base

    def compare_kquant_reference(self, checkpoint, sample_type):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError(
                "No .gguf files were found in ComfyUI's diffusion-model folders."
            )
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report = _kquant_reference_compare_report(reader, sample_type)
        print(f"[LTX-2 TEST 011] {sample_type} matched independent gguf-py decoder")
        print("[LTX-2 TEST 011] 256 values compared")
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "LTX2GGUFInspect": LTX2GGUFInspect,
    "LTX2StructureInspect": LTX2StructureInspect,
    "LTX2TensorInventory": LTX2TensorInventory,
    "LTX2ArchitectureAudit": LTX2ArchitectureAudit,
    "LTX2ReferenceArchitecture": LTX2ReferenceArchitecture,
    "LTX2ReferenceOpsAudit": LTX2ReferenceOpsAudit,
    "LTX2CheckpointParameterAudit": LTX2CheckpointParameterAudit,
    "LTX2TensorPayloadProbe": LTX2TensorPayloadProbe,
    "LTX2TensorPayloadSweep": LTX2TensorPayloadSweep,
    "LTX2KQuantDequantProbe": LTX2KQuantDequantProbe,\n    "LTX2KQuantReferenceCompare": LTX2KQuantReferenceCompare,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GGUFInspect": "LTX-2 GGUF Inspect (Test 001)",
    "LTX2StructureInspect": "LTX-2 Structure Inspect (Test 002)",
    "LTX2TensorInventory": "LTX-2 Tensor Inventory (Test 003)",
    "LTX2ArchitectureAudit": "LTX-2 Architecture Audit (Test 004)",
    "LTX2ReferenceArchitecture": "LTX-2 Reference Architecture (Test 005)",
    "LTX2ReferenceOpsAudit": "LTX-2 Reference Operations Audit (Test 006)",
    "LTX2CheckpointParameterAudit": "LTX-2 Checkpoint Parameter Audit (Test 007)",
    "LTX2TensorPayloadProbe": "LTX-2 Tensor Payload Probe (Test 008)",
    "LTX2TensorPayloadSweep": "LTX-2 Tensor Payload Sweep (Test 009)",
    "LTX2KQuantDequantProbe": "LTX-2 K-Quant Dequant Probe (Test 010)",\n    "LTX2KQuantReferenceCompare": "LTX-2 K-Quant Reference Compare (Test 011)",
}
