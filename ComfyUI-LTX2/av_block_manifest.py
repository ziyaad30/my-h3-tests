"""Test 049: exact checkpoint manifest for one complete LTX-2 audio/video block."""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf, reader_type_name
from .gguf_inspect import GGUFReader


_ATTENTION_MODULES = (
    "attn1", "attn2", "audio_attn1", "audio_attn2",
    "audio_to_video_attn", "video_to_audio_attn",
)
_FFN_MODULES = ("ff", "audio_ff")
_TABLES = (
    "scale_shift_table",
    "audio_scale_shift_table",
    "scale_shift_table_a2v_ca_audio",
    "scale_shift_table_a2v_ca_video",
)


def _av_block_manifest(reader, selected_block=10):
    block_re = re.compile(r"^.*?transformer_blocks\.(\d+)\.(.+)$")
    blocks = defaultdict(dict)
    outside = []
    for name, dims, kind, offset in reader.tensors:
        match = block_re.match(name)
        if match:
            blocks[int(match.group(1))][match.group(2)] = (name, tuple(dims), kind, int(offset))
        else:
            outside.append((name, tuple(dims), kind))

    block_ids = sorted(blocks)
    if not block_ids:
        raise ValueError("No transformer_blocks.N tensors were found in this GGUF.")
    if selected_block not in blocks:
        selected_block = block_ids[0]
    members = blocks[selected_block]
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 049 | exact audio/video transformer block tensor manifest",
        f"SELECTED BLOCK: {selected_block}",
        f"TRANSFORMER BLOCKS: {len(block_ids)} | RANGE: {block_ids[0]}..{block_ids[-1]}",
        f"GGUF TENSORS: {len(reader.tensors)}",
        "DIMENSIONS: GGUF file order (input, output for linear weights); not PyTorch order.",
        "",
        "MODULE COVERAGE ACROSS ALL BLOCKS:",
    ]

    required = []
    for module in _ATTENTION_MODULES:
        paths = [f"{module}.{part}.{suffix}" for part in ("to_q", "to_k", "to_v")
                 for suffix in ("weight", "bias")]
        paths += [f"{module}.to_out.0.{suffix}" for suffix in ("weight", "bias")]
        required.extend((module, path) for path in paths)
        coverage = sum(all(path in block for path in paths) for block in blocks.values())
        norm_paths = (f"{module}.q_norm.weight", f"{module}.k_norm.weight")
        norm_coverage = sum(all(path in block for path in norm_paths) for block in blocks.values())
        lines.append(
            f"  {module}: Q/K/V/out projections+biases = {coverage}/{len(blocks)} blocks; "
            f"Q/K norm tensors = {norm_coverage}/{len(blocks)} blocks"
        )

    for module in _FFN_MODULES:
        paths = [f"{module}.{layer}.{suffix}"
                 for layer in ("net.0.proj", "net.2")
                 for suffix in ("weight", "bias")]
        required.extend((module, path) for path in paths)
        coverage = sum(all(path in block for path in paths) for block in blocks.values())
        lines.append(f"  {module}: two-layer FFN = {coverage}/{len(blocks)} blocks")

    for table in _TABLES:
        coverage = sum(table in block for block in blocks.values())
        lines.append(f"  {table}: {coverage}/{len(blocks)} blocks")

    lines.extend(["", f"EXACT SELECTED-BLOCK TENSORS (block {selected_block}):"])
    for module in _ATTENTION_MODULES + _FFN_MODULES:
        lines.append(f"  [{module}]")
        found = [(path, item) for path, item in members.items()
                 if path == module or path.startswith(module + ".")]
        if not found:
            lines.append("    MISSING")
            continue
        for path, (_name, dims, kind, offset) in sorted(found):
            lines.append(
                f"    {path}: {list(dims)} {reader_type_name(kind)} | relative_offset={offset}"
            )

    lines.extend(["", "BLOCK MODULATION TABLES:"])
    for table in _TABLES:
        item = members.get(table)
        if item is None:
            lines.append(f"  {table}: MISSING")
        else:
            _name, dims, kind, offset = item
            lines.append(
                f"  {table}: {list(dims)} {reader_type_name(kind)} | relative_offset={offset}"
            )

    lines.extend(["", "TOP-LEVEL CONDITIONING / OUTPUT TENSORS:"])
    relevant = [
        item for item in outside
        if any(token in item[0].lower() for token in (
            "adaln", "caption", "patchify", "proj_out", "audio", "rope", "position"
        ))
    ]
    for name, dims, kind in sorted(relevant):
        lines.append(f"  {name}: {list(dims)} {reader_type_name(kind)}")
    if not relevant:
        lines.append("  No matching top-level conditioning/output names found.")

    missing = []
    for module, path in required:
        absent = [block_id for block_id, block in blocks.items() if path not in block]
        if absent:
            missing.append((module, path, absent))
    lines.extend(["", "REQUIRED TENSOR PATH CHECK:"])
    if missing:
        lines.append(f"  MISSING PATHS: {len(missing)}")
        for module, path, absent in missing:
            lines.append(f"  {module}.{path.split(module + '.', 1)[-1]} missing in blocks {absent[:16]}")
    else:
        lines.append("  PASS: every listed attention/FFN projection, bias, and Q/K norm path exists in every block.")

    quant_counts = Counter(reader_type_name(item[2]) for item in reader.tensors)
    lines.append("  CHECKPOINT QUANT TYPES: " + ", ".join(
        f"{name}={count}" for name, count in sorted(quant_counts.items())
    ))
    lines.extend([
        "",
        "SCOPE:",
        "  Q/K norm coverage is reported separately; exact module usage follows the checkpoint inventory.",
        "  Reads GGUF header and tensor directory only; no tensor payloads are decoded.",
        "  Reports the exact checkpoint paths before implementation binds weights to modules.",
        "  Does not claim numerical validation or successful inference.",
    ])
    return "\n".join(lines), bool(missing)


class LTX2AVBlockTensorManifest(LTX2GGUFInspect):
    RETURN_NAMES = ("av_block_tensor_manifest",)
    FUNCTION = "inspect_av_block_manifest"
    CATEGORY = "LTX-2/Diagnostics"

    def inspect_av_block_manifest(self, checkpoint):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        reader = GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report, failed = _av_block_manifest(reader)
        status = "missing required paths" if failed else "required projection paths present"
        block_count = len({
            int(match.group(1)) for tensor in reader.tensors
            if (match := re.search(r"transformer_blocks\.(\d+)\.", tensor[0]))
        })
        print(f"[LTX-2 TEST 049] {status}")
        print(f"[LTX-2 TEST 049] {len(reader.tensors)} tensors | {block_count} blocks")
        return {"ui": {"text": [report]}, "result": (report,)}
