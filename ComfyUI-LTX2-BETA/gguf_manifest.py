"""Header-only GGUF inventory for the LTX-2 19B distilled beta checkpoint."""
from __future__ import annotations

import os
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

META_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0",
    7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8",
    33: "Q4_0_8_8", 34: "TQ1_0", 35: "TQ2_0",
}
BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.(\d+)\.(.+)$")
MODULES = (
    "attn1", "attn2", "audio_attn1", "audio_attn2",
    "audio_to_video_attn", "video_to_audio_attn", "ff", "audio_ff",
)


class GGUFHeader:
    def __init__(self, path: Path):
        self.path = path
        self.file_size = path.stat().st_size
        self.metadata = {}
        self.tensors = []
        self.version = 0
        self.alignment = 32
        self._parse()

    def _read(self, stream, count):
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Unexpected end of GGUF header")
        return data

    def _unpack(self, stream, fmt):
        return struct.unpack(fmt, self._read(stream, struct.calcsize(fmt)))[0]

    def _string(self, stream):
        size = self._unpack(stream, "<Q")
        if size > self.file_size or size > 16_777_216:
            raise ValueError(f"Unsafe GGUF string length: {size}")
        return self._read(stream, size).decode("utf-8", errors="replace")

    def _value(self, stream, kind):
        if kind in META_FORMATS:
            return self._unpack(stream, META_FORMATS[kind])
        if kind == 8:
            return self._string(stream)
        if kind == 9:
            item_type = self._unpack(stream, "<I")
            count = self._unpack(stream, "<Q")
            if count > 2_000_000:
                raise ValueError(f"Unsafe GGUF metadata array length: {count}")
            values = []
            keep = count <= 64
            for _ in range(count):
                value = self._value(stream, item_type)
                if keep:
                    values.append(value)
            return values if keep else f"<array:{count}>"
        raise ValueError(f"Unsupported GGUF metadata type: {kind}")

    def _parse(self):
        with self.path.open("rb") as stream:
            if self._read(stream, 4) != b"GGUF":
                raise ValueError("Selected file is not a GGUF checkpoint")
            self.version = self._unpack(stream, "<I")
            if self.version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {self.version}")
            tensor_count = self._unpack(stream, "<Q")
            metadata_count = self._unpack(stream, "<Q")
            if tensor_count > 2_000_000 or metadata_count > 100_000:
                raise ValueError("GGUF header counts exceed safety limits")
            for _ in range(metadata_count):
                key = self._string(stream)
                kind = self._unpack(stream, "<I")
                self.metadata[key] = self._value(stream, kind)
            self.alignment = int(self.metadata.get("general.alignment", 32))
            if self.alignment <= 0 or self.alignment & (self.alignment - 1):
                raise ValueError(f"Invalid GGUF alignment: {self.alignment}")
            names = set()
            for _ in range(tensor_count):
                name = self._string(stream)
                if name in names:
                    raise ValueError(f"Duplicate GGUF tensor name: {name}")
                names.add(name)
                rank = self._unpack(stream, "<I")
                if rank < 1 or rank > 4:
                    raise ValueError(f"Invalid tensor rank for {name}: {rank}")
                dims = tuple(self._unpack(stream, "<Q") for _ in range(rank))
                kind = self._unpack(stream, "<I")
                offset = self._unpack(stream, "<Q")
                self.tensors.append((name, dims, kind, offset))
            self.data_offset = ((stream.tell() + self.alignment - 1) // self.alignment) * self.alignment
        if self.data_offset > self.file_size:
            raise ValueError("GGUF tensor data offset lies beyond end of file")
        for name, _dims, _kind, offset in self.tensors:
            if self.data_offset + offset >= self.file_size:
                raise ValueError(f"Tensor offset lies beyond end of file: {name}")


def _resolve_checkpoint(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    try:
        import folder_paths
        for folder in ("diffusion_models", "checkpoints"):
            resolved = folder_paths.get_full_path(folder, value)
            if resolved and Path(resolved).is_file():
                return Path(resolved).resolve()
    except Exception:
        pass
    raise FileNotFoundError(f"Could not resolve LTX-2 GGUF checkpoint: {value}")


def inspect_gguf(path_text: str) -> str:
    path = _resolve_checkpoint(path_text)
    reader = GGUFHeader(path)
    blocks = defaultdict(list)
    outside = []
    for name, dims, kind, offset in reader.tensors:
        match = BLOCK_RE.search(name)
        item = (name, dims, kind, offset)
        if match:
            blocks[int(match.group(1))].append(item)
        else:
            outside.append(item)

    block_ids = sorted(blocks)
    expected_ids = list(range(48))
    contiguous = block_ids == expected_ids
    quant_counts = Counter(GGML_TYPES.get(item[2], f"TYPE_{item[2]}") for item in reader.tensors)
    module_coverage = {}
    for module in MODULES:
        coverage = sum(any(re.search(rf"(?:^|\.){re.escape(module)}(?:\.|$)", t[0]) for t in members)
                       for members in blocks.values())
        module_coverage[module] = coverage

    lines = [
        f"FILE: {path.name}",
        f"SIZE: {reader.file_size:,} bytes",
        f"GGUF VERSION: {reader.version} | ALIGNMENT: {reader.alignment}",
        f"METADATA ENTRIES: {len(reader.metadata)} | TENSORS: {len(reader.tensors)}",
        f"ARCHITECTURE: {reader.metadata.get('general.architecture', '<not present>')}",
        f"BLOCKS: {len(block_ids)} | RANGE: {block_ids[0]}..{block_ids[-1]}" if block_ids else "BLOCKS: none found",
        f"EXPECTED 48 BLOCKS / CONTIGUOUS 0..47: {'PASS' if contiguous else 'REVIEW'}",
        "",
        "LTX METADATA:",
    ]
    ltx_metadata = [(key, value) for key, value in reader.metadata.items()
                    if key.startswith(("ltxv.", "ltx."))]
    lines.extend(f"  {key}: {value}" for key, value in ltx_metadata)
    if not ltx_metadata:
        lines.append("  No ltxv./ltx. metadata keys found.")
    lines.extend(["", "ATTENTION / FFN MODULE COVERAGE:"])
    lines.extend(f"  {name}: present in {count}/{len(block_ids)} blocks"
                 for name, count in module_coverage.items())
    lines.extend(["", "QUANTIZATION COUNTS:"])
    lines.extend(f"  {name}: {count}" for name, count in sorted(quant_counts.items()))

    selected = [block for block in (0, 10, 47) if block in blocks]
    lines.extend(["", "SELECTED BLOCK TENSOR SAMPLES (GGUF dimensions are file-order):"])
    for block in selected:
        lines.append(f"  BLOCK {block}: {len(blocks[block])} tensors")
        for name, dims, kind, _offset in blocks[block][:18]:
            lines.append(f"    {name}: {list(dims)} {GGML_TYPES.get(kind, f'TYPE_{kind}')}")
    lines.extend(["", "TOP-LEVEL / NON-BLOCK TENSOR SAMPLES:"])
    relevant = [item for item in outside if any(
        word in item[0].lower() for word in ("adaln", "caption", "patch", "proj", "audio", "rope", "position", "embedding")
    )]
    for name, dims, kind, _offset in relevant[:80]:
        lines.append(f"  {name}: {list(dims)} {GGML_TYPES.get(kind, f'TYPE_{kind}')}")
    if not relevant:
        lines.append("  No matching names found.")
    lines.extend([
        "",
        "SCOPE: Header and tensor directory only. No tensor payloads were read,",
        "no model weights were allocated, and no inference was performed.",
        "This report inventories the actual file; it does not infer missing tensor mappings.",
    ])
    return "\n".join(lines)


class LTX2GGUFManifest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "checkpoint_path": ("STRING", {
                "default": "models/diffusion_models/ltx-2-19b-distilled-Q3_K_S.gguf"
            })
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("manifest",)
    OUTPUT_NODE = True
    FUNCTION = "inspect"
    CATEGORY = "LTX-2 Beta/Validation"

    def inspect(self, checkpoint_path):
        report = inspect_gguf(checkpoint_path)
        print("[LTX-2 BETA B3.0] GGUF header manifest generated | payload_reads=0 | inference=0")
        return {"ui": {"text": [report]}, "result": (report,)}
