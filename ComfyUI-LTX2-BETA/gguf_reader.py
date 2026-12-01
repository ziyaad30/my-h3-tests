"""Small, dependency-free GGUF metadata and tensor-directory reader."""
from __future__ import annotations

import os
import struct
from collections import Counter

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


class GGUFReader:
    def __init__(self, path: str):
        self.path = path
        self.metadata = {}
        self.tensors = []
        self.version = 0
        self.alignment = 32
        self.file_size = os.path.getsize(path)
        self._parse()

    def _read_exact(self, f, count):
        data = f.read(count)
        if len(data) != count:
            raise ValueError("Unexpected end of GGUF file")
        return data

    def _unpack(self, f, fmt):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self._read_exact(f, size))[0]

    def _string(self, f):
        length = self._unpack(f, "<Q")
        if length > self.file_size:
            raise ValueError("Invalid GGUF string length")
        return self._read_exact(f, length).decode("utf-8", errors="replace")

    def _meta_value(self, f, kind):
        if kind in META_FORMATS:
            return self._unpack(f, META_FORMATS[kind])
        if kind == 8:
            return self._string(f)
        if kind == 9:
            item_type = self._unpack(f, "<I")
            count = self._unpack(f, "<Q")
            if count > 2_000_000:
                raise ValueError("GGUF metadata array is unreasonably large")
            values = []
            keep = count <= 64
            for _ in range(count):
                value = self._meta_value(f, item_type)
                if keep:
                    values.append(value)
            return values if keep else f"<array:{count}>"
        raise ValueError(f"Unsupported GGUF metadata value type: {kind}")

    def _parse(self):
        with open(self.path, "rb") as f:
            if self._read_exact(f, 4) != b"GGUF":
                raise ValueError("Selected file is not GGUF")
            self.version = self._unpack(f, "<I")
            if self.version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {self.version}")
            tensor_count = self._unpack(f, "<Q")
            metadata_count = self._unpack(f, "<Q")
            if tensor_count > 2_000_000 or metadata_count > 100_000:
                raise ValueError("GGUF header counts exceed safety limits")
            for _ in range(metadata_count):
                key = self._string(f)
                kind = self._unpack(f, "<I")
                self.metadata[key] = self._meta_value(f, kind)
            self.alignment = int(self.metadata.get("general.alignment", 32))
            if self.alignment <= 0:
                raise ValueError("Invalid GGUF alignment")
            for _ in range(tensor_count):
                name = self._string(f)
                n_dims = self._unpack(f, "<I")
                if n_dims < 1 or n_dims > 4:
                    raise ValueError(f"Invalid tensor rank for {name}")
                dims = tuple(self._unpack(f, "<Q") for _ in range(n_dims))
                ggml_type = self._unpack(f, "<I")
                offset = self._unpack(f, "<Q")
                self.tensors.append((name, dims, ggml_type, offset))
            self.data_offset = ((f.tell() + self.alignment - 1) // self.alignment) * self.alignment

    def tensor_nbytes(self, dims, ggml_type):
        """Return the encoded payload size for supported GGML tensor types."""
        elements = 1
        for dim in dims:
            elements *= int(dim)
        layouts = {
            0: (1, 4), 1: (1, 2), 30: (1, 2),
            11: (256, 110), 13: (256, 176),
        }
        if ggml_type not in layouts:
            raise ValueError(
                f"Payload sizing is not implemented for GGML type "
                f"{GGML_TYPES.get(ggml_type, ggml_type)}"
            )
        block_elements, block_bytes = layouts[ggml_type]
        if elements % block_elements:
            raise ValueError(
                f"Tensor element count {elements} is not divisible by "
                f"the {block_elements}-element quantization block"
            )
        return (elements // block_elements) * block_bytes

    def read_tensor_payload(self, tensor_name):
        """Read one complete supported tensor payload after validating its file range."""
        matches = [item for item in self.tensors if item[0] == tensor_name]
        if len(matches) != 1:
            raise KeyError(f"Expected one tensor named {tensor_name!r}; found {len(matches)}")
        name, dims, ggml_type, relative_offset = matches[0]
        payload_size = self.tensor_nbytes(dims, ggml_type)
        absolute_offset = self.data_offset + int(relative_offset)
        if absolute_offset < self.data_offset or absolute_offset + payload_size > self.file_size:
            raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
        with open(self.path, "rb") as f:
            f.seek(absolute_offset)
            data = f.read(payload_size)
        if len(data) != payload_size:
            raise IOError(f"Short payload read for tensor: {name}")
        return {
            "name": name, "dims": tuple(dims), "ggml_type": ggml_type,
            "relative_offset": int(relative_offset), "absolute_offset": absolute_offset,
            "payload_size": payload_size, "data": data,
        }

    def read_tensor_sample(self, tensor_name, max_bytes=32):
        """Read only a bounded prefix of one tensor payload."""
        matches = [item for item in self.tensors if item[0] == tensor_name]
        if len(matches) != 1:
            raise KeyError(f"Expected one tensor named {tensor_name!r}; found {len(matches)}")
        name, dims, ggml_type, relative_offset = matches[0]
        payload_size = self.tensor_nbytes(dims, ggml_type)
        absolute_offset = self.data_offset + int(relative_offset)
        if absolute_offset < self.data_offset or absolute_offset + payload_size > self.file_size:
            raise ValueError(f"Tensor payload range is outside the GGUF file: {name}")
        count = min(max(0, int(max_bytes)), payload_size)
        with open(self.path, "rb") as f:
            f.seek(absolute_offset)
            sample = f.read(count)
        if len(sample) != count:
            raise IOError(f"Short sample read for tensor: {name}")
        return {
            "name": name, "dims": tuple(dims), "ggml_type": ggml_type,
            "relative_offset": int(relative_offset), "absolute_offset": absolute_offset,
            "payload_size": payload_size, "sample": sample,
        }

    def report(self, max_tensors=12):
        counts = Counter(GGML_TYPES.get(t[2], f"TYPE_{t[2]}") for t in self.tensors)
        lines = [
            f"FILE: {os.path.basename(self.path)} ({self.file_size / 1e9:.2f} GB)",
            f"GGUF v{self.version} | tensors: {len(self.tensors)} | alignment: {self.alignment}",
        ]
        for key in ("general.architecture", "general.name", "general.file_type",
                    "ltxv.context_dim", "ltxv.num_attention_heads",
                    "ltxv.num_layers", "ltxv.patch_size"):
            if key in self.metadata:
                lines.append(f"{key}: {self.metadata[key]}")
        lines.append("QUANT TYPES: " + ", ".join(
            f"{name}={count}" for name, count in sorted(counts.items())
        ))
        lines.append(f"TENSOR SAMPLE (first {min(max_tensors, len(self.tensors))}):")
        for name, dims, kind, _ in self.tensors[:max_tensors]:
            lines.append(f"{name} {list(dims)} {GGML_TYPES.get(kind, 'TYPE_' + str(kind))}")
        return "\n".join(lines)
