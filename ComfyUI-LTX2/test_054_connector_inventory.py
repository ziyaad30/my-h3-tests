#!/usr/bin/env python3
"""Test 054: inventory and validate the LTX-2 distilled text connector header.

Only the safetensors header is read. All tensor names, shapes and dtypes are
written to the log so the connector implementation is based on the actual file,
not assumed module names.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

TEST_NUMBER = "054"
VIDEO_PREFIX = "model.diffusion_model.video_embeddings_connector."
AUDIO_PREFIX = "model.diffusion_model.audio_embeddings_connector."
AGGREGATE_KEY = "text_embedding_projection.aggregate_embed.weight"
EXPECTED_AGGREGATE_SHAPE = (3840, 188160)


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError("File is too small to be a safetensors file")
        header_len = struct.unpack("<Q", raw_len)[0]
        if not 0 < header_len <= 100_000_000:
            raise RuntimeError(f"Invalid safetensors header length: {header_len}")
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise RuntimeError("Truncated safetensors header")
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--connector", required=True)
    parser.add_argument("--log", default="test_054_connector_inventory.log")
    args = parser.parse_args()

    started = time.perf_counter()
    path = Path(args.connector)
    if not path.is_file():
        raise FileNotFoundError(path)

    header = read_header(path)
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    video = {k: v for k, v in entries.items() if k.startswith(VIDEO_PREFIX)}
    audio = {k: v for k, v in entries.items() if k.startswith(AUDIO_PREFIX)}
    aggregate = entries.get(AGGREGATE_KEY)

    errors: list[str] = []
    if aggregate is None:
        errors.append(f"Missing aggregate projection: {AGGREGATE_KEY}")
    else:
        shape = tuple(aggregate.get("shape", ()))
        if shape != EXPECTED_AGGREGATE_SHAPE:
            errors.append(f"Aggregate shape expected {EXPECTED_AGGREGATE_SHAPE}, found {shape}")
        if aggregate.get("dtype") != "BF16":
            errors.append(f"Aggregate dtype expected BF16, found {aggregate.get('dtype')}")

    if len(video) != 29:
        errors.append(f"Expected 29 video connector tensors, found {len(video)}")
    if len(audio) != 29:
        errors.append(f"Expected 29 audio connector tensors, found {len(audio)}")

    for modality, tensors in (("video", video), ("audio", audio)):
        for key, value in tensors.items():
            if value.get("dtype") != "BF16":
                errors.append(f"{modality} tensor {key} expected BF16, found {value.get('dtype')}")

    dtype_counts: dict[str, int] = {}
    for value in entries.values():
        dtype = value.get("dtype", "UNKNOWN")
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1

    lines = [
        f"[LTX-2 TEST {TEST_NUMBER}] Distilled connector header inventory",
        f"CONNECTOR: {path}",
        f"FILE SIZE: {path.stat().st_size:,} bytes",
        f"TOTAL TENSORS: {len(entries)}",
        f"DTYPE COUNTS: {dtype_counts}",
        f"VIDEO CONNECTOR TENSORS: {len(video)}",
        f"AUDIO CONNECTOR TENSORS: {len(audio)}",
        f"AGGREGATE: {AGGREGATE_KEY}",
        f"AGGREGATE SHAPE: {tuple(aggregate.get('shape', ())) if aggregate else 'MISSING'}",
        f"AGGREGATE DTYPE: {aggregate.get('dtype') if aggregate else 'MISSING'}",
        "WEIGHT READ: safetensors header only; tensor payloads were not loaded",
        "",
        "=== VIDEO CONNECTOR ===",
    ]
    lines.extend(f"{k} | {tuple(v.get('shape', ()))} | {v.get('dtype')}" for k, v in sorted(video.items()))
    lines += ["", "=== AUDIO CONNECTOR ==="]
    lines.extend(f"{k} | {tuple(v.get('shape', ()))} | {v.get('dtype')}" for k, v in sorted(audio.items()))
    lines += ["", "=== ERRORS ==="]
    lines.extend(errors or ["None"])
    passed = not errors
    lines += [f"RESULT: {'PASS' if passed else 'FAIL'}",
              f"TOTAL TIME: {time.perf_counter() - started:.3f} sec"]

    log_path = Path(args.log)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[LTX-2 TEST {TEST_NUMBER}] {'PASS' if passed else 'FAIL'}")
    print(f"VIDEO: {len(video)} tensors | AUDIO: {len(audio)} tensors | DTYPES: {dtype_counts}")
    print(f"LOG: {log_path.resolve()}")
    if errors:
        print(f"FIRST ERROR: {errors[0]}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[LTX-2 TEST {TEST_NUMBER}] FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
