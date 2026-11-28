"""Sample NVIDIA GPU memory usage to CSV while an H3 run is executing.

Run this in a second PowerShell window before starting a ComfyUI generation:
    python h3_gpu_memory_monitor.py --output pytorch_gpu.csv

Stop it with Ctrl+C after the H3 sampler completes. Repeat with a different
output filename for the Triton run. This records total device memory usage,
not process-specific allocation; close other GPU workloads for a cleaner
comparison. Sampling interval defaults to 200 ms.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import shutil
import subprocess
import time
from pathlib import Path


def read_memory() -> tuple[int, int, int]:
    command = [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    line = result.stdout.strip().splitlines()[0]
    values = [int(part.strip()) for part in line.split(",")]
    if len(values) != 3:
        raise RuntimeError(f"Unexpected nvidia-smi output: {line!r}")
    return values[0], values[1], values[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Log total NVIDIA GPU memory use during H3 generation."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.2)
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "nvidia-smi was not found on PATH. Install/update the NVIDIA "
            "driver or run this script from a shell where nvidia-smi works."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    used, free, total = read_memory()
    baseline = used
    peak = used
    samples = 0

    print("H3 GPU memory monitor")
    print(f"Output: {args.output.resolve()}")
    print(f"Baseline used: {baseline} MiB")
    print(f"Device total:  {total} MiB")
    print(f"Sampling every {args.interval:.3f}s. Press Ctrl+C to stop.")

    try:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["timestamp_local", "used_mib", "free_mib", "total_mib"]
            )
            while True:
                used, free, total = read_memory()
                timestamp = dt.datetime.now().astimezone().isoformat()
                writer.writerow([timestamp, used, free, total])
                handle.flush()
                peak = max(peak, used)
                samples += 1
                time.sleep(args.interval)
    except KeyboardInterrupt:
        pass

    print("\nMonitoring stopped.")
    print(f"Samples:              {samples}")
    print(f"Baseline used:        {baseline} MiB")
    print(f"Peak used:            {peak} MiB")
    print(f"Peak increase:        {peak - baseline} MiB")
    print(f"CSV:                  {args.output.resolve()}")
    print(
        "Note: values are whole-device usage and may include other GPU "
        "processes. The 200 ms polling interval can miss shorter spikes."
    )


if __name__ == "__main__":
    main()
