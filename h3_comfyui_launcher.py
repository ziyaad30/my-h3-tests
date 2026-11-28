"""Launch ComfyUI with the H3 Triton attention switch set in Python.

Run this file from PyCharm instead of starting ComfyUI with its usual shortcut.
The environment variable is set on the ComfyUI process itself (not on this
launcher after ComfyUI has already started).

PyCharm configuration:
  Script path: this file
  Parameters: --comfyui-dir "FULL PATH TO YOUR COMFYUI FOLDER"
  Working directory: this file's folder

Any additional arguments after -- are forwarded to ComfyUI's main.py.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start ComfyUI with MiniMax H3 Triton attention enabled."
    )
    parser.add_argument(
        "--comfyui-dir",
        type=Path,
        required=True,
        help="Folder containing ComfyUI's main.py",
    )
    parser.add_argument(
        "--disable-triton",
        action="store_true",
        help="Start the ordinary PyTorch attention path for the baseline run.",
    )
    args, comfyui_args = parser.parse_known_args()

    comfyui_dir = args.comfyui_dir.expanduser().resolve()
    main_py = comfyui_dir / "main.py"
    if not main_py.is_file():
        parser.error(f"ComfyUI main.py was not found: {main_py}")

    # This assignment is the important part: it is placed in the environment
    # passed directly to the new ComfyUI process before Python starts it.
    child_env = os.environ.copy()
    if args.disable_triton:
        child_env.pop("H3_TRITON_ATTENTION", None)
        mode = "PyTorch baseline"
    else:
        child_env["H3_TRITON_ATTENTION"] = "1"
        mode = "Triton enabled"

    command = [sys.executable, str(main_py), *comfyui_args]
    print(f"Starting ComfyUI: {comfyui_dir}")
    print(f"H3 attention mode: {mode}")
    print(f"Python executable: {sys.executable}")
    print("The H3_TRITON_ATTENTION setting is applied to ComfyUI itself.")
    print("-" * 72, flush=True)

    try:
        completed = subprocess.run(
            command,
            cwd=str(comfyui_dir),
            env=child_env,
            check=False,
        )
    except KeyboardInterrupt:
        return 130
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
