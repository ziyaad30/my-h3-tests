"""Compare two completed MiniMax H3 ComfyUI A/B runs.

This utility does not run ComfyUI or change the H3 implementation. Run the
same workflow twice (same checkpoint, prompt, seed, dimensions, frames,
steps and LoRA): once with H3_TRITON_ATTENTION unset, once with it set to 1.
Save both video and audio LATENT outputs and retain each run's console log.

Example:
    python compare_h3_ab.py \
        --pytorch-log pytorch_run.log --triton-log triton_run.log \
        --pytorch-video pytorch_video.latent --triton-video triton_video.latent \
        --pytorch-audio pytorch_audio.latent --triton-audio triton_audio.latent

The script reports the sampler's own elapsed time from the exact
"[H3 Sampler] Joint audio/video sampling completed in ...s." log line,
plus tensor shape, finite checks and numerical differences for both
modalities. It does not claim perceptual equivalence from tensor metrics.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import torch

ELAPSED_RE = re.compile(
    r"\[H3 Sampler\] Joint audio/video sampling completed in "
    r"([0-9]+(?:\.[0-9]+)?)s\."
)


def load_log_time(path: Path) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = ELAPSED_RE.findall(text)
    if not matches:
        raise ValueError(
            f"No H3 sampler completion time found in {path}. Expected the "
            "exact '[H3 Sampler] Joint audio/video sampling completed in ...s.' line."
        )
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one completed H3 sampling run in {path}; "
            f"found {len(matches)}. Supply a log containing only one run."
        )
    return float(matches[0])


def find_sample_tensor(value: Any, path: str = "root") -> torch.Tensor:
    """Find a unique tensor under a ComfyUI LATENT 'samples' field."""
    found: list[tuple[str, torch.Tensor]] = []

    def visit(obj: Any, location: str) -> None:
        if isinstance(obj, dict):
            for key, child in obj.items():
                child_path = f"{location}.{key}"
                if key == "samples" and isinstance(child, torch.Tensor):
                    found.append((child_path, child))
                elif isinstance(child, (dict, list, tuple)):
                    visit(child, child_path)
        elif isinstance(obj, (list, tuple)):
            for index, child in enumerate(obj):
                if isinstance(child, (dict, list, tuple)):
                    visit(child, f"{location}[{index}]")

    visit(value, path)
    if not found:
        raise ValueError(
            f"No tensor stored under a 'samples' key in {path}. "
            "Supply a ComfyUI LATENT .latent/.pt/.pth file."
        )
    if len(found) != 1:
        locations = ", ".join(name for name, _ in found)
        raise ValueError(
            f"Found multiple 'samples' tensors in {path}: {locations}. "
            "Save each modality output separately."
        )
    return found[0][1].detach().to(device="cpu", dtype=torch.float64)


def load_latent(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(path)
    # These are user-supplied local ComfyUI output files. weights_only=False
    # is needed for older ComfyUI saves that contain ordinary Python metadata.
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return find_sample_tensor(payload, str(path))


def compare_tensor(label: str, reference: torch.Tensor, candidate: torch.Tensor) -> None:
    print(f"\n{label}")
    print(f"  PyTorch shape: {tuple(reference.shape)}")
    print(f"  Triton shape:  {tuple(candidate.shape)}")
    if reference.shape != candidate.shape:
        print("  RESULT: INCOMPARABLE — tensor shapes differ")
        return

    ref_finite = bool(torch.isfinite(reference).all().item())
    cand_finite = bool(torch.isfinite(candidate).all().item())
    print(f"  PyTorch finite: {ref_finite}")
    print(f"  Triton finite:  {cand_finite}")
    if not ref_finite or not cand_finite:
        print("  RESULT: INVALID — at least one tensor contains NaN/Inf")
        return

    difference = (candidate - reference).abs()
    ref_rms = reference.square().mean().sqrt().item()
    diff_rms = difference.square().mean().sqrt().item()
    relative_rms = diff_rms / max(ref_rms, 1.0e-30)
    print(f"  Max absolute difference:  {difference.max().item():.9g}")
    print(f"  Mean absolute difference: {difference.mean().item():.9g}")
    print(f"  RMS difference:           {diff_rms:.9g}")
    print(f"  PyTorch reference RMS:    {ref_rms:.9g}")
    print(f"  Relative RMS difference:  {relative_rms:.9g}")
    print(
        "  Exact tensor equality:    "
        f"{torch.equal(reference, candidate)}"
    )
    print(
        "  RESULT: NUMERICALLY COMPARED — perceptual quality is not "
        "established by these statistics"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare saved video/audio latents and timing from two H3 runs."
    )
    for modality in ("video", "audio"):
        parser.add_argument(f"--pytorch-{modality}", type=Path, required=True)
        parser.add_argument(f"--triton-{modality}", type=Path, required=True)
    parser.add_argument("--pytorch-log", type=Path, required=True)
    parser.add_argument("--triton-log", type=Path, required=True)
    args = parser.parse_args()

    pt_seconds = load_log_time(args.pytorch_log)
    tr_seconds = load_log_time(args.triton_log)

    print("=" * 76)
    print("MINIMAX H3 FULL-GENERATION A/B COMPARISON")
    print("=" * 76)
    print(f"PyTorch sampler time: {pt_seconds:.2f}s")
    print(f"Triton sampler time:  {tr_seconds:.2f}s")
    print(f"Time saved:           {pt_seconds - tr_seconds:+.2f}s")
    print(
        f"Relative speedup:     "
        f"{pt_seconds / tr_seconds:.4f}x"
    )
    print(
        "\nTiming is taken from the H3 sampler's own completion message. "
        "It excludes VAE decoding and other workflow nodes."
    )

    for modality in ("video", "audio"):
        pt_path = getattr(args, f"pytorch_{modality}")
        tr_path = getattr(args, f"triton_{modality}")
        pt_tensor = load_latent(pt_path)
        tr_tensor = load_latent(tr_path)
        compare_tensor(
            f"{modality.upper()} LATENT COMPARISON",
            pt_tensor,
            tr_tensor,
        )
        del pt_tensor, tr_tensor

    print("\n" + "=" * 76)
    print("Comparison complete. Review outputs visually/listen to audio as well.")
    print("=" * 76)


if __name__ == "__main__":
    main()
