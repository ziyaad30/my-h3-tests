# PERF-07 — Pure PyTorch Q3_K/Q5_K backend

PERF-07 switches Q3_K/Q5_K matrix execution from Triton to native PyTorch CUDA operations.

- Default backend: `KQUANT_KERNEL = "torch"`
- Dequantization is performed in output-row chunks (`KQUANT_TORCH_ROW_CHUNK = 16`).
- The complete dequantized matrix is never materialized.
- Packed GGUF weights remain CUDA `uint8`.
- No Triton kernel is imported or executed on the default `torch` path.
- The previous Triton implementations remain selectable with `KQUANT_KERNEL = "tiled"` or `"batched"`.

Expected startup log:

```text
[LTX-2 PERF-07] Q3_K/Q5_K kernel=PyTorch CUDA | row_chunk=16 | Triton=off
```

The profiler identifies the run with `test=PERF-07`. Compare against PERF-06 at the same resolution, duration, steps, seed, prompt, and cleanup interval.

GPU numerical and performance validation is pending. Do not treat the implementation as validated until the target-GPU run completes successfully.
