# LTX-2 19B — ComfyUI experiment

Experimental implementation for the LTX-2 19B distilled GGUF path.

## First milestone: Test 001

This branch adds a ComfyUI node that reads a selected GGUF checkpoint's header and tensor directory. It does not load model weights or run inference yet.

1. Copy `ComfyUI-LTX2` into `ComfyUI/custom_nodes/`.
2. Put the LTX-2 distilled Q3_K_S GGUF in `ComfyUI/models/diffusion_models/`.
3. Restart ComfyUI.
4. Add **LTX-2 GGUF Inspect (Test 001)** from **LTX-2/Diagnostics**.
5. Select the checkpoint and queue the workflow.

Expected console output is deliberately short:
- `[LTX-2 TEST 001] GGUF header inspection passed`
- tensor count and GGUF version

The node's STRING output contains a compact metadata and tensor sample report.

## Second milestone: Test 002

Adds **LTX-2 Structure Inspect (Test 002)** in the same category. It scans the complete GGUF tensor directory (names, dimensions and quant types only) and reports detected transformer block indices, audio/video/shared tensor-name groups, attention/feed-forward/modulation/projection samples, and selected metadata. It does not read tensor payloads, allocate model weights, or run inference.

Use the same checkpoint dropdown. The STRING output contains the structure report; the console prints only the versioned test line and tensor/block counts.

## Third milestone: Test 003

Adds **LTX-2 Tensor Inventory (Test 003)**. This diagnostic groups exact tensor paths across transformer blocks, reports per-path dimensions and quantization types, counts the actual first-level module names (for example, attention submodules), and lists all tensors outside the transformer blocks. It does not load tensor payloads or run inference.

Use the same GGUF dropdown. The STRING output contains the inventory; the console prints only a short versioned test line.

## Development rules

- Keep this implementation isolated from `ComfyUI-H3`.
- Test through ComfyUI nodes, not standalone scripts.
- Keep console diagnostics short and versioned.
- Do not claim model compatibility until tensor layouts and operations are verified.


## Fourth milestone: Test 004

Adds **LTX-2 Architecture Audit (Test 004)**. It turns the GGUF tensor directory into a dimension-oriented block blueprint: expected module presence across blocks, attention projection shapes, FFN shapes, modulation paths, and top-level conditioning/projection tensors. Dimensions are explicitly reported in GGUF file order. It does not load tensor payloads or run inference, and it does not claim to determine attention head counts, RoPE details, operation ordering, or gate equations.

Run it from **LTX-2/Diagnostics** using the same checkpoint dropdown. Console output is limited to the versioned test line and tensor/block counts.


## Fifth milestone: Test 005

Adds **LTX-2 Reference Architecture (Test 005)**. This compares all six attention modules' checkpoint projection dimensions against the official Lightricks transformer configuration and documents the official block execution order. The 32-head video/audio configurations are reference defaults; projection shapes validate the inner dimensions but do not independently encode head counts. The node reads only the GGUF tensor directory and does not load weights or run inference.

The upstream reference is `Lightricks/LTX-2`, specifically `packages/ltx-core/src/ltx_core/model/transformer/transformer.py` and `model.py`.


## Sixth milestone: Test 006

Adds **LTX-2 Reference Operations Audit (Test 006)**. This diagnostic documents the upstream LTX-2 transformer operation semantics alongside the checkpoint's GGUF metadata and Q/K normalization tensor inventory. It covers reference video/audio head configurations, RoPE defaults and positional grids, RMSNorm placement, attention projections, AdaLN modulation, gated residuals, cross-modal snapshots, and FFN activation/expansion.

Important: upstream defaults are explicitly labelled as reference defaults, not checkpoint metadata. The node reports matching configuration metadata when present and does not infer missing settings from tensor shapes. It reads only the GGUF header and tensor directory; it does not read tensor payloads, load weights, or run inference.

Run **LTX-2 Reference Operations Audit (Test 006)** from **LTX-2/Diagnostics** using the same checkpoint dropdown.


## Seventh milestone: Test 007

Adds **LTX-2 Checkpoint Parameter Audit (Test 007)**. This inventories the actual checkpoint tensor directory by parameter family (normalization, biases, modulation, projections, conditioning/embeddings, and other block parameters). It reports exact paths, GGUF-order dimensions, quantization types, per-path block coverage, per-block family counts, and all non-block tensors. It does not load tensor payloads or run inference.


## Eighth milestone: Test 008

Adds **LTX-2 Tensor Payload Probe (Test 008)**. This is the first test that reads bytes from the GGUF tensor data section. It calculates the aligned data-section offset and encoded payload sizes for F32, BF16, Q3_K, and Q5_K, then reads at most 32 bytes from one representative tensor. F32/BF16 samples are decoded for display; Q3_K/Q5_K samples remain raw bytes. It does not allocate full weight tensors, dequantize K-quants, or run inference.

Run each sample type separately from **LTX-2/Diagnostics**. The first recommended check is **F32 norm**, followed by **Q3_K attention projection** and **Q5_K attention projection**.


## Ninth milestone: Test 009

Adds **LTX-2 Tensor Payload Sweep (Test 009)**. One node execution performs bounded 32-byte reads from representative F32, BF16, Q3_K, and Q5_K tensors. It reports each tensor's dimensions, type, relative and absolute offsets, calculated payload size, sample bytes, and decoded scalar values for F32/BF16. The report gives a combined pass/fail count. It does not dequantize K-quants, allocate full weight tensors, or run inference.

Run **LTX-2 Tensor Payload Sweep (Test 009)** once from **LTX-2/Diagnostics**. This replaces the need to select and run the four Test008 sample types individually.


## Tenth milestone: Test 010

Adds **LTX-2 K-Quant Dequant Probe (Test 010)**. It reads one complete 256-value Q3_K or Q5_K block (110 or 176 encoded bytes) from a representative attention projection and decodes it to 256 FP32 values. The report includes the first 16 decoded values, min/max/mean, and finite-value count. The packed layouts and scale unpacking follow the upstream GGML Python reference implementation in `gguf-py/gguf/quants.py`.

This is a single-block decoder test only. It does not yet compare against a separately executed GGML decoder, perform matrix multiplication, allocate a full tensor, or run inference. Run both sample types separately from **LTX-2/Diagnostics**.

## Code layout

The diagnostics are split into focused Python modules so new tests do not keep expanding one registration script:

- `base.py`: GGUF checkpoint discovery, path resolution, shared reader helpers, and the Test 001 base node.
- `structure_diagnostics.py`: tensor-directory and reference-architecture diagnostics (Tests 002–007).
- `payload_diagnostics.py`: bounded payload, K-quant dequantization, and reference-comparison diagnostics (Tests 008–011).
- `nodes.py`: imports the node classes and contains only the ComfyUI registration dictionaries.

New diagnostic implementations should go into the relevant module. Keep `nodes.py` limited to imports and registrations.

### Test 012 — K-Quant Full-Tensor Compare

Compares every decoded value in one complete representative Q3_K or Q5_K attention projection tensor against the independently installed `gguf-py` decoder. The encoded tensor is read and decoded in bounded chunks; it does not load the full checkpoint or perform matrix multiplication.

The report includes the number of quantization blocks and values compared, finite-value count, maximum absolute difference, and exact mismatch count. A pass requires exact equality for every decoded float value in the selected tensor.


### Test 013 — K-Quant Streaming Matrix-Vector Comparison

Runs a deterministic matrix-vector product using the local Q3_K or Q5_K decoder in row-aligned chunks, then compares the output against a matrix-vector product using the complete matrix independently dequantized by `gguf-py`. The reference path temporarily holds the decoded reference matrix in memory; the local path streams decoded rows. This is a CPU/NumPy validation, not a custom GPU kernel or transformer execution test.


### Test 014 — K-Quant CUDA Matrix-Vector Comparison

Runs the local Q3_K or Q5_K decoder on bounded matrix chunks, transfers each decoded chunk to CUDA, and performs the matrix-vector product with PyTorch on the GPU. Each corresponding chunk is independently decoded by `gguf-py` and multiplied on CPU with NumPy. The output vectors are compared with `rtol=1e-4` and `atol=1e-4`. CUDA is required; there is no CPU fallback. This validates staged CUDA matrix-vector execution, not a fused quantized CUDA kernel or transformer inference.



### Test 015 — Triton CUDA Capability

Checks that Triton is installed in the ComfyUI Python environment and can compile and execute a small CUDA kernel on the active GPU. It reports the GPU name, compute capability, PyTorch version, Triton version, and exact output comparison for 4,096 values. CUDA is required; there is no CPU fallback.

This is a runtime capability check only. It does not yet decode packed Q3_K/Q5_K values inside Triton, perform fused quantized matrix-vector multiplication, or run transformer inference. The test and planned fused-kernel path do not use `torch.compile`; Triton JIT is used directly. Triton remains optional for importing the custom-node package. Run **LTX-2 Triton CUDA Capability (Test 015)** from **LTX-2/Diagnostics**.

### Test 016 — Fused Triton Q3_K/Q5_K Matrix-Vector Comparison

Adds **LTX-2 Fused K-Quant Triton MatVec (Test 016)**. Select Q3_K or Q5_K. The node transfers the selected projection's packed bytes to CUDA; a Triton JIT kernel decodes the packed quantization values and accumulates each output row's matrix-vector product directly on the GPU. It does not create a decoded FP32 weight matrix on the GPU.

The reference path independently decodes row-aligned chunks with the installed `gguf-py` decoder and computes the matrix-vector product with NumPy on the CPU. The output vectors are compared with `rtol=1e-4` and `atol=1e-4`. CUDA and `gguf-py` are required; there is no CPU fallback for the fused kernel. This test does not execute a transformer block or run model inference.

Run both **Q3_K** and **Q5_K** separately from **LTX-2/Diagnostics**. Test 016 is the first packed-weight Triton matvec test; it must pass both formats before this kernel is treated as validated.

### Test 017 — Fused Triton Q3_K/Q5_K Batched Linear

Adds **LTX-2 Fused K-Quant Triton Batched Linear (Test 017)**. It applies the selected packed Q3_K or Q5_K projection to four distinct input vectors in a single two-dimensional Triton launch. The kernel decodes the packed weights on the GPU and writes a four-row output matrix; it does not allocate a decoded FP32 weight matrix on the GPU.

The reference independently decodes row-aligned weight chunks with `gguf-py` and computes the four-vector matrix product with NumPy on the CPU. Results are compared with `rtol=1e-4` and `atol=1e-4`. Run Q3_K and Q5_K separately. This validates a batched quantized linear operation only; it does not yet validate transformer block execution, performance, or model inference.


### Test 018 — Reusable Packed K-Quant Linear Token Sweep

Adds **LTX-2 Fused K-Quant Triton Token Sweep (Test 018)** and extracts the packed-weight launch into a reusable `_fused_kquant_linear` operation. The operation accepts packed Q3_K/Q5_K weights, a two-dimensional input matrix shaped `[tokens, input_features]`, and an output matrix shaped `[tokens, output_features]`.

The ComfyUI test runs the same projection at 1, 4, 8, and 16 tokens and compares each result against independent row-chunk decoding with `gguf-py` plus NumPy matrix multiplication. It reports correctness for each token count. This is still a single linear projection test: it does not yet measure representative transformer throughput, reuse decoded weights across token vectors inside a Triton program, or execute a transformer block.


### Test 019 — Tiled Packed K-Quant Triton Linear

Adds **LTX-2 Tiled K-Quant Triton Linear (Test 019)**. Each Triton program handles one output row and a tile of up to four token vectors. It decodes each 256-value Q3_K or Q5_K block once in that program, broadcasts the decoded values across the token tile, and accumulates the token projections. The final partial token tile is masked using the actual token count.

The node compares token counts 1, 4, 8, and 16 against the same independent `gguf-py` chunk-decoded NumPy reference used by Test 017. This validates numerical correctness of the tiled mapping; it does not yet establish a speedup. Run Test 019 for both Q3_K and Q5_K before using the kernel in transformer layers.

### Test 020 — Packed K-Quant Triton Kernel Benchmark

Adds **LTX-2 K-Quant Triton Kernel Benchmark (Test 020)**. It compares the Test 017 batched kernel with the Test 019 tiled kernel using the same packed projection weights and identical input matrices at 1, 4, 8, and 16 tokens.

Both kernels are warmed up before timing. CUDA events measure GPU execution over 50 launches per round and five rounds per kernel; the report uses the median per-launch latency and calculates tokens per second and tiled speedup. Packed-weight upload, input construction, CPU reference decoding, and file I/O are excluded from timed regions. Measurement order alternates between kernels to reduce systematic order bias.

Run Q3_K and Q5_K separately. The result is an isolated linear-kernel benchmark, not a transformer-layer or end-to-end inference benchmark. Do not infer a general speedup from one token count or one quantization format; use the per-token results.

### Test 021 — Reusable Packed K-Quant Linear Layer

Adds `quant_linear.py` with `LTX2KQuantLinear`, a reusable CUDA linear-projection object loaded from one Q3_K or Q5_K GGUF tensor. It reads and uploads the packed tensor once, keeps the encoded bytes resident on the GPU, and does not expand the weight matrix to FP32.

The call interface accepts a CUDA FP32 activation matrix shaped `[tokens, in_features]` and an optional FP32 bias vector. It dispatches one-token and smaller calls to the Test 017 batched kernel, and calls with four or more tokens to the Test 019 tiled kernel. Bias is added after the quantized projection. The first implementation deliberately requires CUDA FP32 activations; other activation dtypes and fused bias handling are not claimed.

**LTX-2 Reusable K-Quant Linear Check (Test 021)** validates GGUF loading, persistent packed-weight storage, token-count dispatch, and optional bias addition at 1, 4, 8, and 16 tokens. It compares against independent `gguf-py` chunk decoding and NumPy matrix multiplication. This is the first reusable layer interface, not yet a complete transformer projection path: normalization, attention, RoPE, residual/gating, and full model execution remain to be integrated and validated.

### Test 022 — Real Q Projection, Checkpoint Bias, and Q RMSNorm

Adds **LTX-2 Real Q Projection + RMSNorm Check (Test 022)**. Unlike Test 021's synthetic bias, this check reads the selected checkpoint's actual `attn1.to_q.weight`, `attn1.to_q.bias`, and `attn1.q_norm.weight` tensors. It supports F32/BF16 bias and norm vectors and Q3_K/Q5_K packed projection weights.

The test applies the reusable quantized linear layer, adds the checkpoint bias, and applies the checkpoint's full-width Q RMSNorm (4096 learned values) with epsilon 1e-6. The upstream LTX-2 implementation constructs this as `RMSNorm(inner_dim)` before the attention backend reshapes Q into 32 heads × 128 dimensions; it is not a separate 128-value RMSNorm per head. The reference independently decodes the packed projection with `gguf-py` and performs the projection, bias addition, and full-width RMSNorm with NumPy on CPU. It checks 1-token and 4-token dispatch paths.

This is a real checkpoint projection plus normalization test. It does not yet apply RoPE or execute attention.


### Test 023 — Real Q/K Projection, RMSNorm, and Video RoPE

Adds **LTX-2 Real Q/K + RMSNorm + RoPE Check (Test 023)**. It reads the selected checkpoint block's actual Q and K Q3_K/Q5_K projection matrices, projection biases, and full-width Q/K RMSNorm vectors. Both projections use the reusable packed CUDA linear layer.

After projection and RMSNorm, the test applies LTX-2 split 3-axis video RoPE with theta 10000, max-position grid [20, 2048, 2048], and midpoint handling for position ranges. The test uses explicit synthetic temporal/height/width position ranges; it does not claim to validate positions produced by the full video patchification pipeline. The GPU-side frequency grid uses LTX-2's double-precision NumPy generator before conversion to FP32, matching the independent reference and avoiding the measurable high-frequency rounding difference of the FP32 torch.pow generator.

For 1-token and 4-token inputs, Q and K outputs are compared against an independent NumPy reference that separately decodes the packed checkpoint matrices with gguf-py and computes projection, bias, RMSNorm, frequency construction, and RoPE. This validates the Q/K projection-to-RoPE path, not attention scores, softmax, V projection, output projection, masking, or a full transformer block. Run both Q3_K and Q5_K.

### Test 024 — Real Video Self-Attention

Adds **LTX-2 Real Video Self-Attention Check (Test 024)**. It loads one checkpoint video self-attention module and exercises its actual Q, K, V, and output projection matrices and biases. Q/K use the checkpoint's full-width RMSNorm vectors and split 3-axis video RoPE; V is projected without Q/K normalization or RoPE. The test then performs unmasked bidirectional scaled dot-product attention with 32 heads × 128 dimensions, applies softmax, merges the heads, and runs the output projection.

The independent CPU reference decodes each selected Q3_K/Q5_K matrix with gguf-py and computes the projections, RMSNorm, RoPE, attention scores, softmax, attended values, and output projection with NumPy. Both 1-token and 4-token cases are checked with rtol=1e-4 and atol=1e-4. The test resolves the output projection tensor name from the actual GGUF tensor directory rather than assuming its serialized suffix.

Run **Q3_K** and **Q5_K** separately. Q3_K selects block 10 and Q5_K selects block 0, matching Test 023. This validates the isolated video self-attention module, not AdaLN input modulation, residual addition, cross-attention, FFN, production patchifier positions, or a complete transformer block. CUDA and the installed gguf-py package are required; there is no CPU fallback.


### Test 025 — Real Video Text Cross-Attention

Adds **LTX-2 Real Video Text Cross-Attention Check (Test 025)**. It loads the selected block's actual video `attn2` Q/K/V/output projection matrices and biases, plus its stored full-width Q/K RMSNorm vectors. Deterministic synthetic video-query inputs and synthetic text-context inputs are projected using the packed Q3_K/Q5_K Triton linear path. The test applies Q/K RMSNorm, then unmasked cross-attention and the output projection. No RoPE is applied, matching the official `BasicAVTransformerBlock._apply_text_cross_attention` call path.

The independent CPU reference separately decodes the checkpoint matrices with `gguf-py` and computes projections, normalization, attention scores, softmax, attended values, and output projection with NumPy. It checks 1 and 4 video query tokens against 5 text-context tokens. This validates the video text-cross-attention module with already-projected-width context vectors; it does not validate the text encoder, caption projection, context masks, prompt AdaLN, or complete block residual path. Run both Q3_K and Q5_K.




### Test 026 — Real Video Feed-Forward Network

Adds **LTX-2 Real Video FFN Check (Test 026)**. It validates the selected block's actual video FFN projections, `ff.net.0.proj` and `ff.net.2`, including checkpoint biases, using the Q3_K or Q5_K packed projection path. The activation is the official LTX-2 `GELUApprox` implementation: PyTorch GELU with `approximate="tanh"`. The independent CPU reference decodes the matrices with `gguf-py` and computes both projections and the activation with NumPy. It checks 1- and 4-token inputs for Q3_K (block 10) and Q5_K (block 0). This validates the FFN module, not its preceding AdaLN modulation or gated residual.

### Test 027 — Real Video FFN AdaLN and Gated Residual

Adds **LTX-2 Real Video FFN AdaLN + Gated Residual Check (Test 027)**. It reads the selected block's actual six-group `scale_shift_table` and uses its FFN shift, scale, and gate rows (groups 3, 4, and 5). It applies the official FFN residual-stage order: unweighted full-width RMSNorm, AdaLN scale/shift, the actual quantized FFN input projection and GELU(tanh), the actual quantized output projection, multiplication by the learned gate, and residual addition.

The timestep-conditioned modulation added to the learned table is deterministic synthetic input. This isolates validation of the checkpoint table and FFN residual stage; it does **not** validate the timestep embedding network or its learned AdaLN linear projection. The independent CPU reference uses NumPy for RMSNorm/GELU and gguf-py for Q3_K/Q5_K matrix decoding. Run both Q3_K and Q5_K. CUDA and gguf-py are required; there is no CPU fallback.

### Test 028 — Real Video AdaLN Timestep Network

Adds **LTX-2 Real Video AdaLN Timestep Check (Test 028)**. It reads the actual video `adaln_single` checkpoint tensors and validates the full modulation-generation path: the 256D sinusoidal timestep embedding (cos then sin), `timestep_embedder.linear_1`, SiLU, `linear_2`, the outer AdaLN SiLU, and `adaln_single.linear` producing six groups of 4096 values. It then adds the actual block 10 `scale_shift_table`.

The deterministic test timesteps are scaled by the official LTX-2 default multiplier of 1000. This checks the complete video AdaLN modulation network against a NumPy CPU reference, but does not claim to reproduce a sampler's timestep schedule or validate the complete transformer block. The checkpoint's F32/BF16 tensors are read as FP32 for this diagnostic; CUDA is required and there is no CPU fallback.



### Test 029 — Real Video Self-Attention AdaLN and Gated Residual

Adds **LTX-2 Real Video Self-Attention AdaLN Check (Test 029)**. It uses the actual checkpoint timestep MLP, final AdaLN projection, and block 10 scale-shift table to generate modulation values, then validates self-attention shift/scale application (groups 0 and 1), full-width unweighted RMSNorm, and the group-2 gated residual against an independent NumPy reference.

The attention output is deterministic synthetic data in this isolated check. Actual Q/K/V projections, Q/K RMSNorm, video RoPE, attention, and output projection are validated separately by Test 024. This test bridges those checks but does not yet execute the combined self-attention residual stage or a complete transformer block. Run it from **LTX-2/Diagnostics**. CUDA is required; there is no CPU fallback.


### Test 030 — Integrated Video Self-Attention Residual Sublayer

Adds **LTX-2 Integrated Video Self-Attention Residual Check (Test 030)**. This combines the actual checkpoint timestep MLP and AdaLN projection, the selected block's six-group scale-shift table, the self-attention shift/scale input modulation, actual Q/K/V and output projections with biases, Q/K RMSNorm, split 3-axis video RoPE, bidirectional attention, and the learned group-2 gated residual.

Unlike Test 029, the attention output is no longer synthetic: it is produced by the selected checkpoint's actual self-attention projections and attention operation. One deterministic synthetic timestep is shared across all tokens, matching per-sample timestep conditioning. The independent CPU reference uses NumPy and gguf-py Q3_K/Q5_K decoding. It checks 1 and 4 tokens. Inputs and RoPE positions remain synthetic; this validates the integrated self-attention residual sublayer, not the complete transformer block. Run Q3_K and Q5_K separately. CUDA and gguf-py are required; there is no CPU fallback.


### Test 031 — Integrated Video FFN Residual Sublayer

Adds **LTX-2 Integrated Video FFN Residual Check (Test 031)**. This joins the actual checkpoint timestep embedding MLP and AdaLN projection to the selected block's FFN path: the six-group scale/shift table, FFN shift/scale/gate groups 3/4/5, unweighted RMSNorm, quantized `ff.net.0.proj` and `ff.net.2` projections with biases, GELU(tanh), and gated residual addition. One deterministic synthetic timestep is shared across all tokens. It checks 1- and 4-token inputs for Q3_K (block 10) and Q5_K (block 0), against an independent NumPy + gguf-py reference. Inputs remain synthetic; this validates the integrated video FFN residual sublayer, not a complete transformer block. CUDA and gguf-py are required; there is no CPU fallback.


### Test 032 — Integrated Video Transformer Block Path

Adds **LTX-2 Integrated Video Transformer Block Path Check (Test 032)**. This executes the selected checkpoint block's video path in sequence: timestep-conditioned self-attention with its group-2 gated residual, post-self-attention RMSNorm followed by text cross-attention and its residual addition, then timestep-conditioned FFN with group-5 gated residual. It uses the checkpoint's actual attention/FFN projection matrices, biases, Q/K RMSNorm vectors, six-group scale-shift table, and timestep AdaLN network.

This checkpoint's six-group table selects the non-cross-attention-AdaLN path: text cross-attention receives the post-self-attention RMSNorm output directly, then adds its output to the residual. The text context is five deterministic synthetic 4096D vectors; it is already in attention context space and does not test text encoding or caption projection. Video states and self-attention positions are also synthetic. The test checks 1 and 4 video tokens for Q3_K (block 10) and Q5_K (block 0), against an independent NumPy + gguf-py reference. It excludes audio/visual exchange, prompt AdaLN, production masks/positions, patchification, and a complete multimodal transformer block. CUDA and gguf-py are required; there is no CPU fallback.


### Test 033 — Integrated Video Block Sequence Check

Adds **LTX-2 Integrated Video Transformer Block Sequence Check (Test 033)**. This repeats the Test 032 video-only three-sublayer path with longer synthetic sequences: 8, 16, and 32 video tokens attending to 32 synthetic text-context vectors. It retains the selected checkpoint's actual self-attention, direct post-self-attention RMSNorm text cross-attention, FFN, checkpoint biases/norms, six-group AdaLN table, timestep network, and residual/gating operations. The independent CPU reference uses NumPy and gguf-py Q3_K/Q5_K decoding. This increases sequence coverage but remains synthetic-input validation; it does not add audio/video exchange, prompt AdaLN, production masks/positions, patchification, or the complete multimodal block. Run Q3_K and Q5_K separately. CUDA and gguf-py are required; there is no CPU fallback.


### Test 034 — Video Self-Attention Sequence Isolation

Adds **LTX-2 Video Self-Attention Sequence Isolation (Test 034)** to pinpoint long-sequence numerical divergence. It compares Q/K/V projections, Q/K RMSNorm, RoPE, attention scores, softmax probabilities, value aggregation, and output projection against the independent NumPy/gguf-py reference at 8, 16, and 32 video tokens. Uses actual Q3_K block 10 or Q5_K block 0 checkpoint weights. Output is summarized by stage; CUDA required, no CPU fallback. This isolates self-attention only and does not execute text cross-attention or FFN.


### Test 035 — CUDA Video RoPE Precision Isolation

Adds **LTX-2 Video RoPE Precision Check (Test 035)**. It uses the selected checkpoint's real Q/K quantized projections, biases, and RMSNorm vectors at 8, 16, and 32 tokens, then compares CUDA FP32-trig RoPE, CUDA FP64-trig RoPE, CPU PyTorch RoPE, and the independent NumPy reference on identical normalized inputs. Each line reports only projection, normalization, and RoPE comparison maxima. This isolates CUDA trigonometric precision from projection/reference differences; it does not run attention or the rest of the transformer block. CUDA required; no CPU fallback.


### Test 036 — Video RoPE Coefficient Isolation

Adds **LTX-2 Video RoPE Coefficient Check (Test 036)**. Using identical GPU-produced normalized Q/K inputs, it compares CUDA and CPU position midpoints, normalized positions, angles, cosine/sine coefficients, and final rotations. It also compares CUDA FP64-trig coefficients against CPU coefficients. Output is limited to one line per token count and Q/K. CUDA required; no CPU fallback.


### Test 037 — CUDA RoPE Angle Arithmetic Isolation

Adds **LTX-2 Video RoPE Angle Arithmetic Check (Test 037)**. It compares the exact FP64 frequency grid, normalized positions, signed position factors, FP64 products, and final FP32 angles between CPU and CUDA before trigonometry. It also checks an algebraically equivalent angle expression to expose operation-order sensitivity. This diagnostic does not load projection weights or execute attention; it isolates the coefficient-generation arithmetic identified by Test 036. CUDA required; no CPU fallback.

### Test 038 — CUDA RoPE Angle Cast Isolation

Adds **LTX-2 Video RoPE Angle Cast Check (Test 038)**. It forms identical FP64 angle-product tensors, then compares CUDA FP64-to-FP32 conversion, CPU PyTorch conversion, and NumPy conversion. It reports bitwise mismatch counts and the largest differing element so a cast/conversion discrepancy can be distinguished from differences in the FP64 product. Uses the same synthetic position grid as Tests 036–037 and does not validate the distilled checkpoint's RoPE configuration. CUDA required; no CPU fallback.

### Test 039 — CPU/CUDA FP64 RoPE Arithmetic Stage Isolation

Adds **LTX-2 Video RoPE FP64 Stage Check (Test 039)**. It mirrors the production FP64 position-to-angle operations on CPU and CUDA and compares midpoint, division, multiply-by-two, subtract-one, and frequency-product stages separately. It also compares final FP32 angles and reports the largest differing FP64 product with its distance to adjacent FP32 rounding midpoints. This uses the same synthetic position grid as Tests 036–038; it does not validate the distilled checkpoint's RoPE configuration. CUDA required; no CPU fallback.


### Test 040 — Production RoPE Python-Scalar Semantics

Adds **LTX-2 Video RoPE Scalar Semantics Check (Test 040)**. It reproduces the production RoPE expression using Python-float max-position divisors and the original multiply-by-two/subtract-one expression, then compares CPU and CUDA FP64 intermediates and final FP32 angles. A control path uses explicit FP64 divisor tensors, matching the setup used by Test 039. This checks whether Python scalar handling explains the discrepancy observed in Test 037. Positions remain synthetic; this does not validate production patchifier positions or checkpoint-specific RoPE metadata. CUDA required; no CPU fallback.


### Test 041 — CUDA RoPE Reciprocal-Division Reproduction

Adds **LTX-2 Video RoPE Reciprocal Semantics Check (Test 041)**. It compares CPU FP64 true division, CPU FP64 reciprocal multiplication, actual CUDA FP64 tensor/Python-scalar division, and CUDA tensor/tensor division. It then compares the resulting FP64 RoPE angles and final FP32 angles. The purpose is to verify whether the documented PyTorch CUDA scalar-divisor reciprocal optimization reproduces the discrepancy seen in Tests 035–040. Uses synthetic positions and the reference frequency grid; it does not read production patchifier positions or checkpoint-specific RoPE metadata. CUDA required; no CPU fallback.


### Test 042 — Real Q/K + CUDA-Matched RoPE Reference

Test 042 reruns the real distilled-checkpoint Q/K projection, checkpoint Q/K RMSNorm, and split 3-axis video RoPE comparison for Q3_K or Q5_K. It corrects the independent NumPy RoPE reference to reproduce the CUDA Python-scalar division semantics established by Test 041: normalized positions are multiplied by the host-computed reciprocal of each axis maximum. The CUDA production helper is unchanged.

The test still uses synthetic temporal/height/width position ranges, not positions emitted by the production LTX-2 patchifier. A passing result removes the CPU/CUDA division-semantic mismatch from this Q/K RoPE comparison; it does not validate production patchifier positions or a complete transformer block.


### Test 043 — Actual Latent Video Patchifier Positions

Test 043 accepts a real ComfyUI `LATENT` input and builds the LTX-2 video position tensor from its actual `[B,C,F,H,W]` dimensions. It follows the upstream video patchifier's frame-height-width meshgrid ordering, patch bounds, VAE scale factors, causal temporal correction, and FPS normalization. The node reports selected [start,end) position bounds and checks them against an independent scalar coordinate calculation.

Defaults follow the upstream LTX-2 configuration: patch size 1, VAE scale factors (8,32,32), causal fix enabled, and 24 FPS. Change these inputs when the actual workflow/model uses different values. The node validates position construction for the supplied latent shape; it does not infer the GGUF's embedded transformer configuration or execute RoPE.

### Test 044 — Explicit Patch Grid + Real Checkpoint Q/K and RoPE

Adds **LTX-2 Explicit Patch Grid + Real Q/K RoPE (Test 044)**. This diagnostic does not require a ComfyUI LATENT input or a running sampler. Instead, frame count, latent-grid height/width, patch size, FPS, temporal/spatial scale, and causal temporal correction are explicit node inputs. It builds the `[1,3,T,2]` patch-bound tensor in frame/height/width order, then selects evenly spaced positions from that grid and runs the checkpoint's real Q/K projections, stored biases, full-width RMSNorm vectors, and the existing CUDA-matched RoPE comparison at 8, 16, and 32 tokens against the independent NumPy/gguf-py reference. The default 2x4x4 grid provides 32 positions.

The grid dimensions and scale values are user-specified diagnostic inputs; they are not discovered from the checkpoint or a real video latent. The test therefore validates the Q/K + RoPE path with patchifier-shaped coordinates, not the model's actual runtime patchifier configuration. RoPE theta, max-position values, and head layout still use the existing LTX-2 reference constants and remain to be verified against the distilled checkpoint. Run Q3_K and Q5_K separately. CUDA and gguf-py are required; there is no CPU fallback.

### Test 045 — Explicit Grid Integrated Video Block Sequence

Adds **LTX-2 Explicit Grid Integrated Video Block Sequence (Test 045)**. It extends the Test 033 CPU/GPU comparison (video self-attention, text cross-attention, FFN, AdaLN and residuals) to use explicit patch-grid RoPE positions instead of synthetic per-token coordinates. The default grid is 2 frames × 4 × 4 latent positions (32 tokens), with user-adjustable FPS, patch size, temporal/spatial scales and causal temporal correction. It tests contiguous prefixes of 8, 16 and 32 tokens, so the sequence lengths are directly comparable. Video hidden states and text context remain deterministic synthetic activations; the test does not require a LATENT input or sampler and does not establish the distilled checkpoint's true patchifier/RoPE metadata. Run Q3_K and Q5_K separately. CUDA and gguf-py are required; CPU fallback is disabled.


### Test 046 — Explicit-Grid Integrated Video Block Long-Sequence Sweep

Adds **LTX-2 Explicit Grid Integrated Video Block Long-Sequence Sweep (Test 046)**. It uses the same real checkpoint projections and integrated video self-attention → text cross-attention → FFN reference path as Test 045, but evaluates contiguous prefixes of 32, 64, 128 and 256 positions from a user-configured patch grid. Defaults are 4 frames × 8 × 8 latent positions (256 tokens), patch size 1, temporal/spatial scales 8/32, 24 FPS and causal temporal correction enabled. Video hidden states and text context remain deterministic synthetic activations. It does not validate production patchifier/RoPE metadata, AV exchange, prompt conditioning or production attention masks. Run Q3_K and Q5_K separately. CUDA and gguf-py are required; CPU fallback is disabled.


### Test 049 — Complete AV Block Tensor Manifest

Adds **LTX-2 AV Block Tensor Manifest (Test 049)**. This reads the selected GGUF's tensor directory and reports the exact attention, Q/K normalization, FFN, and modulation-table paths for a selected transformer block. It also checks required projection/bias path coverage across all detected blocks and reports Q/K norm coverage separately and lists relevant top-level conditioning/output tensors and quantization counts.

Run Test 049 once with the distilled Q3_K_S checkpoint before wiring the full AV block. It reads no tensor payloads and does not allocate model weights or run inference. Its purpose is to make the implementation bind to the checkpoint's actual names and shapes rather than guessed names.
