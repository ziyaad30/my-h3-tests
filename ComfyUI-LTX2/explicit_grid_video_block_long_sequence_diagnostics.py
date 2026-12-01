"""Test 046: long-sequence integrated video block path using explicit patch-grid positions."""
from __future__ import annotations

import os

import numpy as np
import torch
from gguf.quants import Q3_K, Q5_K

from .base import LTX2GGUFInspect, _resolve_diffusion_gguf
from .gguf_inspect import GGUFReader
from .quant_linear import (
    LTX2KQuantLinear,
    _read_gguf_float_vector,
    _ltx2_numpy_checkpoint_projection,
    _ltx2_rms_norm_numpy,
    _ltx2_video_rope_numpy,
    _ltx2_video_rope_torch,
)
from .attention_diagnostics import (
    _attention_numpy,
    _attention_torch,
    _cross_attention_numpy,
    _cross_attention_torch,
    _resolve_to_out_tensor,
)
from .video_ffn_adaln_diagnostics import _ffn_numpy_gelu_tanh
from .video_adaln_timestep_diagnostics import (
    _find_tensor, _read_matrix, _numpy_timestep_embedding, _numpy_linear, _numpy_silu,
)
from .triton_kquant import _fused_kquant_tiled_linear


def _real_video_block_long_sequence_report(reader, sample_type, positions_override):
    if not torch.cuda.is_available():
        raise RuntimeError("Test 046 requires CUDA; CPU fallback is disabled.")
    positions_override = np.asarray(positions_override, dtype=np.float32)
    if (positions_override.ndim != 4 or positions_override.shape[:2] != (1, 3)
            or positions_override.shape[3] != 2 or positions_override.shape[2] < 256):
        raise ValueError("Test 046 requires explicit positions shaped [1,3,T,2] with at least 256 tokens.")
    decoder_map = {"Q3_K": Q3_K, "Q5_K": Q5_K}
    if sample_type not in decoder_map:
        raise ValueError(f"Unsupported quantization type: {sample_type}")
    block_id = 10 if sample_type == "Q3_K" else 0
    device = torch.device("cuda")

    # The checkpoint table shape establishes the block's cross-attention AdaLN mode.
    table_name = _find_tensor(reader, f"transformer_blocks.{block_id}.scale_shift_table")
    table_raw, table_type = _read_matrix(reader, table_name, (4096, 6))
    table_cpu = table_raw.T.copy()
    if table_cpu.shape != (6, 4096):
        raise ValueError(f"Expected six-group video scale_shift_table; got {table_cpu.shape}.")

    ada_suffixes = {
        "T1W": "adaln_single.emb.timestep_embedder.linear_1.weight",
        "T1B": "adaln_single.emb.timestep_embedder.linear_1.bias",
        "T2W": "adaln_single.emb.timestep_embedder.linear_2.weight",
        "T2B": "adaln_single.emb.timestep_embedder.linear_2.bias",
        "AW": "adaln_single.linear.weight",
        "AB": "adaln_single.linear.bias",
    }
    ada_names = {k: _find_tensor(reader, v) for k, v in ada_suffixes.items()}
    ada_shapes = {"T1W": (256,4096), "T1B": (4096,), "T2W": (4096,4096),
                  "T2B": (4096,), "AW": (4096,24576), "AB": (24576,)}
    ada, ada_types = {}, {}
    for key, name in ada_names.items():
        ada[key], ada_types[key] = _read_matrix(reader, name, ada_shapes[key])
    ada_gpu = {k: torch.from_numpy(v.copy()).to(device=device, dtype=torch.float32)
               for k,v in ada.items()}
    table_gpu = torch.from_numpy(table_cpu.copy()).to(device=device, dtype=torch.float32)

    # Load every actual projection used by this video-only block path.
    specs = {}
    def add_attention(prefix, labels):
        for label in labels:
            if label == "OUT":
                wn, bn = _resolve_to_out_tensor(reader, prefix)
            else:
                wn, bn = prefix + f".to_{label.lower()}.weight", prefix + f".to_{label.lower()}.bias"
            specs[prefix + "." + label] = (wn, bn)
    add_attention(f"transformer_blocks.{block_id}.attn1", ("Q","K","V","OUT"))
    add_attention(f"transformer_blocks.{block_id}.attn2", ("Q","K","V","OUT"))
    specs["FF.IN"] = (f"transformer_blocks.{block_id}.ff.net.0.proj.weight",
                      f"transformer_blocks.{block_id}.ff.net.0.proj.bias")
    specs["FF.OUT"] = (f"transformer_blocks.{block_id}.ff.net.2.weight",
                       f"transformer_blocks.{block_id}.ff.net.2.bias")

    layers, biases, bias_types, quant_types = {}, {}, {}, {}
    for key, (wn, bn) in specs.items():
        layer = LTX2KQuantLinear.from_gguf(reader, wn)
        if layer.quant_type not in decoder_map:
            raise ValueError(f"{wn} uses unsupported quantization {layer.quant_type}.")
        if key == "FF.IN" and (layer.in_features,layer.out_features)!=(4096,16384):
            raise ValueError(f"Unexpected FFN input dimensions for {wn}.")
        elif key == "FF.OUT" and (layer.in_features,layer.out_features)!=(16384,4096):
            raise ValueError(f"Unexpected FFN output dimensions for {wn}.")
        elif key.startswith("transformer_blocks.") and (layer.in_features,layer.out_features)!=(4096,4096):
            raise ValueError(f"Unexpected attention projection dimensions for {wn}.")
        layers[key], quant_types[key] = layer, layer.quant_type
        biases[key], bias_types[key] = _read_gguf_float_vector(reader, bn)
        if biases[key].shape != (layer.out_features,):
            raise ValueError(f"{bn} has shape {biases[key].shape}, expected {(layer.out_features,)}.")

    norm_names = {}
    norms, norm_types = {}, {}
    for branch in ("attn1","attn2"):
        for side in ("Q","K"):
            name = f"transformer_blocks.{block_id}.{branch}.{side.lower()}_norm.weight"
            norm_names[branch+"."+side] = name
            norms[branch+"."+side], norm_types[branch+"."+side] = _read_gguf_float_vector(reader,name)
            if norms[branch+"."+side].shape != (4096,):
                raise ValueError(f"{name} must contain 4096 values.")

    def cpu_project(key, x):
        return _ltx2_numpy_checkpoint_projection(
            reader, specs[key][0], layers[key], decoder_map[quant_types[key]], x, biases[key]
        )

    def cuda_dense_checkpoint_projection(key, input_gpu):
        """Test 048: independent CUDA dense GEMM using gguf-py-decoded FP32 weights."""
        layer = layers[key]
        entry = next((item for item in reader.tensors if item[0] == specs[key][0]), None)
        if entry is None:
            raise KeyError(f"Missing GGUF projection tensor: {specs[key][0]}")
        absolute_offset = reader.data_offset + int(entry[3])
        rows, columns = layer.out_features, layer.in_features
        blocks_per_row = layer.blocks_per_row
        total_blocks = rows * blocks_per_row
        projected = torch.empty(
            (input_gpu.shape[0], rows), device=input_gpu.device, dtype=torch.float32
        )
        decoder = decoder_map[quant_types[key]]
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with open(reader.path, "rb") as handle:
                for first_block in range(0, total_blocks, 4096):
                    count = min(4096, total_blocks - first_block)
                    if count % blocks_per_row:
                        raise ValueError("Test 048 reference chunk is not row-aligned.")
                    handle.seek(absolute_offset + first_block * layer.block_bytes)
                    raw_bytes = handle.read(count * layer.block_bytes)
                    if len(raw_bytes) != count * layer.block_bytes:
                        raise ValueError(f"Short read while decoding {specs[key][0]}.")
                    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(count, layer.block_bytes)
                    decoded = decoder.dequantize_blocks(raw).reshape(-1, columns).astype(
                        np.float32, copy=False
                    )
                    first_row = first_block // blocks_per_row
                    decoded_gpu = torch.from_numpy(decoded.copy()).to(
                        device=input_gpu.device, dtype=torch.float32
                    )
                    projected[:, first_row:first_row + decoded.shape[0]] = torch.matmul(
                        input_gpu, decoded_gpu.T
                    )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        projected.add_(bias_gpu[key])
        return projected

    bias_gpu = {k: torch.from_numpy(v.copy()).to(device=device,dtype=torch.float32)
                for k,v in biases.items()}
    norm_gpu = {k: torch.from_numpy(v.copy()).to(device=device,dtype=torch.float32)
                for k,v in norms.items()}
    heads, head_dim, context_tokens = 32, 128, 32
    timestep = np.float32(500.0)
    lines = [
        f"FILE: {os.path.basename(reader.path)}",
        "TEST 046 | integrated video block path with explicit patch-grid RoPE positions",
        f"QUANTIZATION: {sample_type} | BLOCK: {block_id}",
        "VIDEO WIDTH: 4096 | HEADS: 32 x 128 | FFN: 4096 -> 16384 -> 4096",
        "TIMESTEP: 500, shared across all video tokens",
        "BLOCK ORDER: self-attention -> text cross-attention -> FFN",
        "CROSS-ATTENTION MODE: direct post-self-attention RMSNorm + attention + residual",
        "SCALE_SHIFT_TABLE: six groups; no cross-attention AdaLN groups in this checkpoint table",
        "TEXT CONTEXT: 32 deterministic synthetic vectors, already in 4096D context space",
        "ROPE: split 3-axis video RoPE on self-attention Q/K only; explicit patch-grid positions; none on text cross-attention",
        "",
    ]
    # Keep ComfyUI output compact: tensor inventory is available from the
    # checkpoint inspector and is not repeated for every sequence run.

    failures = []
    for token_count in (32,64,128,256):
        idx = np.arange(4096,dtype=np.float32)
        hidden = (np.stack([
            np.sin(idx*np.float32(.009+i*.001))+np.cos(idx*np.float32(.004+i*.0006))
            for i in range(token_count)
        ]).astype(np.float32)*np.float32(.2))
        context = np.stack([
            np.sin(idx*np.float32(.008+i*.0008))+np.cos(idx*np.float32(.003+i*.0005))
            for i in range(context_tokens)
        ]).astype(np.float32)*np.float32(.2)
        # Contiguous prefixes of the same explicit patch grid are tested:
        # 8 tokens, then 16, then all 32 tokens.
        positions = positions_override[:, :, :token_count, :].copy()

        # Independent CPU timestep AdaLN path.
        emb = _numpy_timestep_embedding(np.array([timestep],dtype=np.float32))
        t1 = _numpy_silu(_numpy_linear(emb,ada["T1W"],ada["T1B"]))
        t2 = _numpy_silu(_numpy_linear(t1,ada["T2W"],ada["T2B"]))
        mod = _numpy_linear(t2,ada["AW"],ada["AB"]).reshape(1,6,4096)
        groups = table_cpu[None,:,:]+mod
        sa_shift,sa_scale,sa_gate=(groups[:,i,:] for i in (0,1,2))
        ff_shift,ff_scale,ff_gate=(groups[:,i,:] for i in (3,4,5))

        # CPU: self-attention sublayer.
        sa_norm = hidden/np.sqrt(np.mean(hidden*hidden,axis=-1,keepdims=True)+np.float32(1e-6))
        sa_input = sa_norm*(np.float32(1)+sa_scale)+sa_shift
        sa_proj = {k:cpu_project(f"transformer_blocks.{block_id}.attn1."+k,sa_input)
                   for k in ("Q","K","V")}
        sa_qn=_ltx2_rms_norm_numpy(sa_proj["Q"],norms["attn1.Q"])[None,...]
        sa_kn=_ltx2_rms_norm_numpy(sa_proj["K"],norms["attn1.K"])[None,...]
        sa_q=_ltx2_video_rope_numpy(sa_qn,positions)
        sa_k=_ltx2_video_rope_numpy(sa_kn,positions)
        _,_,sa_values=_attention_numpy(sa_q,sa_k,sa_proj["V"][None,...],heads,head_dim)
        sa_out=cpu_project(f"transformer_blocks.{block_id}.attn1.OUT",sa_values.squeeze(0))
        after_sa=hidden+sa_out*sa_gate

        # CPU: post-SA RMSNorm, text cross-attention, residual.
        ca_input=after_sa/np.sqrt(np.mean(after_sa*after_sa,axis=-1,keepdims=True)+np.float32(1e-6))
        ca_proj={
            "Q":cpu_project(f"transformer_blocks.{block_id}.attn2.Q",ca_input),
            "K":cpu_project(f"transformer_blocks.{block_id}.attn2.K",context),
            "V":cpu_project(f"transformer_blocks.{block_id}.attn2.V",context),
        }
        ca_qn=_ltx2_rms_norm_numpy(ca_proj["Q"],norms["attn2.Q"])[None,...]
        ca_kn=_ltx2_rms_norm_numpy(ca_proj["K"],norms["attn2.K"])[None,...]
        _,_,ca_values=_cross_attention_numpy(ca_qn,ca_kn,ca_proj["V"][None,...],heads,head_dim)
        ca_out=cpu_project(f"transformer_blocks.{block_id}.attn2.OUT",ca_values.squeeze(0))
        after_ca=after_sa+ca_out

        # CPU: FFN residual sublayer.
        ff_norm=after_ca/np.sqrt(np.mean(after_ca*after_ca,axis=-1,keepdims=True)+np.float32(1e-6))
        ff_input=ff_norm*(np.float32(1)+ff_scale)+ff_shift
        ff_pre=cpu_project("FF.IN",ff_input)
        ff_act=_ffn_numpy_gelu_tanh(ff_pre)
        ff_out=cpu_project("FF.OUT",ff_act)
        final_cpu=after_ca+ff_out*ff_gate

        # GPU path mirrors the same block order.
        hidden_g=torch.from_numpy(hidden.copy()).to(device=device)
        context_g=torch.from_numpy(context.copy()).to(device=device)
        pos_g=torch.from_numpy(positions.copy()).to(device=device)
        ts_g=torch.tensor([float(timestep)],device=device,dtype=torch.float32)
        half=128
        freq=torch.exp((-np.log(10000.0)*torch.arange(half,device=device,dtype=torch.float32))/float(half))
        angle=ts_g[:,None]*freq[None,:]
        sin_cos=torch.cat((torch.sin(angle),torch.cos(angle)),dim=-1)
        emb_g=torch.cat((sin_cos[:,half:],sin_cos[:,:half]),dim=-1)
        tg1=torch.nn.functional.silu(emb_g@ada_gpu["T1W"]+ada_gpu["T1B"])
        tg2=torch.nn.functional.silu(tg1@ada_gpu["T2W"]+ada_gpu["T2B"])
        mod_g=(tg2@ada_gpu["AW"]+ada_gpu["AB"]).reshape(1,6,4096)
        groups_g=table_gpu[None,:,:]+mod_g
        sa_shift_g,sa_scale_g,sa_gate_g=(groups_g[:,i,:] for i in (0,1,2))
        ff_shift_g,ff_scale_g,ff_gate_g=(groups_g[:,i,:] for i in (3,4,5))
        sa_norm_g=torch.nn.functional.rms_norm(hidden_g,(4096,),eps=1e-6)
        sa_input_g=sa_norm_g*(1+sa_scale_g)+sa_shift_g
        sa_prefix=f"transformer_blocks.{block_id}.attn1."
        sa_p={k:layers[sa_prefix+k](sa_input_g,bias=bias_gpu[sa_prefix+k])
              for k in ("Q","K","V")}
        sa_qng=torch.nn.functional.rms_norm(sa_p["Q"],(4096,),weight=norm_gpu["attn1.Q"],eps=1e-6).unsqueeze(0)
        sa_kng=torch.nn.functional.rms_norm(sa_p["K"],(4096,),weight=norm_gpu["attn1.K"],eps=1e-6).unsqueeze(0)
        sa_qg=_ltx2_video_rope_torch(sa_qng,pos_g)
        sa_kg=_ltx2_video_rope_torch(sa_kng,pos_g)
        _,_,sa_values_g=_attention_torch(sa_qg,sa_kg,sa_p["V"].unsqueeze(0),heads,head_dim)
        sa_out_g=layers[sa_prefix+"OUT"](sa_values_g.squeeze(0),bias=bias_gpu[sa_prefix+"OUT"])
        after_sa_g=hidden_g+sa_out_g*sa_gate_g

        ca_input_g=torch.nn.functional.rms_norm(after_sa_g,(4096,),eps=1e-6)
        ca_prefix=f"transformer_blocks.{block_id}.attn2."
        ca_qg=layers[ca_prefix+"Q"](ca_input_g,bias=bias_gpu[ca_prefix+"Q"])
        ca_kg=layers[ca_prefix+"K"](context_g,bias=bias_gpu[ca_prefix+"K"])
        ca_vg=layers[ca_prefix+"V"](context_g,bias=bias_gpu[ca_prefix+"V"])
        ca_qng=torch.nn.functional.rms_norm(ca_qg,(4096,),weight=norm_gpu["attn2.Q"],eps=1e-6).unsqueeze(0)
        ca_kng=torch.nn.functional.rms_norm(ca_kg,(4096,),weight=norm_gpu["attn2.K"],eps=1e-6).unsqueeze(0)
        _,_,ca_values_g=_cross_attention_torch(ca_qng,ca_kng,ca_vg.unsqueeze(0),heads,head_dim)
        ca_out_g=layers[ca_prefix+"OUT"](ca_values_g.squeeze(0),bias=bias_gpu[ca_prefix+"OUT"])
        after_ca_g=after_sa_g+ca_out_g

        ff_norm_g=torch.nn.functional.rms_norm(after_ca_g,(4096,),eps=1e-6)
        ff_input_g=ff_norm_g*(1+ff_scale_g)+ff_shift_g
        ff_pre_g=layers["FF.IN"](ff_input_g,bias=bias_gpu["FF.IN"])
        ff_act_g=torch.nn.functional.gelu(ff_pre_g,approximate="tanh")
        ff_out_g=layers["FF.OUT"](ff_act_g,bias=bias_gpu["FF.OUT"])
        final_g=after_ca_g+ff_out_g*ff_gate_g

        # Test 047 cross-check: run the alternate tiled kernel on the exact
        # same FFN activation and packed FF.OUT weights. This isolates kernel
        # accumulation order from every upstream transformer operation.
        ff_out_tiled_g=torch.empty_like(ff_out_g)
        ff_layer=layers["FF.OUT"]
        _fused_kquant_tiled_linear(
            ff_layer.packed_weights,ff_act_g,ff_out_tiled_g,
            ff_layer.out_features,ff_layer.in_features,ff_layer.blocks_per_row,
            ff_layer.quant_kind,ff_layer.block_bytes,tile_tokens=4,
        )
        ff_out_tiled_g.add_(bias_gpu["FF.OUT"])
        ff_out_tiled_np=ff_out_tiled_g.detach().cpu().numpy()
        ff_out_base_np=ff_out_g.detach().cpu().numpy()
        ff_out_cpu_np=ff_out
        tiled_delta=np.abs(ff_out_tiled_np-ff_out_cpu_np)
        base_delta=np.abs(ff_out_base_np-ff_out_cpu_np)
        if np.any(base_delta > (np.float32(1e-4)+np.float32(1e-4)*np.abs(ff_out_cpu_np))):
            # Test 048 separates the custom K-quant kernel from CPU BLAS
            # accumulation by using gguf-py decoded FP32 weights with CUDA GEMM.
            ff_out_dense_g=cuda_dense_checkpoint_projection("FF.OUT",ff_act_g)
            ff_out_dense_np=ff_out_dense_g.detach().cpu().numpy()
            dense_delta=np.abs(ff_out_dense_np-ff_out_cpu_np)
            dense_vs_triton=np.abs(ff_out_dense_np-ff_out_base_np)
            dense_tol=np.float32(1e-4)+np.float32(1e-4)*np.abs(ff_out_cpu_np)
            dense_ratio=dense_delta.astype(np.float64)/dense_tol.astype(np.float64)
            dense_idx=np.unravel_index(int(np.argmax(dense_ratio)),dense_ratio.shape)
            lines.append(
                f"TEST 048 FFN OUT CUDA DENSE REFERENCE | TOKENS: {token_count} | "
                f"CUDA_DENSE_MAX_ABS_VS_CPU: {float(dense_delta.max()):.9g} | "
                f"CUDA_DENSE_OVER_TOL: {int(np.count_nonzero(dense_ratio>1.0))}/{dense_delta.size} | "
                f"CUDA_DENSE_MAX_ABS_VS_TRITON: {float(dense_vs_triton.max()):.9g} | "
                f"WORST_RATIO_INDEX: {dense_idx} | "
                f"CUDA_DENSE: {float(ff_out_dense_np[dense_idx]):.9g} | "
                f"CPU_NUMPY: {float(ff_out_cpu_np[dense_idx]):.9g} | "
                f"TRITON: {float(ff_out_base_np[dense_idx]):.9g}"
            )
            tiled_ratio=tiled_delta.astype(np.float64)/(np.float32(1e-4)+np.float32(1e-4)*np.abs(ff_out_cpu_np)).astype(np.float64)
            tiled_idx=np.unravel_index(int(np.argmax(tiled_ratio)),tiled_ratio.shape)
            lines.append(
                f"TEST 047 FFN OUT KERNEL CROSSCHECK | TOKENS: {token_count} | "
                f"TEST017_MAX_ABS: {float(base_delta.max()):.9g} | "
                f"TEST019_MAX_ABS: {float(tiled_delta.max()):.9g} | "
                f"TEST019_OVER_TOL: {int(np.count_nonzero(tiled_ratio>1.0))}/{tiled_delta.size} | "
                f"TEST019_WORST_RATIO_INDEX: {tiled_idx} | "
                f"TEST019_GPU: {float(ff_out_tiled_np[tiled_idx]):.9g} | "
                f"CPU: {float(ff_out_cpu_np[tiled_idx]):.9g} | "
                f"ALLOWED: {float((np.float32(1e-4)+np.float32(1e-4)*np.abs(ff_out_cpu_np))[tiled_idx]):.9g}"
            )

        comparisons=[
            ("SELF-ATTENTION INPUT",sa_input_g,sa_input),
            ("SELF-ATTENTION OUTPUT",sa_out_g,sa_out),
            ("AFTER SELF-ATTENTION RESIDUAL",after_sa_g,after_sa),
            ("POST-SA RMSNORM / CROSS-ATTENTION INPUT",ca_input_g,ca_input),
            ("TEXT CROSS-ATTENTION OUTPUT",ca_out_g,ca_out),
            ("AFTER TEXT CROSS-ATTENTION RESIDUAL",after_ca_g,after_ca),
            ("FFN INPUT",ff_input_g,ff_input),
            ("FFN PRE-ACTIVATION",ff_pre_g,ff_pre),
            ("FFN GELU TANH",ff_act_g,ff_act),
            ("FFN OUTPUT",ff_out_g,ff_out),
            ("FINAL VIDEO BLOCK OUTPUT",final_g,final_cpu),
        ]
        stage_results = []
        for label,actual,expected in comparisons:
            actual_np=actual.detach().cpu().numpy()
            diff=float(np.max(np.abs(actual_np-expected)))
            passed=bool(np.allclose(actual_np,expected,rtol=1e-4,atol=1e-4))
            stage_results.append((label,diff,passed))
            if not passed:
                failures.append(f"{token_count} tokens: {label}")
                if label == "FFN OUTPUT":
                    delta = np.abs(actual_np - expected)
                    flat_index = int(np.argmax(delta))
                    index = np.unravel_index(flat_index, delta.shape)
                    ref_value = float(expected[index])
                    gpu_value = float(actual_np[index])
                    tolerance = np.float32(1e-4) + np.float32(1e-4) * np.abs(expected)
                    exceed_mask = delta > tolerance
                    exceed = int(np.count_nonzero(exceed_mask))
                    ratio = delta.astype(np.float64) / tolerance.astype(np.float64)
                    ratio_index = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
                    over_index = ratio_index if exceed else None
                    over_gpu = float(actual_np[over_index]) if over_index is not None else float("nan")
                    over_cpu = float(expected[over_index]) if over_index is not None else float("nan")
                    over_delta = over_gpu - over_cpu if over_index is not None else float("nan")
                    over_allowed = float(tolerance[over_index]) if over_index is not None else float("nan")
                    rmse = float(np.sqrt(np.mean(np.square(actual_np - expected, dtype=np.float64))))
                    lines.append(
                        f"FFN OUTPUT DETAIL | TOKENS: {token_count} | "
                        f"MAX_ABS: {diff:.9g} | RMSE: {rmse:.9g} | "
                        f"OVER_TOL: {exceed}/{delta.size} | "
                        f"MAX_ABS_INDEX: {index} | MAX_ABS_GPU: {gpu_value:.9g} | "
                        f"MAX_ABS_CPU: {ref_value:.9g} | "
                        f"OVER_TOL_INDEX: {over_index} | OVER_TOL_GPU: {over_gpu:.9g} | "
                        f"OVER_TOL_CPU: {over_cpu:.9g} | OVER_TOL_DELTA: {over_delta:.9g} | "
                        f"OVER_TOL_ALLOWED: {over_allowed:.9g} | "
                        f"CPU_ABS_MAX: {float(np.max(np.abs(expected))):.9g}"
                    )
        worst_label,worst_diff,_=max(stage_results,key=lambda item:item[1])
        failed_labels=[label for label,_,passed in stage_results if not passed]
        lines.append(
            f"SUMMARY | VIDEO TOKENS: {token_count} | TEXT TOKENS: {context_tokens} | "
            f"RESULT: {'FAIL' if failed_labels else 'PASS'} | "
            f"WORST: {worst_label} {worst_diff:.6g} | "
            f"FAILED STAGES: {len(failed_labels)}/{len(stage_results)}"
        )
        if failed_labels:
            lines.append("FAILED: "+", ".join(failed_labels))

    lines.append(
        "SCOPE: synthetic video/text activations; video-only SA -> text CA -> FFN; "
        "explicit user-specified patch-grid positions; no AV exchange, prompt AdaLN, "
        "production patchifier config or production masks."
    )
    if failures:
        lines.append("OVERALL: FAIL")
        # Return a compact report rather than raising a ValueError containing
        # the complete diagnostic (which ComfyUI duplicates in its traceback).
        lines.append("FAILED STAGES: " + "; ".join(failures))
    else:
        lines.append("OVERALL: PASS")
    return "\n".join(lines)


class LTX2ExplicitGridVideoBlockLongSequenceCheck(LTX2GGUFInspect):
    RETURN_NAMES = ("explicit_grid_video_block_long_sequence_check",)
    FUNCTION = "check_explicit_grid_video_block_long_sequence"
    CATEGORY = "LTX-2/Diagnostics"

    @classmethod
    def INPUT_TYPES(cls):
        base=super().INPUT_TYPES()
        base["required"]["sample_type"]=(["Q3_K","Q5_K"],)
        base["required"]["grid_frames"]=("INT",{"default":4,"min":1,"max":64})
        base["required"]["grid_height"]=("INT",{"default":8,"min":1,"max":128})
        base["required"]["grid_width"]=("INT",{"default":8,"min":1,"max":128})
        base["required"]["fps"]=("FLOAT",{"default":24.0,"min":0.001,"max":240.0,"step":0.001})
        base["required"]["patch_size"]=("INT",{"default":1,"min":1,"max":16})
        base["required"]["temporal_scale"]=("INT",{"default":8,"min":1,"max":64})
        base["required"]["spatial_scale"]=("INT",{"default":32,"min":1,"max":256})
        base["required"]["causal_fix"]=("BOOLEAN",{"default":True})
        return base

    def check_explicit_grid_video_block_long_sequence(self,checkpoint,sample_type,grid_frames,grid_height,grid_width,fps,patch_size,temporal_scale,spatial_scale,causal_fix):
        if checkpoint.startswith("<no .gguf"):
            raise FileNotFoundError("No .gguf files were found in ComfyUI's diffusion-model folders.")
        if fps <= 0:
            raise ValueError("FPS must be greater than zero.")
        if grid_height % patch_size or grid_width % patch_size:
            raise ValueError("Grid height and width must be divisible by patch_size.")
        frame_axis, height_axis, width_axis = np.meshgrid(
            np.arange(grid_frames, dtype=np.float32),
            np.arange(0, grid_height, patch_size, dtype=np.float32),
            np.arange(0, grid_width, patch_size, dtype=np.float32),
            indexing="ij",
        )
        starts = np.stack((frame_axis, height_axis, width_axis), axis=0)
        ends = np.stack((
            frame_axis + 1.0,
            height_axis + float(patch_size),
            width_axis + float(patch_size),
        ), axis=0)
        bounds = np.stack((starts, ends), axis=-1).reshape(3, -1, 2)
        positions = np.empty((1, 3, bounds.shape[1], 2), dtype=np.float32)
        positions[0, 0] = bounds[0] * float(temporal_scale)
        positions[0, 1] = bounds[1] * float(spatial_scale)
        positions[0, 2] = bounds[2] * float(spatial_scale)
        if causal_fix:
            positions[:, 0] = np.maximum(
                positions[:, 0] + 1.0 - float(temporal_scale), 0.0
            )
        positions[:, 0] /= float(fps)
        if positions.shape[2] < 256:
            raise ValueError(
                f"The configured patch grid contains {positions.shape[2]} tokens; "
                "at least 256 are required for the 32/64/128/256-token sequence test."
            )
        reader=GGUFReader(_resolve_diffusion_gguf(checkpoint))
        report=_real_video_block_long_sequence_report(reader,sample_type,positions)
        header = (
            f"TEST 046 | explicit patch-grid positions + long-sequence integrated video block\n"
            f"GRID: frames={grid_frames}, height={grid_height}, width={grid_width}\n"
            f"PATCH SIZE: (1, {patch_size}, {patch_size})\n"
            f"SCALE: temporal={temporal_scale}, spatial={spatial_scale}\n"
            f"FPS: {fps:.9g} | CAUSAL FIX: {bool(causal_fix)}\n"
            f"GRID TOKENS: {positions.shape[2]} | SEQUENCES: contiguous prefixes 32/64/128/256\n"
            "POSITION SOURCE: explicit diagnostic grid; no LATENT input or sampler\n"
            "ACTIVATIONS: deterministic synthetic hidden/text vectors\n\n"
        )
        report = report.replace(
            "TEST 033 | integrated video self-attention + text cross-attention + FFN block path",
            "TEST 046 | integrated video self-attention + text cross-attention + FFN with explicit grid",
        )
        report = header + report
        print(f"[LTX-2 TEST 046] {sample_type} integrated explicit-grid block sequence completed")
        return {"ui":{"text":[report]},"result":(report,)}
