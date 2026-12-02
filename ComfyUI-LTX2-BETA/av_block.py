"""B5.0: streamed single-block LTX-2 AV transformer execution.

The checkpoint weights are real GGUF tensors. Hidden states and timestep
modulations are deterministic diagnostic inputs; this is not generation.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .dense_probe import _gguf_file_choices, _resolve_gguf
from .gguf_reader import GGUFReader, GGML_TYPES
from .quant_linear import DENSE_TYPES, LTX2DenseLinear, LTX2PackedKQuantLinear


VIDEO_DIM = 4096
AUDIO_DIM = 2048
CAPTION_DIM = 3840
HEADS = 32
VIDEO_HEAD_DIM = 128
AUDIO_HEAD_DIM = 64
NORM_EPS = 1e-5
ACTIVATION_NORM_EPS = 1e-6


def _entry(reader, name):
    matches = [item for item in reader.tensors if item[0] == name]
    if len(matches) != 1:
        raise KeyError(f"Expected one GGUF tensor {name!r}; found {len(matches)}")
    return matches[0]


def _dense_array(reader, name):
    tensor_name, dims, kind, _ = _entry(reader, name)
    if kind not in DENSE_TYPES:
        raise ValueError(
            f"{tensor_name}: expected F32/BF16 dense parameter, got "
            f"{GGML_TYPES.get(kind, kind)}"
        )
    payload = reader.read_tensor_payload(tensor_name)
    raw = np.frombuffer(payload["data"], dtype=DENSE_TYPES[kind][1]).copy()
    if kind == 30:
        values = torch.from_numpy(raw).view(torch.bfloat16).float()
    else:
        values = torch.from_numpy(raw).float()
    return values, tuple(int(d) for d in dims), GGML_TYPES[kind]


class GGUFBlockWeights:
    """One-block GGUF projection runner; matrix payloads are staged one at a time."""

    def __init__(self, reader, block_index, attention_backend="Auto"):
        self.attention_backend = str(attention_backend)
        if self.attention_backend not in ("Auto", "PyTorch SDPA", "xFormers"):
            raise ValueError(f"Unsupported attention backend: {self.attention_backend}")
        self.reader = reader
        self.block_index = int(block_index)
        self.prefix = f"transformer_blocks.{self.block_index}."
        self.entries = {item[0]: item for item in reader.tensors}
        self.quant_counts = {}
        self.linear_count = 0
        self.ffn_shapes = {}
        self._validate_block()

    def _name(self, suffix):
        return self.prefix + suffix

    def _validate_linear(self, suffix, in_features, out_features):
        name = self._name(suffix)
        item = _entry(self.reader, name)
        _, dims, kind, _ = item
        if len(dims) != 2 or tuple(map(int, dims)) != (int(in_features), int(out_features)):
            raise ValueError(
                f"{name}: GGUF dimensions {list(dims)}; expected "
                f"[{in_features}, {out_features}] (input, output)"
            )
        if kind not in (0, 30, 11, 13):
            raise ValueError(f"{name}: unsupported B5 weight type {GGML_TYPES.get(kind, kind)}")
        bias_name = self._name(suffix[:-6] + "bias")
        _entry(self.reader, bias_name)
        return name, bias_name, kind

    def _validate_attention(self, module, query_dim, context_dim, heads, head_dim):
        inner = heads * head_dim
        self._validate_linear(f"{module}.to_q.weight", query_dim, inner)
        self._validate_linear(f"{module}.to_k.weight", context_dim, inner)
        self._validate_linear(f"{module}.to_v.weight", context_dim, inner)
        self._validate_linear(f"{module}.to_out.0.weight", inner, query_dim)
        for norm in ("q_norm.weight", "k_norm.weight"):
            name = self._name(f"{module}.{norm}")
            _, dims, kind, _ = _entry(self.reader, name)
            if tuple(map(int, dims)) != (inner,) or kind not in DENSE_TYPES:
                raise ValueError(f"{name}: expected dense norm vector [{inner}], found {list(dims)} {GGML_TYPES.get(kind, kind)}")

    def _validate_ff(self, module, dim):
        first = self._name(f"{module}.net.0.proj.weight")
        second = self._name(f"{module}.net.2.weight")
        _, d1, k1, _ = _entry(self.reader, first)
        _, d2, k2, _ = _entry(self.reader, second)
        if len(d1) != 2 or int(d1[0]) != dim:
            raise ValueError(f"{first}: expected GGUF [input={dim}, hidden], got {list(d1)}")
        hidden = int(d1[1])
        self.ffn_shapes[module] = (tuple(map(int, d1)), tuple(map(int, d2)))
        if len(d2) != 2 or tuple(map(int, d2)) != (hidden, dim):
            raise ValueError(f"{second}: expected GGUF [{hidden}, {dim}], got {list(d2)}")
        for name, kind in ((first, k1), (second, k2)):
            if kind not in (0, 30, 11, 13):
                raise ValueError(f"{name}: unsupported B5 weight type {GGML_TYPES.get(kind, kind)}")
        for suffix, size in (("net.0.proj.bias", hidden), ("net.2.bias", dim)):
            name = self._name(f"{module}.{suffix}")
            _, dims, kind, _ = _entry(self.reader, name)
            if tuple(map(int, dims)) != (size,) or kind not in DENSE_TYPES:
                raise ValueError(f"{name}: expected dense bias [{size}], got {list(dims)} {GGML_TYPES.get(kind, kind)}")
        return hidden

    def _validate_table(self, name, rows, width):
        tensor_name = self._name(name)
        _, dims, kind, _ = _entry(self.reader, tensor_name)
        if tuple(map(int, dims)) != (width, rows) or kind not in DENSE_TYPES:
            raise ValueError(
                f"{tensor_name}: expected GGUF [{width}, {rows}] F32/BF16, "
                f"got {list(dims)} {GGML_TYPES.get(kind, kind)}"
            )

    def _validate_block(self):
        self.block_tensor_count = sum(
            name.startswith(self.prefix) for name in self.entries
        )
        if self.block_tensor_count != 72:
            raise ValueError(
                f"Block {self.block_index}: expected the Test 049 schema of 72 tensors, "
                f"found {self.block_tensor_count}"
            )
        attention = (
            ("attn1", VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM),
            ("attn2", VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM),
            ("audio_attn1", AUDIO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("audio_attn2", AUDIO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("audio_to_video_attn", VIDEO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("video_to_audio_attn", AUDIO_DIM, VIDEO_DIM, HEADS, AUDIO_HEAD_DIM),
        )
        for spec in attention:
            self._validate_attention(*spec)
        self.video_ff_hidden = self._validate_ff("ff", VIDEO_DIM)
        self.audio_ff_hidden = self._validate_ff("audio_ff", AUDIO_DIM)
        self._validate_table("scale_shift_table", 6, VIDEO_DIM)
        self._validate_table("audio_scale_shift_table", 6, AUDIO_DIM)
        self._validate_table("scale_shift_table_a2v_ca_video", 5, VIDEO_DIM)
        self._validate_table("scale_shift_table_a2v_ca_audio", 5, AUDIO_DIM)

    def linear(self, suffix, x, in_features, out_features):
        name, bias_name, kind = self._validate_linear(suffix, in_features, out_features)
        return self._linear_by_name(name, bias_name, kind, x, in_features, out_features)

    def global_linear(self, name, x, in_features, out_features):
        _, dims, kind, _ = _entry(self.reader, name)
        if len(dims) != 2 or tuple(map(int, dims)) != (int(in_features), int(out_features)):
            raise ValueError(f"{name}: expected GGUF [{in_features},{out_features}], got {list(dims)}")
        if kind not in (0, 30, 11, 13):
            raise ValueError(f"{name}: unsupported dense/quant type {GGML_TYPES.get(kind, kind)}")
        bias_name = name[:-6] + "bias"
        _entry(self.reader, bias_name)
        return self._linear_by_name(name, bias_name, kind, x, in_features, out_features)

    def _linear_by_name(self, name, bias_name, kind, x, in_features, out_features):
        if x.device.type != "cuda" or x.dtype != torch.float32:
            raise TypeError(f"{name}: input must be CUDA float32")
        if x.ndim < 2 or x.shape[-1] != in_features:
            raise ValueError(f"{name}: expected [...,{in_features}] input, got {tuple(x.shape)}")
        leading_shape = tuple(x.shape[:-1])
        flat = x.reshape(-1, in_features).contiguous()
        if kind in (11, 13):
            layer = LTX2PackedKQuantLinear.from_gguf(self.reader, name, device="cuda")
            bias_values, bias_dims, _ = _dense_array(self.reader, bias_name)
            if tuple(bias_dims) != (out_features,):
                raise ValueError(f"{bias_name}: expected [{out_features}], got {list(bias_dims)}")
            result = layer(flat, bias_values.to(device="cuda", dtype=torch.float32))
            quant_name = GGML_TYPES[kind]
        else:
            layer = LTX2DenseLinear.from_gguf(
                self.reader, name, bias_name=bias_name, device="cuda"
            )
            result = layer(flat).float()
            quant_name = GGML_TYPES[kind]
        self.quant_counts[quant_name] = self.quant_counts.get(quant_name, 0) + 1
        self.linear_count += 1
        del layer, flat
        return result.reshape(*leading_shape, out_features)

    def vector(self, suffix, width):
        name = self._name(suffix)
        values, dims, _ = _dense_array(self.reader, name)
        if dims != (width,):
            raise ValueError(f"{name}: expected vector [{width}], got {list(dims)}")
        return values.to(device="cuda", dtype=torch.float32)

    def table(self, suffix, rows, width):
        name = self._name(suffix)
        values, dims, _ = _dense_array(self.reader, name)
        if dims != (width, rows):
            raise ValueError(f"{name}: expected GGUF table [{width},{rows}], got {list(dims)}")
        return values.reshape(rows, width).to(device="cuda", dtype=torch.float32)

    def rms_norm(self, x, suffix, eps):
        weight = self.vector(suffix, x.shape[-1])
        result = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        result = result * weight
        del weight
        return result

    def attention(
        self, module, x, context, query_dim, context_dim, heads, head_dim,
        q_pe=None, k_pe=None, mask=None,
    ):
        inner = heads * head_dim
        q = self.linear(f"{module}.to_q.weight", x, query_dim, inner)
        k = self.linear(f"{module}.to_k.weight", context, context_dim, inner)
        v = self.linear(f"{module}.to_v.weight", context, context_dim, inner)
        q = self.rms_norm(q, f"{module}.q_norm.weight", NORM_EPS)
        k = self.rms_norm(k, f"{module}.k_norm.weight", NORM_EPS)

        if q_pe is not None:
            from comfy.ldm.lightricks.model import apply_rotary_emb
            q = apply_rotary_emb(q, q_pe)
        if k_pe is not None:
            from comfy.ldm.lightricks.model import apply_rotary_emb
            k = apply_rotary_emb(k, k_pe)
        elif q_pe is not None:
            from comfy.ldm.lightricks.model import apply_rotary_emb
            k = apply_rotary_emb(k, q_pe)

        batch, q_tokens, _ = q.shape
        k_tokens = k.shape[1]
        q = q.reshape(batch, q_tokens, heads, head_dim).transpose(1, 2).contiguous()
        k = k.reshape(batch, k_tokens, heads, head_dim).transpose(1, 2).contiguous()
        v = v.reshape(batch, k_tokens, heads, head_dim).transpose(1, 2).contiguous()
        if self.attention_backend == "xFormers":
            try:
                import xformers.ops as xops
            except Exception as exc:
                raise RuntimeError(
                    "xFormers attention was selected, but xformers.ops could not be imported. "
                    "Choose Auto or PyTorch SDPA, or install a compatible xFormers build."
                ) from exc
            # xFormers expects [B, tokens, heads, head_dim]. The streamed
            # transformer runs FP32 projections; use FP16 for its attention
            # kernel on Turing, then restore FP32 for the output projection.
            qx = q.transpose(1, 2).to(torch.float16).contiguous()
            kx = k.transpose(1, 2).to(torch.float16).contiguous()
            vx = v.transpose(1, 2).to(torch.float16).contiguous()
            bias = None
            if mask is not None:
                if mask.dtype == torch.bool:
                    bias = torch.zeros(mask.shape, device=mask.device, dtype=torch.float16)
                    bias = bias.masked_fill(~mask, float("-inf"))
                else:
                    bias = mask.to(device=mask.device, dtype=torch.float16)
            attended = xops.memory_efficient_attention(qx, kx, vx, attn_bias=bias, p=0.0)
            attended = attended.to(torch.float32).reshape(batch, q_tokens, inner)
            del qx, kx, vx, bias
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            )
            attended = attended.transpose(1, 2).contiguous().reshape(batch, q_tokens, inner)
        result = self.linear(f"{module}.to_out.0.weight", attended, inner, query_dim)
        del q, k, v, attended
        return result

    def ada(self, table, timestep, start, stop):
        return (table[start:stop].view(1, 1, stop - start, -1) + timestep[:, :, start:stop, :]).unbind(dim=2)

    @staticmethod
    def _trace_rms(trace, name, tensor):
        if trace is not None:
            trace[name] = tensor.float().square().mean().sqrt().item()

    def feed_forward(self, module, x, dim, hidden, trace=None, reference_capture=None):
        self._trace_rms(trace, f"{module}_input", x)
        if reference_capture is not None:
            reference_capture["input"] = x.detach().cpu().numpy().copy()
        projected = self.linear(f"{module}.net.0.proj.weight", x, dim, hidden)
        self._trace_rms(trace, f"{module}_project", projected)
        if reference_capture is not None:
            reference_capture["project_cuda"] = projected.detach().cpu().numpy().copy()
        activated = F.gelu(projected, approximate="tanh")
        self._trace_rms(trace, f"{module}_gelu", activated)
        if reference_capture is not None:
            reference_capture["gelu_cuda"] = activated.detach().cpu().numpy().copy()
        result = self.linear(f"{module}.net.2.weight", activated, hidden, dim)
        self._trace_rms(trace, f"{module}_output", result)
        if reference_capture is not None:
            reference_capture["output_cuda"] = result.detach().cpu().numpy().copy()
        del projected, activated
        return result

    def forward(self, video, audio, video_context, audio_context, attention_mask,
                video_pe, audio_pe, video_cross_pe, audio_cross_pe, modulation=None,
                stage_trace=None, ffn_reference_capture=None,
                video_ffn_reference_capture=None):
        batch, video_tokens, _ = video.shape
        audio_tokens = audio.shape[1]
        v_table = self.table("scale_shift_table", 6, VIDEO_DIM)
        a_table = self.table("audio_scale_shift_table", 6, AUDIO_DIM)
        a2v_audio_table = self.table("scale_shift_table_a2v_ca_audio", 5, AUDIO_DIM)
        a2v_video_table = self.table("scale_shift_table_a2v_ca_video", 5, VIDEO_DIM)

        # B5.0 keeps zero modulation; B5.1 supplies checkpoint AdaLN outputs.
        if modulation is None:
            v_ts = torch.zeros((batch, video_tokens, 6, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_ts = torch.zeros((batch, audio_tokens, 6, AUDIO_DIM), device="cuda", dtype=torch.float32)
            v_cross_ss_ts = torch.zeros((batch, video_tokens, 4, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_cross_ss_ts = torch.zeros((batch, audio_tokens, 4, AUDIO_DIM), device="cuda", dtype=torch.float32)
            v_cross_gate_ts = torch.zeros((batch, video_tokens, 1, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_cross_gate_ts = torch.zeros((batch, audio_tokens, 1, AUDIO_DIM), device="cuda", dtype=torch.float32)
        else:
            v_ts, a_ts = modulation["video_timestep"], modulation["audio_timestep"]
            if ffn_reference_capture is not None:
                ffn_reference_capture["audio_timestep_modulation"] = a_ts.detach().cpu().numpy().copy()
                ffn_reference_capture["audio_scale_shift_table"] = a_table.detach().cpu().numpy().copy()
            if video_ffn_reference_capture is not None:
                video_ffn_reference_capture["video_timestep_modulation"] = v_ts.detach().cpu().numpy().copy()
                video_ffn_reference_capture["video_scale_shift_table"] = v_table.detach().cpu().numpy().copy()
            v_cross_ss_ts = modulation["video_cross_scale_shift"]
            a_cross_ss_ts = modulation["audio_cross_scale_shift"]
            v_cross_gate_ts, a_cross_gate_ts = modulation["video_cross_gate"], modulation["audio_cross_gate"]
            required = (
                (v_ts, (batch, video_tokens, 6, VIDEO_DIM)),
                (a_ts, (batch, audio_tokens, 6, AUDIO_DIM)),
                (v_cross_ss_ts, (batch, video_tokens, 4, VIDEO_DIM)),
                (a_cross_ss_ts, (batch, audio_tokens, 4, AUDIO_DIM)),
                (v_cross_gate_ts, (batch, video_tokens, 1, VIDEO_DIM)),
                (a_cross_gate_ts, (batch, audio_tokens, 1, AUDIO_DIM)),
            )
            for tensor, shape in required:
                valid_shape = (
                    tensor.shape[0] == shape[0]
                    and tensor.shape[1] in (1, shape[1])
                    and tuple(tensor.shape[2:]) == tuple(shape[2:])
                )
                if not valid_shape or tensor.device.type != "cuda":
                    raise ValueError(f"Bad B5.1 modulation tensor: expected CUDA [B,1|{shape[1]},{shape[2]},{shape[3]}], got {tuple(tensor.shape)} on {tensor.device}")

        # Video self-attention and text cross-attention.
        v_shift, v_scale = self.ada(v_table, v_ts, 0, 2)
        v_gate = self.ada(v_table, v_ts, 2, 3)[0]
        v_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_input = v_input * (1 + v_scale) + v_shift
        v_attn = self.attention(
            "attn1", v_input, v_input, VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM,
            q_pe=video_pe, k_pe=video_pe,
        )
        video = video + v_attn * v_gate
        v_text_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_text = self.attention(
            "attn2", v_text_input, video_context, VIDEO_DIM, VIDEO_DIM,
            HEADS, VIDEO_HEAD_DIM, mask=attention_mask,
        )
        video = video + v_text
        del v_shift, v_scale, v_gate, v_input, v_attn, v_text_input, v_text

        # Audio self-attention and text cross-attention.
        a_shift, a_scale = self.ada(a_table, a_ts, 0, 2)
        a_gate = self.ada(a_table, a_ts, 2, 3)[0]
        a_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_input = a_input * (1 + a_scale) + a_shift
        a_attn = self.attention(
            "audio_attn1", a_input, a_input, AUDIO_DIM, AUDIO_DIM,
            HEADS, AUDIO_HEAD_DIM, q_pe=audio_pe, k_pe=audio_pe,
        )
        audio = audio + a_attn * a_gate
        if stage_trace is not None:
            stage_trace["audio_self"] = audio.float().square().mean().sqrt().item()
        a_text_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_text = self.attention(
            "audio_attn2", a_text_input, audio_context, AUDIO_DIM, AUDIO_DIM,
            HEADS, AUDIO_HEAD_DIM, mask=attention_mask,
        )
        audio = audio + a_text
        if stage_trace is not None:
            stage_trace["audio_text"] = audio.float().square().mean().sqrt().item()
        del a_shift, a_scale, a_gate, a_input, a_attn, a_text_input, a_text

        # Bidirectional AV exchange uses snapshots taken before either direction.
        video_pre_av = video
        audio_pre_av = audio
        v_norm3 = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_norm3 = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)

        a2v_a = self.ada(a2v_audio_table, a_cross_ss_ts, 0, 4)
        a2v_v = self.ada(a2v_video_table, v_cross_ss_ts, 0, 4)
        a2v_v_scaled = v_norm3 * (1 + a2v_v[0]) + a2v_v[1]
        a2v_a_scaled = a_norm3 * (1 + a2v_a[0]) + a2v_a[1]
        a2v = self.attention(
            "audio_to_video_attn", a2v_v_scaled, a2v_a_scaled,
            VIDEO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM,
            q_pe=video_cross_pe, k_pe=audio_cross_pe,
        )
        a2v_gate = (
            a2v_video_table[4].view(1, 1, 1, VIDEO_DIM)
            + v_cross_gate_ts
        ).squeeze(2)
        video = video + a2v * a2v_gate

        v2a_a_scaled = a_norm3 * (1 + a2v_a[2]) + a2v_a[3]
        v2a_v_scaled = v_norm3 * (1 + a2v_v[2]) + a2v_v[3]
        v2a = self.attention(
            "video_to_audio_attn", v2a_a_scaled, v2a_v_scaled,
            AUDIO_DIM, VIDEO_DIM, HEADS, AUDIO_HEAD_DIM,
            q_pe=audio_cross_pe, k_pe=video_cross_pe,
        )
        v2a_gate = (
            a2v_audio_table[4].view(1, 1, 1, AUDIO_DIM)
            + a_cross_gate_ts
        ).squeeze(2)
        audio = audio + v2a * v2a_gate
        if stage_trace is not None:
            stage_trace["audio_v2a"] = audio.float().square().mean().sqrt().item()
        del video_pre_av, audio_pre_av, v_norm3, a_norm3, a2v_a_scaled, a2v_v_scaled
        del v2a_a_scaled, v2a_v_scaled, a2v, a2v_gate, v2a, v2a_gate

        # Video/audio gated feed-forward networks.
        v_shift, v_scale = self.ada(v_table, v_ts, 3, 5)
        v_ff_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_ff_input = v_ff_input * (1 + v_scale) + v_shift
        trace_video_ffn = stage_trace if stage_trace is not None and stage_trace.get("trace_video_ffn") else None
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_residual_in", video)
            self._trace_rms(trace_video_ffn, "video_ffn_norm_adaln", v_ff_input)
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["residual_in"] = video.detach().cpu().numpy().copy()
        v_ff = self.feed_forward(
            "ff", v_ff_input, VIDEO_DIM, self.video_ff_hidden,
            trace_video_ffn, video_ffn_reference_capture,
        )
        v_ff_gate = self.ada(v_table, v_ts, 5, 6)[0]
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["gate"] = v_ff_gate.detach().cpu().numpy().copy()
            video_ffn_reference_capture["gated_update_cuda"] = (v_ff * v_ff_gate).detach().cpu().numpy().copy()
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_gate", v_ff_gate)
            self._trace_rms(trace_video_ffn, "video_ffn_gated_update", v_ff * v_ff_gate)
        video = video + v_ff * v_ff_gate
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["residual_out_cuda"] = video.detach().cpu().numpy().copy()
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_residual_out", video)

        a_shift, a_scale = self.ada(a_table, a_ts, 3, 5)
        a_ff_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_ff_input = a_ff_input * (1 + a_scale) + a_shift
        self._trace_rms(stage_trace, "audio_ffn_residual_in", audio)
        self._trace_rms(stage_trace, "audio_ffn_norm_adaln", a_ff_input)
        if ffn_reference_capture is not None:
            ffn_reference_capture["residual_in"] = audio.detach().cpu().numpy().copy()
        a_ff = self.feed_forward(
            "audio_ff", a_ff_input, AUDIO_DIM, self.audio_ff_hidden,
            stage_trace, ffn_reference_capture,
        )
        a_ff_gate = self.ada(a_table, a_ts, 5, 6)[0]
        if ffn_reference_capture is not None:
            ffn_reference_capture["audio_ffn_gate_actual"] = a_ff_gate.detach().cpu().numpy().copy()
        self._trace_rms(stage_trace, "audio_ffn_gate", a_ff_gate)
        self._trace_rms(stage_trace, "audio_ffn_gated_update", a_ff * a_ff_gate)
        if ffn_reference_capture is not None:
            ffn_reference_capture["gate"] = a_ff_gate.detach().cpu().numpy().copy()
            ffn_reference_capture["gated_update_cuda"] = (a_ff * a_ff_gate).detach().cpu().numpy().copy()
        audio = audio + a_ff * a_ff_gate
        if ffn_reference_capture is not None:
            ffn_reference_capture["residual_out_cuda"] = audio.detach().cpu().numpy().copy()
        self._trace_rms(stage_trace, "audio_ffn_residual_out", audio)
        if stage_trace is not None:
            stage_trace["audio_ffn"] = audio.float().square().mean().sqrt().item()

        del v_table, a_table, a2v_audio_table, a2v_video_table
        del v_ts, a_ts, v_cross_ss_ts, a_cross_ss_ts, v_cross_gate_ts, a_cross_gate_ts
        del v_shift, v_scale, v_ff_input, v_ff, v_ff_gate
        del a_shift, a_scale, a_ff_input, a_ff, a_ff_gate
        return video, audio


def _make_positions(video_tokens, audio_tokens, device):
    # A compact deterministic diagnostic grid centered inside the configured
    # LTX positional ranges. It is not derived from a VAE latent patchifier.
    rows = int(math.ceil(math.sqrt(video_tokens)))
    cols = int(math.ceil(video_tokens / rows))
    idx = torch.arange(video_tokens, dtype=torch.float32)
    frame = torch.full_like(idx, 240.0)  # 10 seconds * 24 FPS; normalized to 10.
    y = 1024.0 + (torch.floor(idx / cols) - (rows - 1) / 2.0) * 32.0
    x = 1024.0 + (torch.remainder(idx, cols) - (cols - 1) / 2.0) * 32.0
    video_coords = torch.stack((frame, y, x), dim=0).unsqueeze(0)
    audio_idx = torch.arange(audio_tokens, dtype=torch.float32)
    audio_coords = (10.0 + (audio_idx - (audio_tokens - 1) / 2.0) * 0.25).view(1, 1, -1)
    return video_coords.to(device), audio_coords.to(device)


def _rope(coords, dim, heads, max_pos):
    # Match ComfyUI's LTXBaseModel._precompute_freqs_cis implementation.
    # apply_rotary_emb expects (rotation_matrix, split_mode), not separate
    # cosine/sine tensors.
    from comfy.ldm.lightricks.model import (
        generate_freq_grid_np,
        generate_freqs,
        freqs_cis_matrix,
    )
    coords = coords.to(device="cpu", dtype=torch.float32)
    indices = generate_freq_grid_np(10000.0, coords.shape[1], dim)
    freqs = generate_freqs(indices, coords, max_pos, False)
    pad_size = dim // 2 - freqs.shape[-1]
    if pad_size < 0:
        raise ValueError(
            f"RoPE frequency width {freqs.shape[-1]} exceeds target {dim // 2}"
        )
    return freqs_cis_matrix(
        freqs,
        pad_size,
        True,
        heads,
        torch.float32,
    )[0].to(device="cuda"), True


def run_av_block(checkpoint, block_index, video_context, audio_context,
                 attention_mask, video_tokens=8, audio_tokens=8):
    if not torch.cuda.is_available():
        raise RuntimeError("B5 AV block execution requires CUDA; CPU fallback is disabled")
    if not 0 <= int(block_index) < 48:
        raise ValueError("Block index must be in the checkpoint range 0..47")
    if not 1 <= int(video_tokens) <= 32 or not 1 <= int(audio_tokens) <= 32:
        raise ValueError("B5 probe token counts must be between 1 and 32")

    path = _resolve_gguf(checkpoint)
    reader = GGUFReader(path)
    weights = GGUFBlockWeights(reader, block_index)

    if video_context.ndim != 3 or audio_context.ndim != 3:
        raise ValueError("Video/audio contexts must be [B,T,3840]")
    if video_context.shape != audio_context.shape:
        raise ValueError("Video/audio context shapes must match")
    if video_context.shape[-1] != CAPTION_DIM:
        raise ValueError(f"Connector caption width must be {CAPTION_DIM}, got {video_context.shape[-1]}")
    if attention_mask.shape != video_context.shape[:2] or attention_mask.dtype != torch.bool:
        raise ValueError("Boolean attention mask must match the [B,T] text-context shape")
    if not torch.isfinite(video_context).all() or not torch.isfinite(audio_context).all():
        raise ValueError("Text contexts contain NaN or Inf")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()
    batch = video_context.shape[0]
    vctx = video_context.to(device=device, dtype=torch.float32).contiguous()
    actx = audio_context.to(device=device, dtype=torch.float32).contiguous()
    # LTX-2 19B performs both caption projections in the DiT, after the
    # 3840-wide connector outputs. The 20B pre-connector projection path is
    # intentionally not used for this checkpoint.
    vctx = weights.global_linear("caption_projection.linear_1.weight", vctx, CAPTION_DIM, VIDEO_DIM)
    vctx = F.gelu(vctx, approximate="tanh")
    vctx = weights.global_linear("caption_projection.linear_2.weight", vctx, VIDEO_DIM, VIDEO_DIM)
    actx = weights.global_linear("audio_caption_projection.linear_1.weight", actx, CAPTION_DIM, AUDIO_DIM)
    actx = F.gelu(actx, approximate="tanh")
    actx = weights.global_linear("audio_caption_projection.linear_2.weight", actx, AUDIO_DIM, AUDIO_DIM)
    mask = attention_mask.to(device=device).view(batch, 1, 1, -1).contiguous()

    generator = torch.Generator(device="cuda")
    generator.manual_seed(20261201 + int(block_index))
    video = torch.randn((batch, video_tokens, VIDEO_DIM), generator=generator, device=device, dtype=torch.float32) * 0.1
    audio = torch.randn((batch, audio_tokens, AUDIO_DIM), generator=generator, device=device, dtype=torch.float32) * 0.1

    v_coords, a_coords = _make_positions(video_tokens, audio_tokens, device)
    v_rope_coords = v_coords.clone()
    v_rope_coords[:, 0] /= 24.0
    v_pe = _rope(v_rope_coords, VIDEO_DIM, HEADS, [20, 2048, 2048])
    a_pe = _rope(a_coords, AUDIO_DIM, HEADS, [20])
    v_cross_pe = _rope(v_rope_coords[:, 0:1, :], AUDIO_DIM, HEADS, [20])
    a_cross_pe = _rope(a_coords, AUDIO_DIM, HEADS, [20])

    with torch.inference_mode():
        video_out, audio_out = weights.forward(
            video, audio, vctx, actx, mask, v_pe, a_pe, v_cross_pe, a_cross_pe
        )
    torch.cuda.synchronize()

    if not torch.isfinite(video_out).all() or not torch.isfinite(audio_out).all():
        raise RuntimeError("B5 AV block output contains NaN or Inf")
    elapsed_ms = (time.perf_counter() - total_start) * 1000.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    quant_summary = ", ".join(f"{k}={v}" for k, v in sorted(weights.quant_counts.items()))
    report = "\n".join([
        "TEST B5.0 | real GGUF single-block AV transformer forward",
        f"CHECKPOINT: {os.path.basename(path)}",
        f"BLOCK: {block_index} | block tensors: {weights.block_tensor_count}/72 | transformer blocks: 48",
        "BLOCK CONFIG: video=4096 (32x128) | audio=2048 (32x64) | connector=3840",
        f"CONNECTOR INPUT: video={tuple(video_context.shape)} | audio={tuple(audio_context.shape)} | mask={tuple(attention_mask.shape)}",
        f"CAPTION PROJECTIONS: video={tuple(vctx.shape)} | audio={tuple(actx.shape)} | LTX-2 19B DiT-side",
        f"DIAGNOSTIC HIDDEN INPUTS: video={tuple(video.shape)} | audio={tuple(audio.shape)} | deterministic synthetic FP32",
        "TIMESTEP MODULATION: zero diagnostic tensors; checkpoint AdaLN tables active",
        "ROPE: ComfyUI LTX split-RoPE helpers | explicit deterministic diagnostic positions",
        f"REAL WEIGHT PROJECTIONS EXECUTED: {weights.linear_count} | formats: {quant_summary}",
        f"VIDEO OUTPUT: {tuple(video_out.shape)} | finite=True | RMS={video_out.square().mean().sqrt().item():.7g}",
        f"AUDIO OUTPUT: {tuple(audio_out.shape)} | finite=True | RMS={audio_out.square().mean().sqrt().item():.7g}",
        f"TOTAL B5 TIME: {elapsed_ms:.3f} ms | CUDA PEAK ALLOCATED: {peak_mb:.1f} MiB",
        "RESULT: PASS",
        "SCOPE: one real-weight AV transformer block with actual connector contexts; hidden activations and timestep modulation are synthetic. Not full-model inference or generation.",
    ])
    print(
        f"[LTX-2 BETA B5.0] block={block_index} | projections={weights.linear_count} | "
        f"video={tuple(video_out.shape)} | audio={tuple(audio_out.shape)} | "
        f"finite=True | total={elapsed_ms:.1f}ms"
    )
    del weights, reader, vctx, actx, mask, video, audio, video_out, audio_out
    torch.cuda.empty_cache()
    return report


class LTX2AVBlockForwardProbe:
    @classmethod
    def INPUT_TYPES(cls):
        choices = _gguf_file_choices() or ["<no GGUF files found in diffusion_models>"]
        return {
            "required": {
                "checkpoint": (choices,),
                "block_index": ("INT", {"default": 10, "min": 0, "max": 47}),
                "video_context": ("LTX2_VIDEO_CONTEXT",),
                "audio_context": ("LTX2_AUDIO_CONTEXT",),
                "attention_mask": ("LTX2_ATTENTION_MASK",),
                "video_tokens": ("INT", {"default": 8, "min": 1, "max": 32}),
                "audio_tokens": ("INT", {"default": 8, "min": 1, "max": 32}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = "LTX-2 Beta/Diagnostics"
    OUTPUT_NODE = True

    def run(self, checkpoint, block_index, video_context, audio_context,
            attention_mask, video_tokens, audio_tokens):
        report = run_av_block(
            checkpoint, block_index, video_context, audio_context,
            attention_mask, video_tokens, audio_tokens,
        )
        return {"ui": {"text": [report]}, "result": (report,)}
