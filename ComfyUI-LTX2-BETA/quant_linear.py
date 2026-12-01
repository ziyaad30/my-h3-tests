"""Packed GGUF K-quant linear projection for LTX-2 beta."""
from __future__ import annotations
import numpy as np
import torch
from .kquant_kernels import _fused_kquant_linear

FORMATS={"Q3_K":(11,110),"Q5_K":(13,176)}

class LTX2PackedKQuantLinear:
    def __init__(self, packed, in_features, out_features, quant_type, tensor_name=""):
        if quant_type not in FORMATS: raise ValueError(f"Unsupported quantization: {quant_type}")
        if not torch.cuda.is_available(): raise RuntimeError("LTX-2 K-quant linear requires CUDA; CPU fallback is disabled")
        if packed.device.type!="cuda" or packed.dtype!=torch.uint8 or packed.ndim!=1: raise TypeError("Packed weights must be a flat CUDA uint8 tensor")
        self.quant_type=quant_type; self.quant_kind,self.block_bytes=FORMATS[quant_type]
        self.in_features=int(in_features); self.out_features=int(out_features)
        if self.in_features<=0 or self.out_features<=0 or self.in_features%256: raise ValueError("Invalid K-quant matrix dimensions")
        self.blocks_per_row=self.in_features//256
        expected=self.out_features*self.blocks_per_row*self.block_bytes
        if packed.numel()!=expected: raise ValueError(f"Packed byte count {packed.numel()} != expected {expected}")
        self.packed_weights=packed.contiguous(); self.tensor_name=tensor_name

    @classmethod
    def from_gguf(cls, reader, tensor_name, device="cuda"):
        matches=[item for item in reader.tensors if item[0]==tensor_name]
        if len(matches)!=1: raise KeyError(f"Expected one tensor {tensor_name!r}, found {len(matches)}")
        name,dims,kind,offset=matches[0]
        type_names={11:"Q3_K",13:"Q5_K"}
        if kind not in type_names: raise ValueError(f"{name}: only Q3_K/Q5_K matrices are supported, got GGML type {kind}")
        if len(dims)!=2: raise ValueError(f"{name}: expected rank-2 matrix, got {dims}")
        in_features,out_features=map(int,dims)
        qtype=type_names[kind]; block_bytes=FORMATS[qtype][1]
        if in_features%256: raise ValueError(f"{name}: input width {in_features} is not K-block aligned")
        payload_size=reader.tensor_nbytes(dims,kind)
        expected=out_features*(in_features//256)*block_bytes
        if payload_size!=expected: raise ValueError(f"{name}: payload {payload_size} bytes != expected {expected}")
        absolute=reader.data_offset+int(offset)
        if absolute<reader.data_offset or absolute+payload_size>reader.file_size: raise ValueError(f"{name}: payload range outside GGUF file")
        with open(reader.path,"rb") as f:
            f.seek(absolute); raw=f.read(payload_size)
        if len(raw)!=payload_size: raise IOError(f"{name}: short GGUF payload read")
        packed=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy()).to(torch.device(device))
        layer=cls(packed,in_features,out_features,qtype,name)
        layer.gguf_dimensions=tuple(dims); layer.payload_bytes=payload_size
        return layer

    def __call__(self, inputs, bias=None):
        if not isinstance(inputs,torch.Tensor) or inputs.device.type!="cuda" or inputs.dtype!=torch.float32: raise TypeError("Inputs must be CUDA float32")
        if inputs.ndim!=2 or inputs.shape[1]!=self.in_features: raise ValueError(f"Expected [tokens,{self.in_features}], got {tuple(inputs.shape)}")
        if inputs.shape[0]<1: raise ValueError("At least one input token is required")
        output=torch.empty((inputs.shape[0],self.out_features),device=inputs.device,dtype=torch.float32)
        _fused_kquant_linear(self.packed_weights,inputs.contiguous(),output,self.out_features,self.in_features,self.blocks_per_row,self.quant_kind,self.block_bytes)
        if bias is not None:
            b=torch.as_tensor(bias,device=output.device,dtype=torch.float32)
            if b.shape!=(self.out_features,): raise ValueError(f"Bias shape {tuple(b.shape)} != {(self.out_features,)}")
            output.add_(b)
        return output
