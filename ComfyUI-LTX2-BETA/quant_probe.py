"""B4.0 real-checkpoint packed K-quant loader/kernel integration probe."""
from __future__ import annotations
import os
import numpy as np
import torch
import folder_paths
from gguf.quants import Q3_K,Q5_K
from .gguf_reader import GGUFReader,GGML_TYPES
from .quant_linear import LTX2PackedKQuantLinear

def _gguf_choices():
    found=set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if os.path.isdir(root):
            for current,dirs,files in os.walk(root):
                dirs[:]=[d for d in dirs if not d.startswith(".")]
                for f in files:
                    if f.lower().endswith(".gguf"):
                        found.add(os.path.relpath(os.path.join(current,f),root).replace("\\","/"))
    return sorted(found,key=str.casefold)

def _resolve(name):
    for root in folder_paths.get_folder_paths("diffusion_models"):
        base=os.path.abspath(root); path=os.path.abspath(os.path.join(base,name))
        try:
            if os.path.commonpath((base,path))==base and os.path.isfile(path) and path.lower().endswith(".gguf"): return path
        except ValueError: pass
    raise FileNotFoundError(f"GGUF not found in diffusion_models: {name}")

class LTX2KQuantProjectionProbe:
    @classmethod
    def INPUT_TYPES(cls):
        choices=_gguf_choices() or ["<no GGUF files found>"]
        return {"required":{"checkpoint":(choices,),"block":("INT",{"default":10,"min":0,"max":47}),"module":(["attn1.to_q.weight","attn1.to_k.weight","attn1.to_v.weight","attn1.to_out.0.weight"],)}}
    RETURN_TYPES=("STRING",); RETURN_NAMES=("report",); FUNCTION="run"; CATEGORY="LTX-2 Beta/Diagnostics"; OUTPUT_NODE=True
    def run(self,checkpoint,block,module):
        if checkpoint.startswith("<no GGUF"): raise FileNotFoundError("No GGUF files found in diffusion_models")
        path=_resolve(checkpoint); reader=GGUFReader(path)
        name=f"transformer_blocks.{int(block)}.{module}"
        entry=next((x for x in reader.tensors if x[0]==name),None)
        if entry is None: raise KeyError(f"Checkpoint tensor missing: {name}")
        _,dims,kind,_=entry; qname={11:"Q3_K",13:"Q5_K"}.get(kind)
        if qname is None: raise ValueError(f"{name} is {GGML_TYPES.get(kind,f"GGML_TYPE_{kind}")}, not Q3_K/Q5_K; this probe validates packed K-quant only")
        layer=LTX2PackedKQuantLinear.from_gguf(reader,name)
        rows,cols=layer.out_features,layer.in_features; tokens=4
        idx=np.arange(cols,dtype=np.float32)
        cpu=np.stack([np.sin(idx*np.float32(.013+i*.001))+np.cos(idx*np.float32(.007+i*.0007)) for i in range(tokens)]).astype(np.float32)
        x=torch.from_numpy(cpu.copy()).to("cuda")
        with torch.inference_mode(): actual=layer(x).cpu().numpy()
        decoder=Q3_K if qname=="Q3_K" else Q5_K
        entry_offset=reader.data_offset+int(entry[3]); blocks_per_row=cols//256; total_blocks=rows*blocks_per_row
        ref=np.empty((tokens,rows),dtype=np.float32)
        with open(path,"rb") as f:
            for first in range(0,total_blocks,4096):
                count=min(4096,total_blocks-first)
                if count%blocks_per_row: raise RuntimeError("Reference chunk is not row aligned")
                f.seek(entry_offset+first*layer.block_bytes); raw=f.read(count*layer.block_bytes)
                if len(raw)!=count*layer.block_bytes: raise IOError("Short read building independent CPU reference")
                decoded=decoder.dequantize_blocks(np.frombuffer(raw,dtype=np.uint8).reshape(count,layer.block_bytes)).reshape(-1,cols).astype(np.float32,copy=False)
                first_row=first//blocks_per_row; ref[:,first_row:first_row+decoded.shape[0]]=cpu@decoded.T
        delta=np.abs(actual-ref); max_abs=float(delta.max()); passed=bool(np.allclose(actual,ref,rtol=1e-4,atol=1e-4))
        report="\\n".join([f"FILE: {os.path.basename(path)}","TEST B4.0 | real GGUF packed K-quant loader + CUDA Triton projection",f"TENSOR: {name}",f"QUANTIZATION: {qname}",f"GGUF DIMENSIONS: {list(dims)} | logical matrix: [{rows},{cols}]",f"PACKED GPU WEIGHTS: {layer.payload_bytes} bytes | expanded GPU matrix: NO",f"TOKENS: {tokens}",f"MAX ABS DIFFERENCE: {max_abs:.9g}","TOLERANCE: rtol=1e-4, atol=1e-4",f"REFERENCE: {'PASS' if passed else 'FAIL'}","SCOPE: one real GGUF linear projection only; no transformer block or generation inference."])
        print(f"[LTX-2 BETA B4.0] {qname} {name} | max_abs={max_abs:.7g} | {'PASS' if passed else 'FAIL'}")
        if not passed: raise RuntimeError(report)
        return {"ui":{"text":[report]},"result":(report,)}
