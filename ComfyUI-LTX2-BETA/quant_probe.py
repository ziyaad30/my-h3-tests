"""B4.1 paired real-checkpoint Q3_K/Q5_K projection validation."""
from __future__ import annotations
import os
import numpy as np
import torch
import folder_paths
from gguf.quants import Q3_K, Q5_K
from .gguf_reader import GGUFReader, GGML_TYPES
from .quant_linear import LTX2PackedKQuantLinear

def _gguf_choices():
    found=set()
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if os.path.isdir(root):
            for current,dirs,files in os.walk(root):
                dirs[:]=[d for d in dirs if not d.startswith(".")]
                for filename in files:
                    if filename.lower().endswith(".gguf"):
                        found.add(os.path.relpath(os.path.join(current,filename),root).replace("\\","/"))
    return sorted(found,key=str.casefold)

def _resolve(name):
    for root in folder_paths.get_folder_paths("diffusion_models"):
        base=os.path.abspath(root)
        path=os.path.abspath(os.path.join(base,name))
        try:
            if os.path.commonpath((base,path))==base and os.path.isfile(path) and path.lower().endswith(".gguf"):
                return path
        except ValueError:
            pass
    raise FileNotFoundError(f"GGUF not found in diffusion_models: {name}")

def _projection_check(path,reader,tensor_name,expected_quant):
    entry=next((item for item in reader.tensors if item[0]==tensor_name),None)
    if entry is None:
        raise KeyError(f"Checkpoint tensor missing: {tensor_name}")
    _,dims,kind,_=entry
    quant_name={11:"Q3_K",13:"Q5_K"}.get(kind)
    if quant_name!=expected_quant:
        raise ValueError(f"{tensor_name}: expected {expected_quant}, found {GGML_TYPES.get(kind,kind)}")
    layer=LTX2PackedKQuantLinear.from_gguf(reader,tensor_name)
    rows,cols=layer.out_features,layer.in_features
    if (rows,cols)!=(4096,4096):
        raise ValueError(f"{tensor_name}: expected logical [4096,4096], got [{rows},{cols}]")
    tokens=4
    idx=np.arange(cols,dtype=np.float32)
    cpu=np.stack([
        np.sin(idx*np.float32(.013+i*.001))+np.cos(idx*np.float32(.007+i*.0007))
        for i in range(tokens)
    ]).astype(np.float32)
    x=torch.from_numpy(cpu.copy()).to("cuda")
    with torch.inference_mode():
        actual=layer(x).cpu().numpy()
    decoder=Q3_K if expected_quant=="Q3_K" else Q5_K
    entry_offset=reader.data_offset+int(entry[3])
    blocks_per_row=cols//256
    total_blocks=rows*blocks_per_row
    reference=np.empty((tokens,rows),dtype=np.float32)
    with open(path,"rb") as handle:
        for first in range(0,total_blocks,4096):
            count=min(4096,total_blocks-first)
            if count%blocks_per_row:
                raise RuntimeError("CPU reference chunk is not row aligned")
            handle.seek(entry_offset+first*layer.block_bytes)
            raw=handle.read(count*layer.block_bytes)
            if len(raw)!=count*layer.block_bytes:
                raise IOError(f"{tensor_name}: short payload read for CPU reference")
            packed=np.frombuffer(raw,dtype=np.uint8).reshape(count,layer.block_bytes)
            decoded=decoder.dequantize_blocks(packed).reshape(-1,cols).astype(np.float32,copy=False)
            first_row=first//blocks_per_row
            reference[:,first_row:first_row+decoded.shape[0]]=cpu@decoded.T
    delta=np.abs(actual-reference)
    max_abs=float(delta.max())
    passed=bool(np.allclose(actual,reference,rtol=1e-4,atol=1e-4))
    return {
        "name":tensor_name,"quant":expected_quant,"dims":dims,
        "payload":layer.payload_bytes,"max_abs":max_abs,"passed":passed,
    }

class LTX2KQuantPairedProjectionProbe:
    @classmethod
    def INPUT_TYPES(cls):
        choices=_gguf_choices() or ["<no GGUF files found>"]
        return {"required":{"checkpoint":(choices,)}}
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("report",)
    FUNCTION="run"
    CATEGORY="LTX-2 Beta/Diagnostics"
    OUTPUT_NODE=True

    def run(self,checkpoint):
        if checkpoint.startswith("<no GGUF"):
            raise FileNotFoundError("No GGUF files found in diffusion_models")
        path=_resolve(checkpoint)
        reader=GGUFReader(path)
        cases=[
            ("transformer_blocks.10.attn1.to_q.weight","Q3_K"),
            ("transformer_blocks.0.attn1.to_q.weight","Q5_K"),
        ]
        results=[]
        for name,quant in cases:
            result=_projection_check(path,reader,name,quant)
            results.append(result)
            print(f"[LTX-2 BETA B4.1] {quant} {name} | max_abs={result['max_abs']:.7g} | {'PASS' if result['passed'] else 'FAIL'}")
            if not result["passed"]:
                break
        lines=[
            f"FILE: {os.path.basename(path)}",
            "TEST B4.1 | paired real GGUF Q3_K + Q5_K packed CUDA projections",
            "INPUT: four deterministic float32 token vectors per projection",
            "REFERENCE: independent CPU GGUF dequantization + NumPy matrix multiply",
        ]
        for result in results:
            lines.extend([
                f"TENSOR: {result['name']}",
                f"QUANTIZATION: {result['quant']} | GGUF DIMS: {list(result['dims'])}",
                f"PACKED GPU BYTES: {result['payload']} | expanded GPU matrix: NO",
                f"MAX ABS DIFFERENCE: {result['max_abs']:.9g}",
                f"REFERENCE: {'PASS' if result['passed'] else 'FAIL'}",
            ])
        passed=len(results)==len(cases) and all(item["passed"] for item in results)
        lines.extend([
            "TOLERANCE: rtol=1e-4, atol=1e-4",
            f"OVERALL: {'PASS' if passed else 'FAIL'}",
            "SCOPE: two individual linear projections; no transformer block or generation inference.",
        ])
        report="\n".join(lines)
        if not passed:
            raise RuntimeError(report)
        return {"ui":{"text":[report]},"result":(report,)}
