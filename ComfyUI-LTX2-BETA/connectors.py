"""Official ComfyUI LTX-2 1D AV text connectors."""
from __future__ import annotations
from pathlib import Path
import torch
from safetensors import safe_open
from .gemma_encoder import AUDIO_PREFIX, GEMMA_HIDDEN, VIDEO_PREFIX

CONNECTOR_HEADS=30
CONNECTOR_HEAD_DIM=128
CONNECTOR_LAYERS=2
CONNECTOR_REGISTERS=128


def _new_connector():
    try:
        import comfy.ops
        from comfy.ldm.lightricks.embeddings_connector import Embeddings1DConnector
    except Exception as exc:
        raise RuntimeError("This ComfyUI build does not expose the official LTX Embeddings1DConnector") from exc
    dtype=torch.bfloat16
    operations=comfy.ops.pick_operations(dtype,dtype,disable_fast_fp8=True)
    return Embeddings1DConnector(
        attention_head_dim=CONNECTOR_HEAD_DIM,
        num_attention_heads=CONNECTOR_HEADS,
        num_layers=CONNECTOR_LAYERS,
        positional_embedding_max_pos=[4096],
        num_learnable_registers=CONNECTOR_REGISTERS,
        apply_gated_attention=False,
        connector_ff_bias=True,
        dtype=dtype,
        device=torch.device("cpu"),
        operations=operations,
        split_rope=True,
        double_precision_rope=True,
    )


def _load_one_connector(checkpoint_path: str,prefix: str):
    path=Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Connector checkpoint not found: {path}")
    module=_new_connector()
    # ComfyUI may enable lazy Linear initialization (AIMDO). In that mode,
    # Linear weights are absent from state_dict() until checkpoint loading.
    expected_shapes={name:tuple(tensor.shape) for name,tensor in module.state_dict().items()}
    for module_name, submodule in module.named_modules():
        if isinstance(submodule, torch.nn.Linear):
            weight_name=f"{module_name}.weight" if module_name else "weight"
            bias_name=f"{module_name}.bias" if module_name else "bias"
            expected_shapes[weight_name]=(submodule.out_features,submodule.in_features)
            if submodule.bias is not None or getattr(submodule,"comfy_need_lazy_init_bias",False):
                expected_shapes[bias_name]=(submodule.out_features,)
    with safe_open(str(path),framework="pt",device="cpu") as sf:
        actual_keys={key[len(prefix):] for key in sf.keys() if key.startswith(prefix)}
        expected_keys=set(expected_shapes)
        missing=sorted(expected_keys-actual_keys)
        unexpected=sorted(actual_keys-expected_keys)
        if missing or unexpected:
            raise RuntimeError(f"Connector checkpoint schema mismatch for {prefix.rstrip('.')}: missing={missing}; unexpected={unexpected}")
        if len(actual_keys)!=29:
            raise RuntimeError(f"Expected 29 tensors for {prefix.rstrip('.')}, found {len(actual_keys)}")
        state={}
        for name in sorted(actual_keys):
            full_name=prefix+name
            tensor_slice=sf.get_slice(full_name)
            actual_shape=tuple(tensor_slice.get_shape())
            if actual_shape!=expected_shapes[name]:
                raise RuntimeError(f"Shape mismatch for {full_name}: checkpoint={actual_shape}, module={expected_shapes[name]}")
            tensor=sf.get_tensor(full_name)
            if tensor.dtype!=torch.bfloat16:
                raise RuntimeError(f"Expected BF16 tensor {full_name}, found {tensor.dtype}")
            state[name]=tensor
    incompatible=module.load_state_dict(state,strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict connector load failed: missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}")
    loaded_keys=set(module.state_dict())
    if loaded_keys!=expected_keys:
        raise RuntimeError(f"Connector did not materialize its complete state: loaded={len(loaded_keys)}, expected={len(expected_keys)}")
    del state
    module.eval()
    return module


def _configure_turing_attention(module, backend="Auto"):
    """Configure only this connector's attention modules; never alter ComfyUI globally."""
    if backend not in ("Auto", "PyTorch SDPA", "xFormers"):
        raise ValueError(f"Unsupported connector attention backend: {backend}")
    try:
        import comfy.ldm.modules.attention as attention_backend
    except Exception as exc:
        raise RuntimeError("Could not import ComfyUI's PyTorch attention backend") from exc
    if backend == "xFormers":
        try:
            import xformers.ops  # noqa: F401
        except Exception as exc:
            raise RuntimeError("xFormers was selected, but xformers.ops is not importable in this ComfyUI environment") from exc
    function_name = "attention_xformers" if backend == "xFormers" else "attention_pytorch"
    function = getattr(attention_backend, function_name, None)
    if function is None:
        raise RuntimeError(f"ComfyUI does not provide {function_name}; choose Auto or PyTorch SDPA")
    count=0
    for submodule in module.modules():
        preferred=getattr(submodule,"comfy_attention",None)
        if preferred is not None and hasattr(preferred,"function"):
            preferred.function=function
            count+=1
    if count==0:
        raise RuntimeError("No ComfyUI attention modules found to configure for GTX 1650 FP16 execution")
    return count


def _run_one_connector(module,features:torch.Tensor,attention_mask:torch.Tensor,attention_backend="Auto"):
    if not torch.cuda.is_available():
        raise RuntimeError("LTX-2 connector execution requires CUDA; CPU fallback is disabled")
    device=torch.device("cuda")
    # GTX 1650 (sm75) has no BF16 tensor-core support. Keep checkpoint tensors
    # in BF16 on disk/CPU, but execute this connector in FP16 using PyTorch SDPA.
    # The backend override is attached to this connector's attention modules;
    # ComfyUI's global attention selection is not modified.
    attention_modules=_configure_turing_attention(module, attention_backend)
    module=module.to(device=device,dtype=torch.float16)
    hidden=features.to(device=device,dtype=torch.float16)
    # The connector expands this mask into the additive SDPA attention bias.
    # PyTorch requires that bias dtype matches the FP16 query/key/value dtype.
    input_mask=attention_mask.to(device=device,dtype=torch.float16)
    with torch.inference_mode():
        encoded,connector_mask=module(hidden,attention_mask=input_mask)
    if encoded.ndim!=3 or encoded.shape[0]!=features.shape[0]:
        raise RuntimeError(f"Unexpected connector output shape: {tuple(encoded.shape)}")
    if encoded.shape[-1]!=GEMMA_HIDDEN:
        raise RuntimeError(f"Connector output width {encoded.shape[-1]}; expected {GEMMA_HIDDEN}")
    if not torch.isfinite(encoded).all():
        raise RuntimeError("Connector output contains NaN or Inf")
    if connector_mask is None:
        raise RuntimeError("Official connector did not return an attention mask")
    binary_mask=(connector_mask<1e-6).reshape(encoded.shape[0],-1)
    if binary_mask.shape[1]!=encoded.shape[1]:
        raise RuntimeError(f"Connector mask shape {tuple(binary_mask.shape)} does not match sequence length {encoded.shape[1]}")
    # Match the reference Lightricks processor: explicitly zero invalid/padded tokens.
    encoded=encoded * binary_mask.unsqueeze(-1).to(dtype=encoded.dtype)
    result=encoded.to(device="cpu",dtype=torch.bfloat16).contiguous()
    result_mask=binary_mask.to(device="cpu").contiguous()
    del hidden,encoded,connector_mask,binary_mask
    module=module.to(device="cpu",dtype=torch.bfloat16)
    del module
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    backend_label = "PyTorch SDPA" if attention_backend == "Auto" else attention_backend
    print(f"[LTX-2 BETA B1.3] Connector attention={backend_label} | execution=FP16 | mask=FP16 | attention_modules={attention_modules} | output=BF16")
    return result,result_mask


def encode_av_contexts(gemma_handle,features:torch.Tensor,attention_mask:torch.Tensor,attention_backend="Auto"):
    """Run video/audio connectors sequentially; only one modality's weights occupy CUDA at once."""
    if features.ndim!=3 or features.shape[-1]!=GEMMA_HIDDEN:
        raise ValueError(f"Expected projected features [B,T,{GEMMA_HIDDEN}], got {tuple(features.shape)}")
    if attention_mask.ndim!=2 or tuple(attention_mask.shape)!=tuple(features.shape[:2]):
        raise ValueError(f"Attention mask {tuple(attention_mask.shape)} does not match features {tuple(features.shape[:2])}")
    if not torch.isfinite(features).all():
        raise ValueError("Projected Gemma features contain NaN or Inf")
    outputs=[]
    masks=[]
    for modality,prefix in (("video",VIDEO_PREFIX),("audio",AUDIO_PREFIX)):
        module=_load_one_connector(gemma_handle.connector_path,prefix)
        context,mask=_run_one_connector(module,features,attention_mask,attention_backend)
        outputs.append(context)
        masks.append(mask)
        print(f"[LTX-2 BETA B1.3] {modality} connector | input={tuple(features.shape)} | output={tuple(context.shape)} | dtype={context.dtype} | finite=True")
    if outputs[0].shape!=outputs[1].shape:
        raise RuntimeError(f"Video/audio connector output mismatch: {tuple(outputs[0].shape)} vs {tuple(outputs[1].shape)}")
    if masks[0].shape!=masks[1].shape or not torch.equal(masks[0],masks[1]):
        raise RuntimeError("Video/audio connector attention masks do not match")
    return outputs[0],outputs[1],masks[0]
