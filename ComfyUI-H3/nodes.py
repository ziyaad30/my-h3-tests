"""ComfyUI node registration for MiniMax H3."""

from .h3_duration import H3SecondsToFrames
from .h3_lora import H3LoRALoader
from .h3_lora_stack import H3LoRAStackNode
from .h3_model_loader import H3ModelLoader
from .h3_ref2va_model_loader import H3Ref2VAModelLoader
from .h3_ref2va_conditioning import H3Ref2VALoRADiagnostic, H3Ref2VALoRADepthProfile, H3Ref2VAImageReferenceEncode, H3Ref2VALoRATailChainDiagnostic, H3Ref2VAImageReferencePackingTest
from .h3_model_loader_prototype import H3ModelLoader_prototype
from .h3_lora_prototype import H3LoRALoader_prototype
from .h3_sampler_prototype import H3Sampler_prototype
from .h3_sampler_res_multistep_latent import H3SamplerResMultistepLatent
from .h3_size import H3Size
from .h3_text_encoder import H3Conditioning
from .h3_ref2va_vision_encoder import H3Ref2VAQwenVisionTest, H3Ref2VAQwenVisionConditioning
from .h3_performance_profiler import H3PerformanceProfiler
from .h3_video_vae_beta import H3VideoVAEDecodeTiled
from .h3_video_vae_encode_native import H3VideoVAEEncodeNative

NODE_CLASS_MAPPINGS = {
    "H3Conditioning": H3Conditioning,
    "H3ModelLoader": H3ModelLoader,
    "H3Ref2VAModelLoader": H3Ref2VAModelLoader,
    "H3Ref2VALoRADiagnostic": H3Ref2VALoRADiagnostic,
    "H3Ref2VALoRADepthProfile": H3Ref2VALoRADepthProfile,
    "H3Ref2VALoRATailChainDiagnostic": H3Ref2VALoRATailChainDiagnostic,
    "H3Ref2VAImageReferenceEncode": H3Ref2VAImageReferenceEncode,
    "H3Ref2VAImageReferencePackingTest": H3Ref2VAImageReferencePackingTest,
    "H3Ref2VAQwenVisionTest": H3Ref2VAQwenVisionTest,
    "H3Ref2VAQwenVisionConditioning": H3Ref2VAQwenVisionConditioning,
    "H3ModelLoader_prototype": H3ModelLoader_prototype,
    "H3LoRALoader_prototype": H3LoRALoader_prototype,
    "H3Sampler_prototype": H3Sampler_prototype,
    "H3SamplerResMultistepLatent": H3SamplerResMultistepLatent,
    "H3LoRALoader": H3LoRALoader,
    "H3LoRAStack": H3LoRAStackNode,
    "H3VideoVAEDecodeTiled": H3VideoVAEDecodeTiled,
    "H3VideoVAEEncodeNative": H3VideoVAEEncodeNative,
    "H3Size": H3Size,
    "H3SecondsToFrames": H3SecondsToFrames,
    "H3PerformanceProfiler": H3PerformanceProfiler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3Conditioning": "H3 Conditioning",
    "H3ModelLoader": "H3 Model Loader",
    "H3Ref2VAModelLoader": "H3 Ref2VA Model Loader (Inventory)",
    "H3Ref2VALoRADiagnostic": "H3 Ref2VA + Turbo LoRA Single-Block Test",
    "H3Ref2VALoRADepthProfile": "H3 Ref2VA + Turbo LoRA Depth Profile (Blocks 0/24/49)",
    "H3Ref2VALoRATailChainDiagnostic": "H3 Ref2VA + Turbo LoRA Tail-Chain Test (Blocks 47-49)",
    "H3Ref2VAImageReferenceEncode": "H3 Ref2VA Image Reference Encode (Pre-sized Image)",
    "H3Ref2VAImageReferencePackingTest": "H3 Ref2VA Image Reference Packed-Sequence Test",
    "H3Ref2VAQwenVisionTest": "H3 Ref2VA Qwen3-VL Vision Test (llama.cpp)",
    "H3Ref2VAQwenVisionConditioning": "H3 Ref2VA Qwen3-VL Vision Conditioning Encode (Native CLIP)",
    "H3ModelLoader_prototype": "H3 Model Loader_prototype",
    "H3LoRALoader_prototype": "H3 LoRA Loader_prototype",
    "H3Sampler_prototype": "H3 Sampler_prototype",
    "H3SamplerResMultistepLatent": "H3 Sampler (BETA)",
    "H3LoRALoader": "H3 LoRA Loader",
    "H3LoRAStack": "H3 LoRA Stack",
    "H3VideoVAEDecodeTiled": "H3 VAE Decode (Tiled)",
    "H3VideoVAEEncodeNative": "Native VAE Encode - H3",
    "H3Size": "MiniMax H3 Size",
    "H3SecondsToFrames": "H3 Seconds to Frames",
    "H3PerformanceProfiler": "H3 Performance Profiler (Single Block)",
}
