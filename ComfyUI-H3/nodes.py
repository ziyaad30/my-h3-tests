"""ComfyUI node registration for MiniMax H3."""

from .h3_duration import H3SecondsToFrames
from .h3_lora import H3LoRALoader
from .h3_lora_stack import H3LoRAStackNode
from .h3_model_loader import H3ModelLoader
from .h3_model_loader_prototype import H3ModelLoader_prototype
from .h3_lora_prototype import H3LoRALoader_prototype
from .h3_sampler_prototype import H3Sampler_prototype
from .h3_sampler_ref2v import H3Ref2VSampler
from .h3_sampler_res_multistep_latent import H3SamplerResMultistepLatent
from .h3_size import H3Size
from .h3_text_encoder import H3Conditioning
from .h3_performance_profiler import H3PerformanceProfiler
from .h3_ref2va_model_loader import H3Ref2VAModelLoader
from .h3_ref2va_image_test import H3Ref2VAImageReferenceTest
from .h3_ref2va_image_resize import H3Ref2VAImageResize
from .h3_ref2va_vision_test import H3Ref2VAQwenVisionTest, H3Ref2VAConditioning
from .h3_video_vae_beta import H3VideoVAEDecodeTiled
from .h3_video_vae_encode_native import H3VideoVAEEncodeNative
from .h3_lora_diagnostic_temp import H3LoRADiagnostic_TEMP

NODE_CLASS_MAPPINGS = {
    "H3Conditioning": H3Conditioning,
    "H3ModelLoader": H3ModelLoader,
    "H3ModelLoader_prototype": H3ModelLoader_prototype,
    "H3LoRALoader_prototype": H3LoRALoader_prototype,
    "H3Sampler_prototype": H3Sampler_prototype,
    "H3Ref2VSampler": H3Ref2VSampler,
    "H3SamplerResMultistepLatent": H3SamplerResMultistepLatent,
    "H3LoRALoader": H3LoRALoader,
    "H3LoRAStack": H3LoRAStackNode,
    "H3VideoVAEDecodeTiled": H3VideoVAEDecodeTiled,
    "H3VideoVAEEncodeNative": H3VideoVAEEncodeNative,
    "H3Size": H3Size,
    "H3SecondsToFrames": H3SecondsToFrames,
    "H3PerformanceProfiler": H3PerformanceProfiler,
    "H3Ref2VAModelLoader": H3Ref2VAModelLoader,
    "H3Ref2VAImageReferenceTest": H3Ref2VAImageReferenceTest,
    "H3Ref2VAImageResize": H3Ref2VAImageResize,
    "H3Ref2VAQwenVisionTest": H3Ref2VAQwenVisionTest,
    "H3Ref2VAConditioning": H3Ref2VAConditioning,
    "H3LoRADiagnostic_TEMP": H3LoRADiagnostic_TEMP,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3Conditioning": "H3 Conditioning",
    "H3ModelLoader": "H3 Model Loader",
    "H3ModelLoader_prototype": "H3 Model Loader_prototype",
    "H3LoRALoader_prototype": "H3 LoRA Loader_prototype",
    "H3Sampler_prototype": "H3 Sampler_prototype",
    "H3Ref2VSampler": "H3 Ref2V Sampler (RES Multistep)",
    "H3SamplerResMultistepLatent": "H3 Sampler (BETA)",
    "H3LoRALoader": "H3 LoRA Loader",
    "H3LoRAStack": "H3 LoRA Stack",
    "H3VideoVAEDecodeTiled": "H3 VAE Decode (Tiled)",
    "H3VideoVAEEncodeNative": "Native VAE Encode - H3",
    "H3Size": "MiniMax H3 Size",
    "H3SecondsToFrames": "H3 Seconds to Frames",
    "H3PerformanceProfiler": "H3 Performance Profiler (Single Block)",
    "H3Ref2VAModelLoader": "H3 Ref2VA Model Loader (Inspect)",
    "H3Ref2VAImageReferenceTest": "H3 Ref2VA Image Reference Test (VAE)",
    "H3Ref2VAImageResize": "H3 Image Resize (High Quality)",
    "H3Ref2VAQwenVisionTest": "Ref2VA Qwen3-VL Vision Test",
    "H3Ref2VAConditioning": "H3 Ref2VA Conditioning",
    "H3LoRADiagnostic_TEMP": "TEMP - H3 LoRA Compatibility Test",
}
