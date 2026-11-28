"""ComfyUI node registration for MiniMax H3."""

from .h3_duration import H3SecondsToFrames
from .h3_lora import H3LoRALoader
from .h3_lora_stack import H3LoRAStackNode
from .h3_model_loader import H3ModelLoader
from .h3_model_loader_prototype import H3ModelLoader_prototype
from .h3_lora_prototype import H3LoRALoader_prototype
from .h3_sampler_prototype import H3Sampler_prototype
from .h3_extend_sampler_prototype import H3ExtendSampler_prototype
from .h3_latent_extension_prototype import H3LatentTail_prototype, H3LatentMerge_prototype
from .h3_sampler_fl2va_beta import H3SamplerFL2VABeta
from .h3_sampler_res_multistep_latent import H3SamplerResMultistepLatent
from .h3_size import H3Size
from .h3_text_encoder import H3Conditioning
from .h3_video_vae_beta import H3VideoVAEDecodeTiled
from .h3_video_vae_encode import H3LightVAEEncoderLoader
from .h3_video_vae_encode_native import H3VideoVAEEncodeNative

NODE_CLASS_MAPPINGS = {
    "H3Conditioning": H3Conditioning,
    "H3ModelLoader": H3ModelLoader,
    "H3ModelLoader_prototype": H3ModelLoader_prototype,
    "H3LoRALoader_prototype": H3LoRALoader_prototype,
    "H3Sampler_prototype": H3Sampler_prototype,
    "H3ExtendSampler_prototype": H3ExtendSampler_prototype,
    "H3LatentTail_prototype": H3LatentTail_prototype,
    "H3LatentMerge_prototype": H3LatentMerge_prototype,
    "H3SamplerResMultistepLatent": H3SamplerResMultistepLatent,
    "H3SamplerFL2VABeta": H3SamplerFL2VABeta,
    "H3LoRALoader": H3LoRALoader,
    "H3LoRAStack": H3LoRAStackNode,
    "H3VideoVAEDecodeTiled": H3VideoVAEDecodeTiled,
    "H3VideoVAEEncodeNative": H3VideoVAEEncodeNative,
    "H3LightVAEEncoderLoader": H3LightVAEEncoderLoader,
    "H3Size": H3Size,
    "H3SecondsToFrames": H3SecondsToFrames,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3Conditioning": "H3 Conditioning",
    "H3ModelLoader": "H3 Model Loader",
    "H3ModelLoader_prototype": "H3 Model Loader_prototype",
    "H3LoRALoader_prototype": "H3 LoRA Loader_prototype",
    "H3Sampler_prototype": "H3 Sampler_prototype",
    "H3ExtendSampler_prototype": "H3 Extend Sampler_prototype",
    "H3LatentTail_prototype": "H3 Latent Tail_prototype",
    "H3LatentMerge_prototype": "H3 Latent Merge_prototype",
    "H3SamplerResMultistepLatent": "H3 Sampler (BETA)",
    "H3SamplerFL2VABeta": "H3 Sampler (FL2VA Beta)",
    "H3LoRALoader": "H3 LoRA Loader",
    "H3LoRAStack": "H3 LoRA Stack",
    "H3VideoVAEDecodeTiled": "H3 VAE Decode (Tiled)",
    "H3VideoVAEEncodeNative": "Native VAE Encode - H3",
    "H3LightVAEEncoderLoader": "H3 LightVAE Encoder Loader",
    "H3Size": "MiniMax H3 Size",
    "H3SecondsToFrames": "H3 Seconds to Frames",
}
