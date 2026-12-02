"""ComfyUI nodes for the LTX-2 19B distilled beta text path."""
from __future__ import annotations
from .conditioning import build_av_conditioning
from .connectors import encode_av_contexts
from .gemma_encoder import encode_features,load_gemma
from .quant_probe import LTX2KQuantPairedProjectionProbe
from .dense_probe import LTX2DenseProjectionProbe
from .av_block import LTX2AVBlockForwardProbe
from .av_latent_probe import LTX2AVLatentBlockProbe
from .adaln_reference_probe import LTX2AdaLNReferenceProbe
from .latent_patchify_reference_probe import LTX2LatentPatchifyReferenceProbe
from .full_forward_probe import LTX2FullAVForwardProbe
from .ffn_reference_probe import LTX2AudioFFNReferenceProbe
from .ffn_adaln_reference_probe import LTX2AudioFFNAdaLNReferenceProbe
from .ffn_input_reference_probe import LTX2AudioFFNInputReferenceProbe
from .video_ffn_reference_probe import LTX2VideoFFNReferenceProbe
from .output_probe import LTX2AVFinalOutputProbe
from .sampler_probe import LTX2AVDistilledSampler
from .sampler_i2v_probe import LTX2AVDistilledImageToVideoSampler
from .duration_to_frames import LTX2DurationToFrames
from .resolution_info import LTX2ResolutionInfo

class LTX2GemmaGGUFLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "gemma_gguf":("STRING",{"default":"models/clip/gemma-3-12b-it-Q3_K_S.gguf"}),
            "connector_safetensors":("STRING",{"default":"models/clip/ltx-2-19b-embeddings_connector_distill_bf16.safetensors"}),
            "llama_wheel_path":("STRING",{"default":""}),
            "gpu_layers":("INT",{"default":15,"min":0,"max":99}),
            "context":("INT",{"default":512,"min":128,"max":8192}),
            "batch":("INT",{"default":128,"min":1,"max":2048}),
        }}
    RETURN_TYPES=("LTX2_GEMMA",)
    RETURN_NAMES=("gemma_encoder",)
    FUNCTION="load"
    CATEGORY="LTX-2 Beta/Text"
    def load(self,gemma_gguf,connector_safetensors,llama_wheel_path,gpu_layers,context,batch):
        handle=load_gemma(gemma_gguf,connector_safetensors,gpu_layers,context,batch,llama_wheel_path)
        print("[LTX-2 BETA B0] Gemma3 loaded | capture=49x3840 | "+f"aggregate={handle.aggregate_shape} | video_connector_tensors={handle.video_tensor_count} | audio_connector_tensors={handle.audio_tensor_count}")
        return (handle,)

class LTX2GemmaPromptFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "gemma_encoder":("LTX2_GEMMA",),
            "prompt":("STRING",{"multiline":True,"default":"A small red fox walks through a snowy forest."}),
            "projection_chunk_rows":("INT",{"default":64,"min":1,"max":3840}),
        }}
    RETURN_TYPES=("LTX2_TEXT_FEATURES","LTX2_ATTENTION_MASK")
    RETURN_NAMES=("projected_features","attention_mask")
    FUNCTION="encode"
    CATEGORY="LTX-2 Beta/Text"
    def encode(self,gemma_encoder,prompt,projection_chunk_rows):
        features,mask=encode_features(gemma_encoder,prompt,projection_chunk_rows)
        print("[LTX-2 BETA B0] Prompt encoded | "+f"tokens={features.shape[1]} | features={tuple(features.shape)} | dtype={features.dtype} | finite=True")
        return (features,mask)

class LTX2AVTextConnectors:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "gemma_encoder":("LTX2_GEMMA",),
            "projected_features":("LTX2_TEXT_FEATURES",),
            "attention_mask":("LTX2_ATTENTION_MASK",),
            "attention_backend":(["Auto", "PyTorch SDPA", "xFormers"],),
        }}
    RETURN_TYPES=("LTX2_VIDEO_CONTEXT","LTX2_AUDIO_CONTEXT","LTX2_ATTENTION_MASK")
    RETURN_NAMES=("video_context","audio_context","attention_mask")
    FUNCTION="apply"
    CATEGORY="LTX-2 Beta/Text"
    def apply(self,gemma_encoder,projected_features,attention_mask,attention_backend):
        video,audio,mask=encode_av_contexts(gemma_encoder,projected_features,attention_mask,attention_backend)
        print("[LTX-2 BETA B1.3] AV contexts ready | "+f"video={tuple(video.shape)} | audio={tuple(audio.shape)} | mask={tuple(mask.shape)} | dtype={video.dtype} | finite=True")
        return (video,audio,mask)

class LTX2BuildConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "video_context":("LTX2_VIDEO_CONTEXT",),
            "audio_context":("LTX2_AUDIO_CONTEXT",),
            "attention_mask":("LTX2_ATTENTION_MASK",),
        }}
    RETURN_TYPES=("CONDITIONING",)
    RETURN_NAMES=("conditioning",)
    FUNCTION="build"
    CATEGORY="LTX-2 Beta/Text"
    def build(self,video_context,audio_context,attention_mask):
        return (build_av_conditioning(video_context,audio_context,attention_mask),)

NODE_CLASS_MAPPINGS={
    "LTX2GemmaGGUFLoader":LTX2GemmaGGUFLoader,
    "LTX2GemmaPromptFeatures":LTX2GemmaPromptFeatures,
    "LTX2AVTextConnectors":LTX2AVTextConnectors,
    "LTX2BuildConditioning":LTX2BuildConditioning,
    "LTX2KQuantPairedProjectionProbe":LTX2KQuantPairedProjectionProbe,
    "LTX2DenseProjectionProbe":LTX2DenseProjectionProbe,
    "LTX2AVBlockForwardProbe":LTX2AVBlockForwardProbe,
    "LTX2AVLatentBlockProbe":LTX2AVLatentBlockProbe,
    "LTX2AdaLNReferenceProbe":LTX2AdaLNReferenceProbe,
    "LTX2LatentPatchifyReferenceProbe":LTX2LatentPatchifyReferenceProbe,
    "LTX2FullAVForwardProbe":LTX2FullAVForwardProbe,
    "LTX2AudioFFNReferenceProbe":LTX2AudioFFNReferenceProbe,
    "LTX2AudioFFNAdaLNReferenceProbe":LTX2AudioFFNAdaLNReferenceProbe,
    "LTX2AudioFFNInputReferenceProbe":LTX2AudioFFNInputReferenceProbe,
    "LTX2VideoFFNReferenceProbe":LTX2VideoFFNReferenceProbe,
    "LTX2AVFinalOutputProbe":LTX2AVFinalOutputProbe,
    "LTX2AVDistilledSampler":LTX2AVDistilledSampler,
    "LTX2AVDistilledImageToVideoSampler":LTX2AVDistilledImageToVideoSampler,
    "LTX2DurationToFrames":LTX2DurationToFrames,
    "LTX2ResolutionInfo":LTX2ResolutionInfo,
}
NODE_DISPLAY_NAME_MAPPINGS={
    "LTX2GemmaGGUFLoader":"LTX-2 Beta: Gemma GGUF Loader",
    "LTX2GemmaPromptFeatures":"LTX-2 Beta: Gemma Prompt Features",
    "LTX2AVTextConnectors":"LTX-2 Beta: AV Text Connectors",
    "LTX2BuildConditioning":"LTX-2 Beta: Build CONDITIONING",
    "LTX2KQuantPairedProjectionProbe":"LTX-2 Beta: Paired Q3_K + Q5_K Projection Test (B4.1)",
    "LTX2DenseProjectionProbe":"LTX-2 Beta: Available Dense Projection Test (B4.2.2)",
    "LTX2AVBlockForwardProbe":"LTX-2 Beta: AV Transformer Block Forward Test (B5.0)",
    "LTX2AVLatentBlockProbe":"LTX-2 Beta: Real Latent + AdaLN AV Block Test (B5.1)",
    "LTX2AdaLNReferenceProbe":"LTX-2 Beta: Timestep + AdaLN Numerical Reference (B5.2)",
    "LTX2LatentPatchifyReferenceProbe":"LTX-2 Beta: Latent Patchify + Projection Numerical Reference (B5.3)",
    "LTX2FullAVForwardProbe":"LTX-2 Beta: Full 48-Block AV Forward (B6)",
    "LTX2AudioFFNReferenceProbe":"LTX-2 Beta: Audio FFN Numerical Reference (B6.1)",
    "LTX2AudioFFNAdaLNReferenceProbe":"LTX-2 Beta: Audio FFN AdaLN + Gate Reference (B6.2)",
    "LTX2AudioFFNInputReferenceProbe":"LTX-2 Beta: Audio FFN Input + Full Reference (B6.3)",
    "LTX2VideoFFNReferenceProbe":"LTX-2 Beta: Video FFN Numerical Reference (B6.4)",
    "LTX2AVFinalOutputProbe":"LTX-2 Beta: Final AV Output + Unpatchify (B7)",
    "LTX2AVDistilledSampler":"LTX-2 Beta: Distilled AV Sampler (B8)",
    "LTX2AVDistilledImageToVideoSampler":"LTX-2 Beta: Distilled AV Sampler (B8 I2V)",
    "LTX2DurationToFrames":"LTX-2 Beta: Duration to Frames",
    "LTX2ResolutionInfo":"LTX-2 Beta: Resolution Info",
}
