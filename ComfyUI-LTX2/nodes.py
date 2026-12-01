"""ComfyUI node registration for the LTX-2 diagnostics."""
from .base import LTX2GGUFInspect
from .gemma_diagnostics import LTX2GemmaGGUFTest, LTX2GemmaLayer24CaptureTest
from .av_block_manifest import LTX2AVBlockTensorManifest
from .structure_diagnostics import (
    LTX2StructureInspect,
    LTX2TensorInventory,
    LTX2ArchitectureAudit,
    LTX2ReferenceArchitecture,
    LTX2ReferenceOpsAudit,
    LTX2CheckpointParameterAudit,
)
from .payload_diagnostics import (
    LTX2TensorPayloadProbe,
    LTX2TensorPayloadSweep,
    LTX2KQuantDequantProbe,
    LTX2KQuantReferenceCompare,
    LTX2KQuantFullTensorCompare,
    LTX2KQuantStreamingMatVec,
    LTX2KQuantCUDAMatVec,
    LTX2TritonCUDACapability,
)
from .quant_linear import (
    LTX2KQuantLinearIntegrationCheck,
    LTX2RealQProjectionNormCheck,
    LTX2RealQKRoPECheck,
    LTX2RealQKRoPEReciprocalReferenceCheck,
)
from .attention_diagnostics import (
    LTX2RealVideoSelfAttentionCheck,
    LTX2RealVideoTextCrossAttentionCheck,
)
from .video_ffn_diagnostics import LTX2RealVideoFFNCheck
from .video_ffn_adaln_diagnostics import LTX2RealVideoFFNAdalnCheck
from .video_adaln_timestep_diagnostics import LTX2RealVideoAdalnTimestepCheck
from .video_self_attn_adaln_diagnostics import LTX2RealVideoSelfAttentionAdalnCheck
from .video_self_attn_complete_diagnostics import LTX2RealVideoSelfAttentionCompleteCheck
from .video_ffn_complete_diagnostics import LTX2RealVideoFFNCompleteCheck
from .video_block_path_diagnostics import LTX2IntegratedVideoBlockPathCheck
from .video_block_sequence_diagnostics import LTX2IntegratedVideoBlockSequenceCheck
from .explicit_grid_video_block_sequence_diagnostics import LTX2ExplicitGridVideoBlockSequenceCheck
from .explicit_grid_video_block_long_sequence_diagnostics import LTX2ExplicitGridVideoBlockLongSequenceCheck
from .video_self_attention_sequence_isolation import LTX2VideoSelfAttentionSequenceIsolation
from .video_rope_precision_diagnostics import LTX2VideoRoPEPrecisionCheck
from .video_rope_coefficient_diagnostics import LTX2VideoRoPECoefficientCheck
from .video_rope_angle_arithmetic_diagnostics import LTX2VideoRoPEAngleArithmeticCheck
from .video_rope_angle_cast_diagnostics import LTX2VideoRoPEAngleCastCheck
from .video_rope_fp64_stage_diagnostics import LTX2VideoRoPEFP64StageCheck
from .video_rope_scalar_semantics_diagnostics import LTX2VideoROPEScalarSemanticsCheck
from .video_rope_reciprocal_semantics_diagnostics import LTX2VideoROPEReciprocalSemanticsCheck
from .video_patchifier_position_diagnostics import LTX2VideoPatchifierPositionCheck
from .explicit_patch_grid_qk_rope_diagnostics import LTX2ExplicitPatchGridQKRoPECheck
from .triton_kquant import (
    LTX2FusedKQuantTritonMatVec,
    LTX2FusedKQuantTritonBatchedLinear,
    LTX2FusedKQuantTritonTokenSweep,
    LTX2FusedKQuantTritonTiledLinear,
    LTX2FusedKQuantTritonBenchmark,
)

NODE_CLASS_MAPPINGS = {
    "LTX2GemmaGGUFTest": LTX2GemmaGGUFTest,
    "LTX2GemmaLayer24CaptureTest": LTX2GemmaLayer24CaptureTest,
    "LTX2GGUFInspect": LTX2GGUFInspect,
    "LTX2AVBlockTensorManifest": LTX2AVBlockTensorManifest,
    "LTX2StructureInspect": LTX2StructureInspect,
    "LTX2TensorInventory": LTX2TensorInventory,
    "LTX2ArchitectureAudit": LTX2ArchitectureAudit,
    "LTX2ReferenceArchitecture": LTX2ReferenceArchitecture,
    "LTX2ReferenceOpsAudit": LTX2ReferenceOpsAudit,
    "LTX2CheckpointParameterAudit": LTX2CheckpointParameterAudit,
    "LTX2TensorPayloadProbe": LTX2TensorPayloadProbe,
    "LTX2TensorPayloadSweep": LTX2TensorPayloadSweep,
    "LTX2KQuantDequantProbe": LTX2KQuantDequantProbe,
    "LTX2KQuantReferenceCompare": LTX2KQuantReferenceCompare,
    "LTX2KQuantFullTensorCompare": LTX2KQuantFullTensorCompare,
    "LTX2KQuantStreamingMatVec": LTX2KQuantStreamingMatVec,
    "LTX2KQuantCUDAMatVec": LTX2KQuantCUDAMatVec,
    "LTX2TritonCUDACapability": LTX2TritonCUDACapability,
    "LTX2FusedKQuantTritonMatVec": LTX2FusedKQuantTritonMatVec,
    "LTX2FusedKQuantTritonBatchedLinear": LTX2FusedKQuantTritonBatchedLinear,
    "LTX2FusedKQuantTritonTokenSweep": LTX2FusedKQuantTritonTokenSweep,
    "LTX2FusedKQuantTritonTiledLinear": LTX2FusedKQuantTritonTiledLinear,
    "LTX2FusedKQuantTritonBenchmark": LTX2FusedKQuantTritonBenchmark,
    "LTX2KQuantLinearIntegrationCheck": LTX2KQuantLinearIntegrationCheck,
    "LTX2RealQProjectionNormCheck": LTX2RealQProjectionNormCheck,
    "LTX2RealQKRoPECheck": LTX2RealQKRoPECheck,
    "LTX2RealQKRoPEReciprocalReferenceCheck": LTX2RealQKRoPEReciprocalReferenceCheck,
    "LTX2RealVideoSelfAttentionCheck": LTX2RealVideoSelfAttentionCheck,
    "LTX2RealVideoTextCrossAttentionCheck": LTX2RealVideoTextCrossAttentionCheck,
    "LTX2RealVideoFFNCheck": LTX2RealVideoFFNCheck,
    "LTX2RealVideoFFNAdalnCheck": LTX2RealVideoFFNAdalnCheck,
    "LTX2RealVideoAdalnTimestepCheck": LTX2RealVideoAdalnTimestepCheck,
    "LTX2RealVideoSelfAttentionAdalnCheck": LTX2RealVideoSelfAttentionAdalnCheck,
    "LTX2RealVideoSelfAttentionCompleteCheck": LTX2RealVideoSelfAttentionCompleteCheck,
    "LTX2RealVideoFFNCompleteCheck": LTX2RealVideoFFNCompleteCheck,
    "LTX2IntegratedVideoBlockPathCheck": LTX2IntegratedVideoBlockPathCheck,
    "LTX2IntegratedVideoBlockSequenceCheck": LTX2IntegratedVideoBlockSequenceCheck,
    "LTX2VideoSelfAttentionSequenceIsolation": LTX2VideoSelfAttentionSequenceIsolation,
    "LTX2VideoRoPEPrecisionCheck": LTX2VideoRoPEPrecisionCheck,
    "LTX2VideoRoPECoefficientCheck": LTX2VideoRoPECoefficientCheck,
    "LTX2VideoRoPEAngleArithmeticCheck": LTX2VideoRoPEAngleArithmeticCheck,
    "LTX2VideoRoPEAngleCastCheck": LTX2VideoRoPEAngleCastCheck,
    "LTX2VideoRoPEFP64StageCheck": LTX2VideoRoPEFP64StageCheck,
    "LTX2VideoROPEScalarSemanticsCheck": LTX2VideoROPEScalarSemanticsCheck,
    "LTX2VideoROPEReciprocalSemanticsCheck": LTX2VideoROPEReciprocalSemanticsCheck,
    "LTX2VideoPatchifierPositionCheck": LTX2VideoPatchifierPositionCheck,
    "LTX2ExplicitPatchGridQKRoPECheck": LTX2ExplicitPatchGridQKRoPECheck,
    "LTX2ExplicitGridVideoBlockLongSequenceCheck": LTX2ExplicitGridVideoBlockLongSequenceCheck,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2GemmaGGUFTest": "LTX-2 Gemma GGUF Smoke Test (Test 050)",
    "LTX2GemmaLayer24CaptureTest": "LTX-2 Gemma Layer-24 Capture (Test 051)",
    "LTX2GGUFInspect": "LTX-2 GGUF Inspect (Test 001)",
    "LTX2AVBlockTensorManifest": "LTX-2 AV Block Tensor Manifest (Test 049)",
    "LTX2StructureInspect": "LTX-2 Structure Inspect (Test 002)",
    "LTX2TensorInventory": "LTX-2 Tensor Inventory (Test 003)",
    "LTX2ArchitectureAudit": "LTX-2 Architecture Audit (Test 004)",
    "LTX2ReferenceArchitecture": "LTX-2 Reference Architecture (Test 005)",
    "LTX2ReferenceOpsAudit": "LTX-2 Reference Operations Audit (Test 006)",
    "LTX2CheckpointParameterAudit": "LTX-2 Checkpoint Parameter Audit (Test 007)",
    "LTX2TensorPayloadProbe": "LTX-2 Tensor Payload Probe (Test 008)",
    "LTX2TensorPayloadSweep": "LTX-2 Tensor Payload Sweep (Test 009)",
    "LTX2KQuantDequantProbe": "LTX-2 K-Quant Dequant Probe (Test 010)",
    "LTX2KQuantReferenceCompare": "LTX-2 K-Quant Reference Compare (Test 011)",
    "LTX2KQuantFullTensorCompare": "LTX-2 K-Quant Full-Tensor Compare (Test 012)",
    "LTX2KQuantStreamingMatVec": "LTX-2 K-Quant Streaming MatVec (Test 013)",
    "LTX2KQuantCUDAMatVec": "LTX-2 K-Quant CUDA MatVec (Test 014)",
    "LTX2TritonCUDACapability": "LTX-2 Triton CUDA Capability (Test 015)",
    "LTX2FusedKQuantTritonMatVec": "LTX-2 Fused K-Quant Triton MatVec (Test 016)",
    "LTX2FusedKQuantTritonBatchedLinear": "LTX-2 Fused K-Quant Triton Batched Linear (Test 017)",
    "LTX2FusedKQuantTritonTokenSweep": "LTX-2 Fused K-Quant Triton Token Sweep (Test 018)",
    "LTX2FusedKQuantTritonTiledLinear": "LTX-2 Tiled K-Quant Triton Linear (Test 019)",
    "LTX2FusedKQuantTritonBenchmark": "LTX-2 K-Quant Triton Kernel Benchmark (Test 020)",
    "LTX2KQuantLinearIntegrationCheck": "LTX-2 Reusable K-Quant Linear Check (Test 021)",
    "LTX2RealQProjectionNormCheck": "LTX-2 Real Q Projection + RMSNorm Check (Test 022)",
    "LTX2RealQKRoPECheck": "LTX-2 Real Q/K + RMSNorm + RoPE Check (Test 023)",
    "LTX2RealQKRoPEReciprocalReferenceCheck": "LTX-2 Real Q/K + CUDA-Matched RoPE Reference (Test 042)",
    "LTX2RealVideoSelfAttentionCheck": "LTX-2 Real Video Self-Attention Check (Test 024)",
    "LTX2RealVideoTextCrossAttentionCheck": "LTX-2 Real Video Text Cross-Attention Check (Test 025)",
    "LTX2RealVideoFFNCheck": "LTX-2 Real Video FFN Check (Test 026)",
    "LTX2RealVideoFFNAdalnCheck": "LTX-2 Real Video FFN AdaLN + Gated Residual Check (Test 027)",
    "LTX2RealVideoAdalnTimestepCheck": "LTX-2 Real Video AdaLN Timestep Check (Test 028)",
    "LTX2RealVideoSelfAttentionAdalnCheck": "LTX-2 Real Video Self-Attention AdaLN Check (Test 029)",
    "LTX2RealVideoSelfAttentionCompleteCheck": "LTX-2 Integrated Video Self-Attention Residual Check (Test 030)",
    "LTX2RealVideoFFNCompleteCheck": "LTX-2 Integrated Video FFN Residual Check (Test 031)",
    "LTX2IntegratedVideoBlockPathCheck": "LTX-2 Integrated Video Transformer Block Path Check (Test 032)",
    "LTX2IntegratedVideoBlockSequenceCheck": "LTX-2 Integrated Video Transformer Block Sequence Check (Test 033)",
    "LTX2VideoSelfAttentionSequenceIsolation": "LTX-2 Video Self-Attention Sequence Isolation (Test 034)",
    "LTX2VideoRoPEPrecisionCheck": "LTX-2 Video RoPE Precision Check (Test 035)",
    "LTX2VideoRoPECoefficientCheck": "LTX-2 Video RoPE Coefficient Check (Test 036)",
    "LTX2VideoRoPEAngleArithmeticCheck": "LTX-2 Video RoPE Angle Arithmetic Check (Test 037)",
    "LTX2VideoRoPEAngleCastCheck": "LTX-2 Video RoPE Angle Cast Check (Test 038)",
    "LTX2VideoRoPEFP64StageCheck": "LTX-2 Video RoPE FP64 Stage Check (Test 039)",
    "LTX2VideoROPEScalarSemanticsCheck": "LTX-2 Video RoPE Scalar Semantics Check (Test 040)",
    "LTX2VideoROPEReciprocalSemanticsCheck": "LTX-2 Video RoPE Reciprocal Semantics Check (Test 041)",
    "LTX2VideoPatchifierPositionCheck": "LTX-2 Actual Latent Patchifier Positions (Test 043)",
    "LTX2ExplicitPatchGridQKRoPECheck": "LTX-2 Explicit Patch Grid + Real Q/K RoPE (Test 044)",
    "LTX2ExplicitGridVideoBlockLongSequenceCheck": "LTX-2 Explicit Grid Integrated Video Block Long-Sequence Sweep (Test 046)",
}
