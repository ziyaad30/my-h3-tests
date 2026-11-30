# WAN_EXTENDER

ComfyUI custom node for experimental latent-tail continuation with **Wan 2.2 TI2V-5B** (48-channel video latents).

## Node

**WAN EXTENDER · TI2V-5B Latent Continuation**

Inputs:
- `previous_latent`: the previous segment's denoised KSampler `LATENT` output.
- `length`: total next-segment length, including the copied context prefix. Valid range: 5–121 frames, in `4n+1` increments.
- `context_slots`: number of trailing temporal latent slots copied from the previous segment.

Outputs:
- `latent`: a new Wan 2.2 latent with the copied prefix and a `noise_mask` that protects those slots during KSampler denoising.
- `overlap_frames`: decoded frames at the start of the next segment to omit when stitching. This is `4 * (context_slots - 1) + 1`.

## Basic wiring

1. Connect the previous segment KSampler's **LATENT** output to `previous_latent`.
2. Connect this node's `latent` output to the next KSampler's `latent_image`.
3. Keep the same Wan 2.2 TI2V-5B model, VAE, text encoder and LoRAs.
4. Decode the next KSampler output and remove its first `overlap_frames` frames before stitching it to the previous segment.

The selected `length` includes the overlap. For example, `length=121` and `context_slots=2` produces a 5-frame overlap and 116 new frames.

## Important limitations

This node copies actual trailing latent slots; it does not re-encode the last decoded RGB frame. It uses ComfyUI's latent `noise_mask` path to keep the copied prefix clean while the remaining slots are sampled.

This is an **experimental continuation strategy**, not a guarantee of seamless motion. Wan 2.2 TI2V-5B's standard image-conditioning path is designed around a first-frame image latent; it does not provide a documented multi-slot continuation-conditioning interface. The copied prefix is therefore supplied as in-sequence latent context through masked sampling. Visual continuity must be tested in the user's ComfyUI setup.

The node validates the 48-channel TI2V-5B latent layout and supports up to 121 total frames per segment. It does not include or download model weights.
