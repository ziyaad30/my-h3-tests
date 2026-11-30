# WAN_EXTENDER

ComfyUI custom nodes for experimental latent-tail continuation with **Wan 2.2 TI2V-5B** (48-channel video latents).

## Nodes

### WAN EXTENDER · TI2V-5B Latent Continuation

Inputs:
- `previous_latent`: the previous segment's denoised KSampler `LATENT` output.
- `length`: total next-segment length, including the copied context prefix. Valid range: 5–121 frames, in `4n+1` increments.
- `context_slots`: number of trailing temporal latent slots copied from the previous segment.

Outputs:
- `latent`: a new Wan 2.2 latent with the copied prefix and a `noise_mask` that protects those slots during KSampler denoising.
- `overlap_frames`: decoded frames at the start of the next segment to discard when stitching. This is `4 * (context_slots - 1) + 1`.

### WAN EXTENDER · Stitch Frames

Inputs:
- `previous_images`: decoded IMAGE batch from the previous segment.
- `next_images`: decoded IMAGE batch from the continuation segment.
- `overlap_frames`: connect this directly to the `overlap_frames` output of the Latent Continuation node.

Output:
- `images`: previous frames followed by the continuation frames after the leading overlap has been removed.

The node concatenates IMAGE batches along their frame/batch dimension. Both segments must have matching height, width, channel count, device, and dtype.

## Basic wiring

1. Connect the previous segment KSampler's **LATENT** output to Latent Continuation's `previous_latent`.
2. Connect Latent Continuation's `latent` output to the next KSampler's `latent_image`.
3. Keep the same Wan 2.2 TI2V-5B model, VAE, text encoder and LoRAs.
4. Decode both segments to IMAGE batches.
5. Connect the previous VAE Decode IMAGE output to Stitch Frames' `previous_images`.
6. Connect the next VAE Decode IMAGE output to Stitch Frames' `next_images`.
7. Connect Latent Continuation's `overlap_frames` output to Stitch Frames' `overlap_frames`.
8. Connect Stitch Frames' `images` output to your video creation node.

With `length=121` and `context_slots=2`, the continuation has a 5-frame prefix overlap. Stitch Frames discards those first 5 frames from the second decoded segment and appends the remaining frames to the first segment.

## Important limitations

Latent Continuation copies actual trailing latent slots; it does not re-encode the last decoded RGB frame. It uses ComfyUI's latent `noise_mask` path to keep the copied prefix clean while the remaining slots are sampled.

This is an **experimental continuation strategy**, not a guarantee of seamless motion. Wan 2.2 TI2V-5B's standard image-conditioning path is designed around a first-frame image latent; it does not provide a documented multi-slot continuation-conditioning interface. The copied prefix is therefore supplied as in-sequence latent context through masked sampling. Visual continuity must be tested in the user's ComfyUI setup.

Stitch Frames only removes the specified leading frames and concatenates the two decoded IMAGE batches. It does not perform optical-flow blending, frame interpolation, or color matching.

The nodes validate the 48-channel TI2V-5B latent layout and support up to 121 total frames per generated segment. They do not include or download model weights.
