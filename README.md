# WAN_EXTENDER

ComfyUI custom nodes for experimental latent-tail continuation with **Wan 2.2 TI2V-5B** (48-channel video latents).

## Nodes

### WAN EXTENDER · TI2V-5B Latent Continuation

Inputs:
- `previous_latent`: the previous segment's denoised KSampler `LATENT` output. This input is copied from, never trimmed or modified.
- `length`: total next-segment length, including the copied context prefix. Valid range: 5–121 frames, in `4n+1` increments.
- `context_slots`: number of trailing temporal latent slots copied from the previous segment.

Outputs:
- `latent`: a new Wan 2.2 latent with the copied prefix and a `noise_mask` that protects those slots during KSampler denoising.
- `overlap_frames`: decoded frames at the start of the continuation to discard if stitching decoded images directly. This is `4 * (context_slots - 1) + 1`.

### WAN EXTENDER · Trim Continuation Latent

Place this node **after the continuation KSampler** and before latent concatenation.

Inputs:
- `latent`: the continuation KSampler's output latent (not `previous_latent`).
- `trim_start_frames`: number of video frames to remove from the beginning. It defaults to 12 and must be a multiple of 4 because Wan's temporal latent compression advances in four-frame groups.

Output:
- `latent`: the sampled continuation with its leading latent slots removed. For `trim_start_frames=12`, the first three temporal latent slots are removed, so the retained latent begins at the frame-13 boundary. The source `previous_latent` used to create the continuation remains untouched.

### WAN EXTENDER · Stitch Frames

Inputs:
- `previous_images`: decoded IMAGE batch from the previous segment.
- `next_images`: decoded IMAGE batch from the continuation segment.
- `overlap_frames`: number of leading decoded frames to discard from the next segment.

Output:
- `images`: previous frames followed by the continuation frames after the leading overlap has been removed.

This node concatenates IMAGE batches along their frame/batch dimension. Both segments must have matching height, width, channel count, device, and dtype.

## Basic latent workflow

1. Connect the previous segment KSampler's **LATENT** output to Latent Continuation's `previous_latent`.
2. Connect Latent Continuation's `latent` output to the continuation KSampler's `latent_image`.
3. Keep the full continuation KSampler output; do not trim the source `previous_latent`.
4. Connect the continuation KSampler's **LATENT** output to **Trim Continuation Latent**.
5. Set `trim_start_frames=12` (or another multiple of 4).
6. Connect Trim Continuation Latent's output to the continuation input of `LatentConcat`; connect the original previous segment latent to the other input.
7. Decode the concatenated latent and create the video.

For decoded-image stitching instead, decode both segments and use Stitch Frames with the `overlap_frames` output from Latent Continuation.

## Important limitations

Latent Continuation copies actual trailing latent slots; it does not re-encode the last decoded RGB frame. It uses ComfyUI's latent `noise_mask` path to keep the copied prefix clean while the remaining slots are sampled.

This is an experimental continuation strategy, not a guarantee of seamless motion. Wan 2.2 TI2V-5B's standard image-conditioning path is designed around a first-frame image latent; it does not provide a documented multi-slot continuation-conditioning interface. Visual continuity must be tested in the user's ComfyUI setup.

The trim node crops the sampled continuation output only. It does not modify the previous segment or the latent supplied to the continuation sampler.
