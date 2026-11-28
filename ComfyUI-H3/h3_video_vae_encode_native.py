"""Native, non-tiled MiniMax H3 VAE encode node."""

class H3VideoVAEEncodeNative:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pixels": ("IMAGE",),
                "vae": ("VAE",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/VAE"
    TITLE = "Native VAE Encode - H3"

    def encode(self, vae, pixels):
        # Match ComfyUI's standard VAEEncode node exactly:
        # discard any alpha/additional channels, then use the normal VAE API.
        samples = vae.encode(pixels[:, :, :, :3])
        return ({"samples": samples},)
