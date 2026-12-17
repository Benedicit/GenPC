"""Zero123 score distillation for GenPC's Refining stage.

Ported from DreamGaussian's guidance/zero123_utils.py (MIT, third_party/dreamgaussian at 69a3c70): the same zero123-xl
model, classifier-free guidance and linearly annealed timestep. The components are loaded one by one from safetensors,
so code shipped with the model repository is never executed.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from huggingface_hub import snapshot_download
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

ZERO123_RESOLUTION = 256
TIMESTEP_RANGE = (0.02, 0.98)


class Zero123Guidance:
    def __init__(self, device, model_name, dreamgaussian_root, guidance_scale):
        sys.path.insert(0, str(dreamgaussian_root))
        from zero123 import CLIPCameraProjection

        model_root = snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json"])
        self.device = device
        self.dtype = torch.float16
        self.guidance_scale = guidance_scale

        self.feature_extractor = CLIPImageProcessor.from_pretrained(model_root, subfolder="feature_extractor")
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            model_root, subfolder="image_encoder", torch_dtype=self.dtype, use_safetensors=True)
        self.camera_projection = CLIPCameraProjection.from_pretrained(
            model_root, subfolder="clip_camera_projection", torch_dtype=self.dtype, use_safetensors=True)
        self.vae = AutoencoderKL.from_pretrained(model_root, subfolder="vae", torch_dtype=self.dtype, use_safetensors=True)
        self.unet = UNet2DConditionModel.from_pretrained(
            model_root, subfolder="unet", torch_dtype=self.dtype, use_safetensors=True)
        for module in [self.image_encoder, self.camera_projection, self.vae, self.unet]:
            module.to(device).eval().requires_grad_(False)

        self.scheduler = DDIMScheduler.from_pretrained(model_root, subfolder="scheduler")
        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.min_step = int(self.num_train_timesteps * TIMESTEP_RANGE[0])
        self.max_step = int(self.num_train_timesteps * TIMESTEP_RANGE[1])
        self.alphas = self.scheduler.alphas_cumprod.to(device)

    def encode(self, images):
        posterior = self.vae.encode(2 * images.to(self.dtype) - 1).latent_dist
        return posterior.sample() * self.vae.config.scaling_factor

    @torch.no_grad()
    def set_reference(self, image):
        """The conditioning view: a (1, 3, H, W) image in [0, 1] on a white background."""
        image = F.interpolate(image, (ZERO123_RESOLUTION, ZERO123_RESOLUTION), mode="bilinear", align_corners=False)
        clip_input = self.feature_extractor(images=[TF.to_pil_image(image[0])], return_tensors="pt").pixel_values
        self.clip_embedding = self.image_encoder(clip_input.to(self.device, self.dtype)).image_embeds
        self.reference_latents = self.encode(image) / self.vae.config.scaling_factor

    def camera_embedding(self, polar_offsets, azimuth_offsets):
        polar = np.deg2rad(polar_offsets)
        azimuth = np.deg2rad(azimuth_offsets)
        embedding = np.stack([polar, np.sin(azimuth), np.cos(azimuth), np.zeros_like(polar)], axis=-1)
        return torch.from_numpy(embedding).unsqueeze(1).to(self.device, self.dtype)

    def sds_loss(self, images, polar_offsets, azimuth_offsets, step_ratio):
        """Views (B, 3, H, W) in [0, 1] at the given offsets from the reference (degrees; positive polar is lower)."""
        batch_size = images.shape[0]
        images = F.interpolate(images, (ZERO123_RESOLUTION, ZERO123_RESOLUTION), mode="bilinear", align_corners=False)
        latents = self.encode(images)

        timestep = np.round((1 - step_ratio) * self.num_train_timesteps).clip(self.min_step, self.max_step)
        timesteps = torch.full((batch_size,), timestep, dtype=torch.long, device=self.device)
        weights = (1 - self.alphas[timesteps]).view(batch_size, 1, 1, 1)

        with torch.no_grad():
            noise = torch.randn_like(latents)
            noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
            camera = self.camera_embedding(polar_offsets, azimuth_offsets)
            conditioning = torch.cat([self.clip_embedding.repeat(batch_size, 1, 1), camera], dim=-1)
            conditioning = self.camera_projection(conditioning)
            conditioning = torch.cat([conditioning, torch.zeros_like(conditioning)])
            reference = self.reference_latents.repeat(batch_size, 1, 1, 1)
            reference = torch.cat([reference, torch.zeros_like(reference)])
            unet_input = torch.cat([torch.cat([noisy_latents] * 2), reference], dim=1)
            noise_prediction = self.unet(
                unet_input, torch.cat([timesteps] * 2).to(self.dtype), encoder_hidden_states=conditioning).sample

        conditional, unconditional = noise_prediction.chunk(2)
        noise_prediction = unconditional + self.guidance_scale * (conditional - unconditional)
        gradient = torch.nan_to_num(weights * (noise_prediction - noise))
        target = (latents - gradient).detach()
        return 0.5 * F.mse_loss(latents.float(), target.float(), reduction="sum")
