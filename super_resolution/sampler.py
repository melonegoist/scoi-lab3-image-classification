from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler
from diffusers.pipelines.latent_diffusion.pipeline_latent_diffusion_superresolution import (
    LDMSuperResolutionPipeline,
)
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

MODEL_ID = "CompVis/ldm-super-resolution-4x-openimages"
MODEL_REVISION = "0b55ddf931a8e3a1b426b3a50ddcf325ff84f668"
LOCAL_MODEL = Path("data/ldm-super-resolution-4x-openimages")
SCALE = 4
INPUT_MULTIPLE = 32
MAX_STEPS = 999


def load_pipeline(model: str, device: torch.device) -> LDMSuperResolutionPipeline:
    import_module("safetensors.torch")
    pipeline = LDMSuperResolutionPipeline.from_pretrained(
        model,
        revision=MODEL_REVISION if model == MODEL_ID else None,
        use_safetensors=True,
        variant="fp16",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
    )
    if not isinstance(pipeline.scheduler, DDIMScheduler):
        raise ValueError("This sampler requires the CompVis x4 model with a DDIM scheduler")
    return pipeline.to(device)


def as_binary_mask(values: NDArray, image_size: tuple[int, int]) -> NDArray[np.bool_]:
    width, height = image_size
    if values.shape != (height, width):
        raise ValueError(f"Expected mask shape {(height, width)}, got {values.shape}")
    levels = set(np.unique(values).tolist())
    if not (levels <= {0, 1} or levels <= {0, 255}):
        raise ValueError("Expected a binary mask with values 0/1 or 0/255")
    return values.astype(bool)


def read_mask(path: Path, image_size: tuple[int, int]) -> NDArray[np.bool_]:
    if path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            values = np.asarray(image.convert("L"))
    return as_binary_mask(values, image_size)


def bicubic_x4(image: Image.Image) -> Image.Image:
    return image.resize((image.width * SCALE, image.height * SCALE), Image.Resampling.BICUBIC)


def pad_input(image: Image.Image, mask: NDArray[np.bool_]) -> tuple[Image.Image, NDArray[np.bool_]]:
    height, width = mask.shape
    padding = ((0, -height % INPUT_MULTIPLE), (0, -width % INPUT_MULTIPLE))
    if height % INPUT_MULTIPLE == width % INPUT_MULTIPLE == 0:
        return image, mask
    pixels = np.pad(np.asarray(image), (*padding, (0, 0)), mode="edge")
    return Image.fromarray(pixels), np.pad(mask, padding, mode="edge")


def image_tensor(image: Image.Image, device: torch.device) -> Tensor:
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(2.0 * pixels - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)


def denoise(
    pipeline: LDMSuperResolutionPipeline,
    image: Image.Image,
    mask: NDArray[np.bool_],
    steps: int,
    seed: int,
) -> Tensor:
    device = pipeline.unet.device
    condition = image_tensor(image, device)
    shape = (1, pipeline.unet.config.out_channels, image.height, image.width)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device)
    scheduler = pipeline.scheduler
    scheduler.set_timesteps(steps, device=device)
    latents = noise * scheduler.init_noise_sigma

    reference = None
    editable = torch.as_tensor(mask, device=device)[None, None]
    if not mask.all():
        baseline = image_tensor(bicubic_x4(image), device)
        reference = pipeline.vqvae.encode(baseline).latents
        if reference.shape != latents.shape:
            raise ValueError("The VQ encoder must map each input pixel to one latent position")

    for timestep in scheduler.timesteps:
        if reference is not None:
            known = scheduler.add_noise(reference, noise, timestep.reshape(1))
            latents = torch.where(editable, latents, known)
        model_input = scheduler.scale_model_input(torch.cat((latents, condition), dim=1), timestep)
        residual = pipeline.unet(model_input, timestep).sample
        latents = scheduler.step(residual, timestep, latents, eta=0.0).prev_sample

    return latents if reference is None else torch.where(editable, latents, reference)


@torch.inference_mode()
def restore(
    image: Image.Image,
    mask: NDArray,
    pipeline: LDMSuperResolutionPipeline | None = None,
    *,
    steps: int = 20,
    seed: int = 42,
) -> Image.Image:
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Expected between 1 and {MAX_STEPS} DDIM steps")
    image = image.convert("RGB")
    mask = as_binary_mask(mask, image.size)
    baseline = bicubic_x4(image)
    if not mask.any():
        return baseline
    if pipeline is None:
        raise ValueError("A loaded diffusion pipeline is required for a nonempty mask")
    padded_image, padded_mask = pad_input(image, mask)
    latents = denoise(pipeline, padded_image, padded_mask, steps, seed)
    decoded = pipeline.vqvae.decode(latents).sample
    pixels = ((decoded.clamp(-1, 1) / 2 + 0.5) * 255).round().to(torch.uint8)
    restored = pixels[0].permute(1, 2, 0).cpu().numpy()[: baseline.height, : baseline.width]
    output_mask = mask.repeat(SCALE, axis=0).repeat(SCALE, axis=1)
    return Image.fromarray(np.where(output_mask[..., None], restored, np.asarray(baseline)))
