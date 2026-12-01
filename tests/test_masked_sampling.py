import unittest
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import DDIMScheduler
from PIL import Image
from torch import Tensor
from torch.nn.functional import avg_pool2d

from super_resolution.sampler import SCALE, denoise


class RecordingUNet:
    device = torch.device("cpu")
    config = SimpleNamespace(out_channels=3)

    def __init__(self) -> None:
        self.inputs: list[tuple[int, Tensor]] = []

    def __call__(self, tensor: Tensor, timestep: Tensor) -> SimpleNamespace:
        latents = tensor[:, :3]
        self.inputs.append((timestep.item(), latents.clone()))
        return SimpleNamespace(sample=torch.zeros_like(latents))


class AveragingEncoder:
    def encode(self, image: Tensor) -> SimpleNamespace:
        self.reference = avg_pool2d(image, SCALE)
        return SimpleNamespace(latents=self.reference)


class MaskedSamplingTest(unittest.TestCase):
    def test_protected_latents_are_reinserted_at_every_ddim_step(self) -> None:
        image = Image.new("RGB", (8, 8), (40, 100, 170))
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        protected = ~torch.from_numpy(mask)
        scheduler = DDIMScheduler(clip_sample=False)
        unet = RecordingUNet()
        encoder = AveragingEncoder()
        pipeline = SimpleNamespace(unet=unet, vqvae=encoder, scheduler=scheduler)

        steps, seed = 4, 42
        final = denoise(pipeline, image, mask, steps, seed)
        reference = encoder.reference
        noise = torch.randn(reference.shape, generator=torch.Generator().manual_seed(seed))

        self.assertEqual(len(unet.inputs), steps)
        for timestep, latents in unet.inputs:
            known = scheduler.add_noise(reference, noise, torch.tensor([timestep]))
            torch.testing.assert_close(
                latents[:, :, protected], known[:, :, protected], rtol=0, atol=0
            )
            self.assertFalse(torch.equal(latents[:, :, ~protected], known[:, :, ~protected]))
        torch.testing.assert_close(
            final[:, :, protected], reference[:, :, protected], rtol=0, atol=0
        )
