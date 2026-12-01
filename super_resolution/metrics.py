import hashlib
import math
from pathlib import Path

import lpips
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from piq.feature_extractors.clip import build_model
from torch import Tensor
from torchvision.transforms.functional import pil_to_tensor

CLIP_HASH = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_HASH}/RN50.pt"
TOKENS_URL = "https://github.com/photosynthesis-team/piq/releases/download/v0.7.1/clipiqa_tokens.pt"
TOKENS_HASH = "d5580bd2bf254546b4b11ce82aea51cd0556203c7822bd237057ce933bf7e07d"


def cached_file(directory: Path, url: str, expected_hash: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / url.rsplit("/", 1)[-1]
    if not path.is_file():
        torch.hub.download_url_to_file(url, str(path), hash_prefix=expected_hash)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def data_tensor(image: Image.Image, device: torch.device) -> Tensor:
    return pil_to_tensor(image.convert("RGB")).unsqueeze(0).to(device, dtype=torch.float32) / 255


def psnr(squared_error: Tensor) -> float:
    mse = squared_error.mean().item()
    return -10 * math.log10(mse) if mse else math.inf


class QualityMetrics:
    @torch.inference_mode()
    def __init__(self, weights: Path, device: torch.device) -> None:
        torch.hub.set_dir(str(weights))
        self.device = device
        self.lpips = lpips.LPIPS(net="squeeze", verbose=False).to(device).eval()
        clip_path = cached_file(weights, CLIP_URL, CLIP_HASH)
        tokens_path = cached_file(weights, TOKENS_URL, TOKENS_HASH)
        scripted = torch.jit.load(str(clip_path), map_location="cpu")
        self.clip = build_model(scripted.state_dict()).float().to(device).eval()
        tokens = torch.load(tokens_path, map_location=device, weights_only=True)
        self.anchors = torch.nn.functional.normalize(self.clip.encode_text(tokens).float())
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)

    @torch.inference_mode()
    def evaluate(
        self, image: Image.Image, reference: Image.Image, roi: NDArray[np.bool_]
    ) -> dict[str, float]:
        actual = data_tensor(image, self.device)
        expected = data_tensor(reference, self.device)
        squared_error = (actual - expected).square()
        region = torch.as_tensor(roi, device=self.device)
        normalized = (actual - self.clip_mean[None, :, None, None]) / self.clip_std[
            None, :, None, None
        ]
        features = self.clip.encode_image(normalized, pos_embedding=False).float()
        features = torch.nn.functional.normalize(features)
        logits = self.clip.logit_scale.exp() * (features @ self.anchors.t())
        return {
            "psnr_db": psnr(squared_error),
            "roi_psnr_db": psnr(squared_error[:, :, region]),
            "lpips": self.lpips(actual, expected, normalize=True).item(),
            "clip_iqa": logits.softmax(dim=-1)[0, 0].item(),
        }
