import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import Generator, Tensor
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms.functional import pil_to_tensor

from classification.model import IMAGE_SIZE, NUM_CLASSES, normalize

VALIDATION_SIZE = 10_000
INK_SIZE = 20


def mnist_loaders(
    root: Path, batch_size: int, seed: int, download: bool = False
) -> tuple[DataLoader, DataLoader]:
    mnist = MNIST(root, train=True, download=download)
    dataset = TensorDataset(normalize(mnist.data.unsqueeze(1)), mnist.targets)
    train, validation = random_split(
        dataset,
        [len(dataset) - VALIDATION_SIZE, VALIDATION_SIZE],
        generator=Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=Generator().manual_seed(seed)
    )
    return train_loader, DataLoader(validation, batch_size=batch_size)


def read_digit(path: Path, dark_ink: bool = False) -> Tensor:
    with Image.open(path) as source:
        digit = ImageOps.exif_transpose(source).convert("L")
    if dark_ink:
        digit = ImageOps.invert(digit)
    bounds = digit.getbbox()
    if bounds is None:
        raise ValueError(f"No digit found in {path}")
    digit = digit.crop(bounds)
    width, height = digit.size
    scale = INK_SIZE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    digit = digit.resize(size, Image.Resampling.BICUBIC)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    canvas.paste(digit, ((IMAGE_SIZE - size[0]) // 2, (IMAGE_SIZE - size[1]) // 2))
    return normalize(pil_to_tensor(canvas))


def external_loader(manifest: Path, batch_size: int) -> tuple[DataLoader, list[str]]:
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or not {"file", "label"}.issubset(rows[0]):
        raise ValueError("The manifest must contain images and have file and label columns")
    names = [row["file"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    if len(set(names)) != len(names) or any(label not in range(NUM_CLASSES) for label in labels):
        raise ValueError("Expected unique filenames and labels between 0 and 9")
    images = torch.stack([read_digit(manifest.parent / name) for name in names])
    return DataLoader(TensorDataset(images, torch.tensor(labels)), batch_size=batch_size), names
