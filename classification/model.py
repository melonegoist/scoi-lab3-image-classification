import torch
from torch import Tensor, nn

NUM_CLASSES = 10
IMAGE_SIZE = 28


class DigitCNN(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(64, NUM_CLASSES),
        )


def normalize(pixels: Tensor) -> Tensor:
    return (pixels.to(torch.float32).div(255) - 0.1307) / 0.3081
