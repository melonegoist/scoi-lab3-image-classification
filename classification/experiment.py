import csv
import json
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import Tensor, nn
from torch.utils.data import DataLoader

from classification.model import NUM_CLASSES, DigitCNN


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> None:
    model.train()
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[dict, Tensor, Tensor, Tensor]:
    model.eval()
    loss_sum = 0.0
    batches = []
    for images, labels in loader:
        logits = model(images.to(device))
        loss_sum += criterion(logits, labels.to(device)).item() * labels.numel()
        probabilities = logits.softmax(dim=1).cpu()
        confidence, predictions = probabilities.max(dim=1)
        batches.append((labels, predictions, confidence))
    actual, predicted, confidence = (torch.cat(values) for values in zip(*batches, strict=True))
    confusion = torch.bincount(actual * NUM_CLASSES + predicted, minlength=NUM_CLASSES**2).reshape(
        NUM_CLASSES, NUM_CLASSES
    )
    true_positives = confusion.diag()
    denominator = confusion.sum(dim=0) + confusion.sum(dim=1)
    metrics = {
        "samples": actual.numel(),
        "correct": int(true_positives.sum()),
        "loss": loss_sum / actual.numel(),
        "accuracy": true_positives.sum().item() / actual.numel(),
        "macro_f1": (2 * true_positives / denominator.clamp_min(1)).mean().item(),
        "confusion_matrix": confusion.tolist(),
    }
    return metrics, actual, predicted, confidence


def load_model(checkpoint: Path, device: torch.device) -> DigitCNN:
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_curves(path: Path, history: list[dict], best_epoch: int) -> None:
    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    epochs = [row["epoch"] for row in history]
    for axis, key, title in zip(
        figure.subplots(1, 2), ("loss", "accuracy"), ("Cross-entropy", "Accuracy"), strict=True
    ):
        for split in ("train", "validation"):
            axis.plot(epochs, [row[split][key] for row in history], marker="o", label=split.title())
        axis.axvline(best_epoch, color="0.5", linestyle="--", label="Selected checkpoint")
        axis.set(xlabel="Epoch", ylabel=title, xticks=epochs)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(path, dpi=150)


def save_external(
    output: Path,
    names: list[str],
    metrics: dict,
    actual: Tensor,
    predicted: Tensor,
    confidence: Tensor,
) -> None:
    write_json(output / "test-metrics.json", metrics)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "label", "prediction", "confidence"])
        writer.writerows(
            zip(names, actual.tolist(), predicted.tolist(), confidence.tolist(), strict=True)
        )

    figure = Figure(figsize=(6, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    matrix = metrics["confusion_matrix"]
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    for label, row in enumerate(matrix):
        for prediction, count in enumerate(row):
            if count:
                color = "white" if count > heatmap.get_clim()[1] / 2 else "black"
                axis.text(prediction, label, str(count), ha="center", va="center", color=color)
    axis.set(
        xlabel="Predicted digit",
        ylabel="Label",
        xticks=range(NUM_CLASSES),
        yticks=range(NUM_CLASSES),
    )
    figure.colorbar(heatmap, ax=axis, label="Images")
    figure.savefig(output / "test-confusion.png", dpi=150)
