import argparse
import json
from pathlib import Path

import torch
from torch import nn

from classification.data import external_loader, mnist_loaders, read_digit
from classification.experiment import (
    evaluate,
    load_model,
    save_curves,
    save_external,
    train_epoch,
    write_json,
)
from classification.model import DigitCNN


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_loader, validation_loader = mnist_loaders(
        args.data, args.batch_size, args.seed, args.download
    )
    train_eval_loader = torch.utils.data.DataLoader(
        train_loader.dataset, batch_size=args.batch_size
    )
    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)

    history = []
    best_score = (-1.0, float("-inf"))
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train_loader, optimizer, criterion, device)
        training_metrics, *_ = evaluate(model, train_eval_loader, criterion, device)
        validation_metrics, *_ = evaluate(model, validation_loader, criterion, device)
        score = (validation_metrics["accuracy"], -validation_metrics["loss"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), args.output / "model.pt")
        history.append(
            {"epoch": epoch, "train": training_metrics, "validation": validation_metrics}
        )
        print(
            f"Epoch {epoch:2d} | train {training_metrics['accuracy']:.2%}"
            f" (loss {training_metrics['loss']:.4f}) | validation"
            f" {validation_metrics['accuracy']:.2%} (loss {validation_metrics['loss']:.4f})",
            flush=True,
        )

    write_json(
        args.output / "training.json",
        {
            "seed": args.seed,
            "device": args.device,
            "threads": args.threads,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "history": history,
        },
    )
    save_curves(args.output / "learning-curves.png", history, best_epoch)
    print(f"Selected epoch {best_epoch}: {args.output / 'model.pt'}")


def test(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    loader, names = external_loader(args.manifest, args.batch_size)
    model = load_model(args.checkpoint, device)
    metrics, *predictions = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    args.output.mkdir(parents=True, exist_ok=True)
    save_external(args.output, names, metrics, *predictions)
    print(
        f"External test: {metrics['correct']}/{metrics['samples']}, "
        f"accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.4f}"
    )


@torch.inference_mode()
def predict(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    image = read_digit(args.image, args.dark_ink).unsqueeze(0).to(device)
    confidence, digit = model(image).softmax(dim=1).max(dim=1)
    print(json.dumps({"digit": digit.item(), "confidence": confidence.item()}))


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Handwritten digit classification")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    common.add_argument("--threads", type=positive_int, default=4)
    subcommands = parser.add_subparsers(dest="command", required=True)

    train_parser = subcommands.add_parser("train", parents=[common], help="Train on MNIST")
    train_parser.add_argument("--data", type=Path, default=Path("data"))
    train_parser.add_argument("--download", action="store_true")
    train_parser.add_argument("--output", type=Path, default=Path("runs/classification"))
    train_parser.add_argument("--epochs", type=positive_int, default=10)
    train_parser.add_argument("--batch-size", type=positive_int, default=128)
    train_parser.add_argument("--learning-rate", type=positive_float, default=0.001)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(run=train)

    checkpoint = Path("runs/classification/model.pt")
    test_parser = subcommands.add_parser("test", parents=[common], help="Score an external dataset")
    test_parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    test_parser.add_argument(
        "--manifest", type=Path, default=Path("datasets/optdigits60/labels.csv")
    )
    test_parser.add_argument("--batch-size", type=positive_int, default=128)
    test_parser.add_argument("--output", type=Path, default=Path("runs/classification"))
    test_parser.set_defaults(run=test)

    predict_parser = subcommands.add_parser("predict", parents=[common], help="Classify one image")
    predict_parser.add_argument("image", type=Path)
    predict_parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    predict_parser.add_argument("--dark-ink", action="store_true")
    predict_parser.set_defaults(run=predict)

    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
