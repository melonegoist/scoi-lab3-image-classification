import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from super_resolution.sampler import LOCAL_MODEL, MAX_STEPS, MODEL_ID, load_pipeline, read_mask
from super_resolution.sampler import restore as restore_image


def run_restore(args: argparse.Namespace) -> None:
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    mask = read_mask(args.mask, image.size)
    pipeline = load_pipeline(args.model, torch.device(args.device)) if mask.any() else None
    result = restore_image(image, mask, pipeline, steps=args.steps, seed=args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.save(args.output, format="PNG")
    print(f"Saved {result.width}×{result.height} to {args.output}")


def run_benchmark(args: argparse.Namespace) -> None:
    from super_resolution.benchmark import benchmark

    pipeline = load_pipeline(args.model, torch.device(args.device))
    benchmark(
        args.references, args.output, pipeline, args.weights, steps=args.steps, seed=args.seed
    )
    print(f"Saved experiment to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Masked CompVis diffusion super-resolution")
    common = argparse.ArgumentParser(add_help=False)
    local_weights = LOCAL_MODEL / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    common.add_argument(
        "--model", default=str(LOCAL_MODEL) if local_weights.is_file() else MODEL_ID
    )
    common.add_argument("--steps", type=int, default=20)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    common.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)

    single = commands.add_parser("restore", parents=[common], help="Restore one masked RGB image")
    single.add_argument("image", type=Path)
    single.add_argument("mask", type=Path, help="Binary PNG or NPY at the input image resolution")
    single.add_argument("output", type=Path, help="Output PNG")
    single.set_defaults(run=run_restore)

    experiment = commands.add_parser("benchmark", parents=[common], help="Test three mask types")
    experiment.add_argument("--references", type=Path, default=Path("datasets/sr"))
    experiment.add_argument("--output", type=Path, default=Path("runs/super-resolution"))
    experiment.add_argument("--weights", type=Path, default=Path("data/quality-weights"))
    experiment.set_defaults(run=run_benchmark)

    args = parser.parse_args()
    if not 1 <= args.steps <= MAX_STEPS:
        parser.error(f"--steps must be between 1 and {MAX_STEPS}")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
