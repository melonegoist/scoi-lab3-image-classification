import csv
import json
from io import BytesIO
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from diffusers.pipelines.latent_diffusion.pipeline_latent_diffusion_superresolution import (
    LDMSuperResolutionPipeline,
)
from PIL import Image, ImageDraw, ImageFilter

from super_resolution.metrics import QualityMetrics
from super_resolution.sampler import SCALE, bicubic_x4, restore

DEGRADATIONS = ("bicubic", "blur_noise", "jpeg")
MODES = ("zero", "mixed", "one")
METRICS = ("psnr_db", "roi_psnr_db", "lpips", "clip_iqa")


def degrade(reference: Image.Image, degradation: str, seed: int) -> Image.Image:
    size = (reference.width // SCALE, reference.height // SCALE)
    if degradation == "blur_noise":
        blurred = reference.filter(ImageFilter.GaussianBlur(radius=2.0))
        reduced = blurred.resize(size, Image.Resampling.BICUBIC)
        noise = np.random.default_rng(seed).normal(0, 5, (size[1], size[0], 3))
        return Image.fromarray(
            np.rint(np.clip(np.asarray(reduced) + noise, 0, 255)).astype("uint8")
        )
    reduced = reference.resize(size, Image.Resampling.BICUBIC)
    if degradation == "jpeg":
        stream = BytesIO()
        reduced.save(stream, format="JPEG", quality=20)
        with Image.open(stream) as compressed:
            return compressed.convert("RGB")
    return reduced


def run_case(
    reference: Image.Image,
    output: Path,
    pipeline: LDMSuperResolutionPipeline,
    scorer: QualityMetrics,
    *,
    image_name: str,
    degradation: str,
    steps: int,
    seed: int,
) -> list[dict]:
    image = degrade(reference, degradation, seed)
    height, width = image.height, image.width
    mixed = np.zeros((height, width), dtype=bool)
    mixed[height // 4 : height - height // 4, width // 4 : width - width // 4] = True
    roi = mixed.repeat(SCALE, axis=0).repeat(SCALE, axis=1)
    masks = (np.zeros_like(mixed), mixed, np.ones_like(mixed))
    baseline = np.asarray(bicubic_x4(image))
    image.save(output / "input.png")
    reference.save(output / "reference.png")
    panels = [("HR reference", reference)]
    rows = []

    for mode, mask in zip(MODES, masks, strict=True):
        Image.fromarray(mask).save(output / f"mask-{mode}.png")
        start = perf_counter()
        restored = restore(image, mask, pipeline, steps=steps, seed=seed)
        elapsed = perf_counter() - start
        restored.save(output / f"output-{mode}.png")
        panels.append((mode.title(), restored))
        changed = np.any(np.asarray(restored) != baseline, axis=-1)
        editable = mask.repeat(SCALE, axis=0).repeat(SCALE, axis=1)
        changed_in = int(np.count_nonzero(changed & editable))
        changed_out = int(np.count_nonzero(changed & ~editable))
        if changed_out or (mode != "zero" and not changed_in):
            raise RuntimeError(f"Mask check failed for {image_name}/{degradation}/{mode}")
        values = scorer.evaluate(restored, reference, roi)
        rows.append(
            {
                "image": image_name,
                "degradation": degradation,
                "mask": mode,
                **values,
                "changed_inside": changed_in,
                "changed_outside": changed_out,
                "seconds": elapsed,
            }
        )
        print(
            f"{image_name}/{degradation}/{mode} | PSNR {values['psnr_db']:.2f}"
            f" | LPIPS {values['lpips']:.4f} | CLIP-IQA {values['clip_iqa']:.4f}"
            f" | {elapsed:.2f}s",
            flush=True,
        )

    sheet = Image.new("RGB", (reference.width * len(panels), reference.height + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, panel) in enumerate(panels):
        x = index * reference.width
        sheet.paste(panel, (x, 24))
        draw.text((x + reference.width // 2, 12), label, fill="black", anchor="mm")
    sheet.save(output / "comparison.png")
    return rows


def benchmark(
    references: Path,
    output: Path,
    pipeline: LDMSuperResolutionPipeline,
    weights: Path,
    *,
    steps: int,
    seed: int,
) -> None:
    inputs = sorted(references.glob("*.png"))
    if not inputs:
        raise ValueError(f"No PNG references in {references}")
    scorer = QualityMetrics(weights, torch.device("cpu"))
    output.mkdir(parents=True, exist_ok=True)
    fields = (
        "image",
        "degradation",
        "mask",
        *METRICS,
        "changed_inside",
        "changed_outside",
        "seconds",
    )
    rows = []
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for path in inputs:
            with Image.open(path) as source:
                reference = source.convert("RGB")
            if min(reference.size) < 32 or any(size % SCALE for size in reference.size):
                raise ValueError(
                    f"Expected reference {path} to be at least 32 px and divisible by 4"
                )
            for degradation in DEGRADATIONS:
                folder = output / path.stem / degradation
                folder.mkdir(parents=True, exist_ok=True)
                case_rows = run_case(
                    reference,
                    folder,
                    pipeline,
                    scorer,
                    image_name=path.stem,
                    degradation=degradation,
                    steps=steps,
                    seed=seed,
                )
                rows.extend(case_rows)
                writer.writerows(case_rows)
                file.flush()

    averages = {
        mode: {
            metric: mean(row[metric] for row in rows if row["mask"] == mode) for metric in METRICS
        }
        for mode in MODES
    }
    summary = {"steps": steps, "seed": seed, "cases": len(rows) // len(MODES), "averages": averages}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
