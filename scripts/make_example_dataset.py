#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_image(index: int, size: int) -> Image.Image:
    rng = np.random.default_rng(1000 + index)
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[..., 0] = np.clip(40 + 50 * xx / size, 0, 255)
    base[..., 1] = np.clip(35 + 80 * yy / size, 0, 255)
    base[..., 2] = np.clip(80 + 40 * np.sin((xx + yy) / 22), 0, 255)
    noise = rng.normal(0, 5, base.shape)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    for i in range(5):
        x0 = int(rng.integers(20, size - 80))
        y0 = int(rng.integers(20, size - 80))
        w = int(rng.integers(35, 80))
        h = int(rng.integers(35, 80))
        color = tuple(int(x) for x in rng.integers(80, 235, size=3)) + (180,)
        if i % 2:
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=color)
        else:
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=color)
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="examples/dataset/test")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        path = output_dir / f"{index:03d}.png"
        make_image(index, args.size).save(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
