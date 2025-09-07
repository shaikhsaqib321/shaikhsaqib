#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageFilter, ImageOps
import numpy as np

try:
    # rembg uses onnxruntime under the hood
    from rembg import remove
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"rembg is required but not installed: {exc}")


def load_image(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    return image


def resize_background_to_subject(background: Image.Image, subject: Image.Image) -> Image.Image:
    bg = background.convert("RGBA")
    # Fill entire canvas; maintain aspect and center crop
    bg = ImageOps.fit(bg, subject.size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    return bg


def apply_professional_grading(image: Image.Image) -> Image.Image:
    # Gentle clarity, contrast, and warmth suitable for portraits
    img = image.convert("RGB")

    # Slight S-curve via LUT
    arr = np.array(img).astype(np.float32) / 255.0
    def tone_curve(x: np.ndarray) -> np.ndarray:
        # Smooth S-curve
        return 0.5 + 0.5 * np.tanh(2.0 * (x - 0.5))

    arr = tone_curve(arr)

    # Warmth: subtle boost to red/yellow
    arr[..., 0] = np.clip(arr[..., 0] * 1.03, 0, 1)
    arr[..., 1] = np.clip(arr[..., 1] * 1.01, 0, 1)

    # Convert back
    graded = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")

    # Light sharpening
    graded = graded.filter(ImageFilter.UnsharpMask(radius=1.4, percent=80, threshold=3))
    return graded


def composite_subject_over_background(subject_rgba: Image.Image, background: Image.Image) -> Image.Image:
    bg = resize_background_to_subject(background, subject_rgba)

    # Depth blur for background to mimic portrait lens
    bg_blur = bg.filter(ImageFilter.GaussianBlur(radius=3))

    # Shadow under feet if standing full-body: synthesize from alpha
    alpha = np.array(subject_rgba.split()[-1]) / 255.0
    # Estimate ground region as bottom 20%
    h = alpha.shape[0]
    ground_mask = np.zeros_like(alpha)
    ground_mask[int(h * 0.78) : h, :] = 1.0
    shadow_strength = 0.25
    bg_np = np.array(bg_blur).astype(np.float32)
    # Darken ground area slightly for realism
    bg_np[int(h * 0.78) : h, :, :] *= (1.0 - shadow_strength * ground_mask[int(h * 0.78) : h, :, None])
    bg_blur = Image.fromarray(np.clip(bg_np, 0, 255).astype(np.uint8))

    # Composite
    out = Image.alpha_composite(bg_blur.convert("RGBA"), subject_rgba)
    out_rgb = out.convert("RGB")
    out_rgb = apply_professional_grading(out_rgb)
    return out_rgb


def remove_background(subject_path: Path) -> Image.Image:
    src = load_image(subject_path)
    # Use rembg directly returning bytes
    from io import BytesIO

    src_bytes = BytesIO()
    src.save(src_bytes, format="PNG")
    src_bytes = src_bytes.getvalue()

    out_bytes = remove(src_bytes)
    out_image = Image.open(BytesIO(out_bytes)).convert("RGBA")
    return out_image


def main():
    parser = argparse.ArgumentParser(description="Replace background with greenery and grade professionally")
    parser.add_argument("input", type=Path, help="Path to the person photo")
    parser.add_argument("background", type=Path, help="Path to greenery background image")
    parser.add_argument("output", type=Path, help="Output JPEG path")
    args = parser.parse_args()

    subject_rgba = remove_background(args.input)
    background = Image.open(args.background)
    result = composite_subject_over_background(subject_rgba, background)
    result.save(args.output, format="JPEG", quality=95, subsampling=1, optimize=True)


if __name__ == "__main__":
    main()

