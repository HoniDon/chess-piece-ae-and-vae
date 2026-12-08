#!/usr/bin/env python3
"""Generate augmented PNG datasets from the SVG chess piece sets in data/raw."""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import cairosvg
from PIL import Image, ImageChops, ImageDraw, ImageFilter


PROJECT_ROOT = Path(__file__).resolve().parent
COLORS = {"w": "white", "b": "black"}
PIECES = {
    "K": "king",
    "Q": "queen",
    "R": "rook",
    "B": "bishop",
    "N": "knight",
    "P": "pawn",
}

ROTATION_DEGREES = 25
MIN_SCALE = 0.45
MAX_SCALE = 0.80
POSITION_JITTER = 0.05
GRADIENT_PROBABILITY = 0.30
BLUR_PROBABILITY = 0.30
NOISE_PROBABILITY = 0.30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render and augment the SVG chess piece sets in data/raw."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Folder containing one SVG subfolder per style (default: data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "generated",
        help="Where generated style/class folders are written (default: data/generated).",
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=500,
        help="Images to generate for each piece/color class (default: 500).",
    )
    parser.add_argument(
        "--canvas-size",
        type=int,
        default=128,
        help="Width and height of each output PNG in pixels (default: 128).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable output (default: 42).",
    )
    args = parser.parse_args()
    if args.images_per_class < 1:
        parser.error("--images-per-class must be at least 1")
    if args.canvas_size < 32:
        parser.error("--canvas-size must be at least 32 pixels")
    return args


def render_svg(svg_path: Path, render_size: int) -> Image.Image:
    """Rasterize an SVG at high resolution and discard transparent padding."""
    png_bytes = cairosvg.svg2png(
        url=str(svg_path),
        output_width=render_size,
        output_height=render_size,
    )
    with Image.open(io.BytesIO(png_bytes)) as rendered:
        piece = rendered.convert("RGBA")

    alpha_bounds = piece.getchannel("A").getbbox()
    if alpha_bounds is None:
        raise ValueError(f"SVG has no visible pixels: {svg_path}")
    return piece.crop(alpha_bounds)


def make_background(size: int, rng: random.Random) -> Image.Image:
    """Create a light gray solid background or a subtle gray gradient."""
    if rng.random() >= GRADIENT_PROBABILITY:
        brightness = rng.randint(180, 245)
        return Image.new("RGB", (size, size), (brightness, brightness, brightness))

    start = rng.randint(180, 245)
    end = rng.randint(180, 245)
    background = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(background)
    horizontal = rng.choice((True, False))
    denominator = max(size - 1, 1)
    for offset in range(size):
        brightness = round(start + (end - start) * offset / denominator)
        shade = (brightness, brightness, brightness)
        if horizontal:
            draw.line((offset, 0, offset, size - 1), fill=shade)
        else:
            draw.line((0, offset, size - 1, offset), fill=shade)
    return background


def place_piece(
    source: Image.Image, size: int, rng: random.Random
) -> Image.Image:
    """Rotate, scale, and center a transparent piece on a generated background."""
    angle = rng.uniform(-ROTATION_DEGREES, ROTATION_DEGREES)
    rotated = source.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )
    bounds = rotated.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("Rendered piece became fully transparent during rotation")
    rotated = rotated.crop(bounds)

    target_longest_side = max(1, round(size * rng.uniform(MIN_SCALE, MAX_SCALE)))
    scale = target_longest_side / max(rotated.size)
    new_size = (
        max(1, round(rotated.width * scale)),
        max(1, round(rotated.height * scale)),
    )
    piece = rotated.resize(new_size, Image.Resampling.LANCZOS)

    canvas = make_background(size, rng)
    jitter_limit = round(size * POSITION_JITTER)
    offset_x = rng.randint(-jitter_limit, jitter_limit)
    offset_y = rng.randint(-jitter_limit, jitter_limit)
    left = (size - piece.width) // 2 + offset_x
    top = (size - piece.height) // 2 + offset_y
    canvas.paste(piece, (left, top), piece.getchannel("A"))
    return canvas


def add_mild_noise(image: Image.Image, rng: random.Random) -> Image.Image:
    """Add small, seeded brightness variation without requiring NumPy."""
    size = image.width
    texture_size = min(size, 64)
    texture = Image.frombytes(
        "L",
        (texture_size, texture_size),
        rng.randbytes(texture_size * texture_size),
    ).resize(image.size, Image.Resampling.BILINEAR)

    strength = rng.randint(3, 7)
    positive = texture.point(
        lambda value: round(max(0, value - 128) * strength / 127)
    )
    negative = texture.point(
        lambda value: round(max(0, 128 - value) * strength / 128)
    )
    positive_rgb = Image.merge("RGB", (positive, positive, positive))
    negative_rgb = Image.merge("RGB", (negative, negative, negative))
    return ImageChops.subtract(ImageChops.add(image, positive_rgb), negative_rgb)


def augment(source: Image.Image, size: int, rng: random.Random) -> Image.Image:
    image = place_piece(source, size, rng)
    if rng.random() < BLUR_PROBABILITY:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.8)))
    if rng.random() < NOISE_PROBABILITY:
        image = add_mild_noise(image, rng)
    return image


def expected_piece_paths(style_dir: Path) -> list[tuple[str, Path]]:
    pieces: list[tuple[str, Path]] = []
    missing: list[str] = []
    for color_code, color_name in COLORS.items():
        for piece_code, piece_name in PIECES.items():
            filename = f"{color_code}{piece_code}.svg"
            path = style_dir / filename
            if path.is_file():
                pieces.append((f"{color_name}_{piece_name}", path))
            else:
                missing.append(filename)
    if missing:
        raise FileNotFoundError(
            f"{style_dir} is missing the expected SVG files: {', '.join(missing)}"
        )
    return pieces


def remove_stale_generated_images(class_dir: Path, images_per_class: int) -> None:
    """Remove only numbered PNGs from this generator that exceed the new count."""
    for path in class_dir.glob("*.png"):
        if path.stem.isdigit() and int(path.stem) >= images_per_class:
            path.unlink()


def generate(args: argparse.Namespace) -> int:
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

    style_dirs = sorted(path for path in input_dir.iterdir() if path.is_dir())
    if not style_dirs:
        raise FileNotFoundError(f"No piece style folders found in: {input_dir}")

    rng = random.Random(args.seed)
    total = 0
    for style_dir in style_dirs:
        source_pieces = expected_piece_paths(style_dir)
        style_output_dir = output_dir / style_dir.name
        for class_name, svg_path in source_pieces:
            class_dir = style_output_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            source = render_svg(svg_path, args.canvas_size * 4)

            for index in range(args.images_per_class):
                image = augment(source, args.canvas_size, rng)
                image.save(class_dir / f"{index:06d}.png", format="PNG")

            remove_stale_generated_images(class_dir, args.images_per_class)
            total += args.images_per_class
        print(f"Generated {len(source_pieces) * args.images_per_class} images for {style_dir.name}")

    print(f"Generated {total} images across {len(style_dirs)} styles in {output_dir}")
    return total


def main() -> None:
    try:
        generate(parse_args())
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
