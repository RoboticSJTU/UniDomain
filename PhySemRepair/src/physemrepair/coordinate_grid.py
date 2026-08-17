"""Candidate-blind coordinate overlays for auditable VLM localization."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Union

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _grid_font(image: Image.Image) -> ImageFont.ImageFont:
    size = max(12, min(image.size) // 80)
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def render_normalized_coordinate_grid(
    *,
    source_path: Union[str, Path],
    output_path: Union[str, Path],
    divisions: int = 10,
) -> Path:
    """Render a thin 0--1000 coordinate grid without changing image geometry.

    The output is an inference aid only. The untouched normalized image remains
    the evidence artifact whose receipt is bound into the visual request.
    """

    if not 4 <= divisions <= 20:
        raise ValueError("divisions must be between 4 and 20")
    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source) as encoded:
        image = ImageOps.exif_transpose(encoded).convert("RGBA")
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _grid_font(image)

    for index in range(divisions + 1):
        normalized = round(1000 * index / divisions)
        x = round((width - 1) * index / divisions)
        y = round((height - 1) * index / divisions)
        major = index in {0, divisions} or index % 2 == 0
        line_alpha = 105 if major else 60
        line_width = 2 if major else 1
        draw.line(
            [(x, 0), (x, height - 1)],
            fill=(0, 220, 255, line_alpha),
            width=line_width,
        )
        draw.line(
            [(0, y), (width - 1, y)],
            fill=(255, 60, 210, line_alpha),
            width=line_width,
        )
        label = str(normalized)
        label_x = min(max(2, x + 2), max(2, width - 5 * len(label)))
        label_y = min(max(2, y + 2), max(2, height - 16))
        draw.text(
            (label_x, 2),
            label,
            font=font,
            fill=(255, 255, 255, 235),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 220),
        )
        draw.text(
            (2, label_y),
            label,
            font=font,
            fill=(255, 255, 255, 235),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 220),
        )

    rendered = Image.alpha_composite(image, overlay).convert("RGB")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        rendered.save(
            temporary,
            format="PNG",
            optimize=False,
            compress_level=9,
        )
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


__all__ = ["render_normalized_coordinate_grid"]
