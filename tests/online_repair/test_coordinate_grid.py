"""Tests for the candidate-blind VLM coordinate overlay."""

from pathlib import Path

from PIL import Image

from unidomain.online_repair.coordinate_grid import (
    render_normalized_coordinate_grid,
)


def test_grid_preserves_geometry_and_source_bytes(tmp_path: Path):
    source = tmp_path / "source.png"
    output = tmp_path / "grid.png"
    Image.new("RGB", (200, 100), (230, 230, 230)).save(source)
    before = source.read_bytes()

    rendered = render_normalized_coordinate_grid(
        source_path=source,
        output_path=output,
    )

    assert rendered == output.resolve()
    assert source.read_bytes() == before
    with Image.open(output) as image:
        assert image.size == (200, 100)
        assert image.mode == "RGB"
        assert image.getpixel((100, 50)) != (230, 230, 230)


def test_grid_refuses_overwrite_and_invalid_divisions(tmp_path: Path):
    source = tmp_path / "source.png"
    output = tmp_path / "grid.png"
    Image.new("RGB", (40, 40), (10, 20, 30)).save(source)
    output.write_bytes(b"keep")

    try:
        render_normalized_coordinate_grid(
            source_path=source,
            output_path=output,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing overlay must not be overwritten")
    assert output.read_bytes() == b"keep"

    try:
        render_normalized_coordinate_grid(
            source_path=source,
            output_path=tmp_path / "unused.png",
            divisions=3,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("invalid grid density must be rejected")
