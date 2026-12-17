"""Run the downloadable first-frame example without a GPU."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from vflash.media.canvas import crop_geometry

SCRIPT = Path(__file__).resolve().parents[1] / "docs/public/prepare_first_frame.py"
prepare = runpy.run_path(str(SCRIPT))["prepare"]


@pytest.mark.parametrize("size", [(720, 1080), (962, 542), (544, 960)])
def test_model_padding_preserves_exact_visible_rectangle(tmp_path, size):
    photo = tmp_path / "input.jpg"
    dest = tmp_path / "frame.png"
    rng = np.random.default_rng(37)
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)).save(photo, exif=exif)
    out = prepare(photo, dest, width=size[0], height=size[1])
    with Image.open(photo) as image:
        original = ImageOps.fit(ImageOps.exif_transpose(image), size, Image.Resampling.LANCZOS)
    w, h = out["model_width"], out["model_height"]
    geometry = crop_geometry(w, h, out["video_crop"])
    with Image.open(dest) as frame:
        assert frame.size == (w, h)
        x, y = geometry["left"], geometry["top"]
        assert frame.crop((x, y, x + size[0], y + size[1])).tobytes() == original.tobytes()
        assert frame.getpixel((0, 0)) == original.getpixel((0, 0))
        assert frame.getpixel((w - 1, h - 1)) == original.getpixel((-1, -1))
    with pytest.raises(FileExistsError):
        prepare(photo, dest, width=512, height=512)


def test_alpha_and_invalid_sizes(tmp_path):
    photo = tmp_path / "input.png"
    dest = tmp_path / "frame.png"
    Image.new("RGBA", (80, 40), (10, 20, 30, 0)).save(photo)
    for width in (541, 4096):
        with pytest.raises(ValueError):
            prepare(photo, dest, width=width, height=960)
        assert not dest.exists()
    out = prepare(photo, dest, width=540, height=960)
    assert out["video_crop"] == (2, 0, 2, 0)
    with Image.open(dest) as frame:
        assert frame.getpixel((270, 320)) == (255, 255, 255)
