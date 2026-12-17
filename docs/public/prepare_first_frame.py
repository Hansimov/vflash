"""Prepare a photograph for the five-second Pika AV example on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vflash.media.canvas import crop_geometry
from vflash.pipeline import VideoRequest
from vflash.pipeline.pika_av import PikaAVRecipe, validate_pika_av_request


def prepare(source: Path, target: Path, *, width: int, height: int) -> dict:
    """Fit the visible rectangle once. Pad outward to the model grid."""
    if any(type(v) is not int or v < 32 or v % 2 for v in (width, height)):
        raise ValueError("Use even visible dimensions of at least 32 pixels")
    if target.suffix.lower() != ".png":
        raise ValueError("Choose a new PNG for the model input")
    w, h = ((v + 31) // 32 * 32 for v in (width, height))
    left, top = (w - width) // 4 * 2, (h - height) // 4 * 2
    right, bottom = w - width - left, h - height - top
    crop = (left, top, right, bottom)
    geometry = crop_geometry(w, h, crop)
    request = VideoRequest(
        "A light moves across the dial.", first_frame=target, width=w, height=h
    )
    validate_pika_av_request(request, PikaAVRecipe(audio_steps=10))

    with Image.open(source) as photo:
        if getattr(photo, "n_frames", 1) != 1 or photo.width * photo.height > 25_000_000:
            raise ValueError("Choose a single still of up to 25 megapixels")
        upright = ImageOps.exif_transpose(photo)
        if "A" in upright.getbands() or "transparency" in upright.info:
            background = Image.new("RGBA", upright.size, "white")
            background.alpha_composite(upright.convert("RGBA"))
            upright = background
        visible = ImageOps.fit(
            upright.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
        )
    pixels = np.pad(np.asarray(visible), ((top, bottom), (left, right), (0, 0)), mode="edge")
    with target.open("xb") as f:
        Image.fromarray(pixels).save(f, format="PNG")
    return {
        "model_width": w,
        "model_height": h,
        "video_crop": crop,
        "width": geometry["width"],
        "height": geometry["height"],
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.photo, args.output, width=args.width, height=args.height)))
