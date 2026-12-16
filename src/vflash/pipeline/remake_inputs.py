"""Validate owned source-edit media once, before emitting execution nodes."""

import wave
from dataclasses import dataclass
from pathlib import Path

from vflash.media.probe import probe_normalized_video
from vflash.pipeline.remake_text import owned_text


@dataclass(frozen=True)
class BoundInputs:
    source: str
    pictures: tuple[str, ...]
    history: str | None
    recording: str | None
    mask: str | None
    text: str | None


def bind_inputs(request, directory, cancel_check):
    from PIL import Image

    def owned(path, video=False):
        resolved = path.resolve(strict=True)
        extensions = {".mp4"} if video else {".png", ".jpg", ".jpeg", ".webp"}
        if (
            path.is_symlink()
            or not path.is_file()
            or not resolved.is_relative_to(directory)
            or path.suffix.lower() not in extensions
            or not 0 < path.stat().st_size <= (2 * 1024**3 if video else 64 * 1024**2)
        ):
            raise ValueError(
                "All model inputs must remain regular files in the owned directory"
            )
        return resolved.relative_to(directory).as_posix()

    source_name = owned(request.source, True)

    def clock(path, interval=None):
        video, audio = probe_normalized_video(path, cancel_check, history_interval=interval)
        if (video["width"], video["height"]) != (request.width, request.height):
            raise ValueError("Prepared source/history must match the declared canvas")
        return int(video["nb_frames"]), bool(audio)

    source_frames, has_audio = clock(request.source)
    if source_frames != request.frames:
        raise ValueError("Prepared source must contain every declared model frame")
    history = None
    if request.prefix:
        history = owned(request.prefix.take, True)
        interval = (request.prefix.start, request.prefix.frames)
        count = (
            source_frames if history == source_name else clock(request.prefix.take, interval)[0]
        )
        if count < sum(interval):
            raise ValueError("The generated take does not cover its complete history interval")
    pictures = []
    for ref in request.references:
        pictures.append(owned(ref.path))
        with Image.open(ref.path) as picture:
            if getattr(picture, "n_frames", 1) != 1:
                raise ValueError("Provide one still image per reference")
            width, height = picture.size
            if picture.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
        if (
            min(width, height) < 32
            or max(width, height) > 4096
            or not 0.25 <= width / height <= 4
            or (ref.frame is not None and (width, height) != (request.width, request.height))
            or (
                ref.frame is None
                and (
                    min(width, height) != min(request.width, request.height)
                    or width % 32
                    or height % 32
                )
            )
        ):
            raise ValueError(
                "Prepare reference geometry explicitly; target pins cannot stretch"
            )

    audio_file = None
    if isinstance(request.audio_condition, Path):
        path = request.audio_condition
        if (
            path.is_symlink()
            or not path.resolve(strict=True).is_relative_to(directory)
            or not path.is_file()
            or path.suffix.lower() != ".wav"
            or not 0 < path.stat().st_size <= 128 * 1024**2
        ):
            raise ValueError("Use a bounded PCM WAV in the owned input directory")
        try:
            with wave.open(str(path), "rb") as recording:
                if (
                    recording.getnchannels() not in (1, 2)
                    or recording.getnframes() < 1
                    or not 8000 <= recording.getframerate() <= 192000
                    or recording.getsampwidth() not in (1, 2, 3, 4)
                ):
                    raise ValueError("Use mono or stereo PCM for the recorded performance")
        except (wave.Error, EOFError) as exc:
            raise ValueError("The recorded performance must be a readable PCM WAV") from exc
        audio_file = path.resolve().relative_to(directory).as_posix()
    elif request.audio_condition == "source" and not has_audio:
        raise ValueError("The selected source has no recorded performance")
    mask_name = None
    if request.source_mask is not None:
        mask_name = owned(request.source_mask)
        with Image.open(request.source_mask) as mask:
            if mask.size != (request.width, request.height):
                raise ValueError("The source mask must match the prepared canvas")
    text = (
        owned_text(request.prepared_text.path, directory)
        if request.prepared_text is not None
        else None
    )
    return BoundInputs(source_name, tuple(pictures), history, audio_file, mask_name, text)
