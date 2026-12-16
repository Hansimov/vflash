"""Prepare one display-correct H.264 input window for an original Remake graph."""

import os
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from vflash.media.probe import MP4_INPUT, probe_video, run_media_command
from vflash.media.remake_window import (
    PicturePart,
    PicturePlan,
    Window,
    display_samples,
    prepared_identity,
    require_audio_coverage,
    verify_original,
)
from vflash.media.remake_window import valid_canvas as valid_canvas


def _seconds(value):
    return f"{float(value):.12f}"


def _sound(track, offset, duration, frames):
    """Return additional inputs and a stream map on the same clock as the picture."""
    if track is None:
        return [], None
    tick = Fraction(track["time_base"])
    start = int(track["start_pts"]) * tick
    end = start + int(track["duration_ts"]) * tick
    samples = frames * 2000
    if start >= offset + duration or end <= offset:
        inputs = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        stream = "1:a:0"
        filters = f"atrim=end_sample={samples}"
    else:
        inputs = []
        stream = "0:a:0"
        filters = (
            f"atrim=start={_seconds(offset)}:end={_seconds(offset + duration)},"
            f"asetpts=PTS-{_seconds(offset)}/TB,aresample=48000:async=1:first_pts=0,"
            f"apad=whole_len={samples},atrim=end_sample={samples}"
        )
    return inputs, (stream, filters)


def _whole_aac(video, tracks, active):
    """The supplied master must fit the entire visible interval without an edit."""
    if len(tracks) != 1 or tracks[0].get("codec_name") != "aac":
        return False
    return all(
        int(s["start_pts"]) == 0
        and int(s["duration_ts"]) * Fraction(s["time_base"]) == Fraction(active, 24)
        for s in (video, tracks[0])
    )


def _input(path):
    return [*MP4_INPUT, "-threads", "2", "-i", str(path.absolute())]


def _new_output(output):
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise ValueError("Choose a new MP4 output path")


def _publish(output, window, inputs, picture, sound, cancel_check, *, cropped=False):
    # A single filter graph lets both pads advance together even when the
    # selected interval ends long before the demuxer reaches EOF. Independent
    # filters can stall there. A global video frame limit can cut audio short.
    graph = picture.graph
    streams = ["-map", picture.mapping]
    if sound is not None:
        stream, filters = sound
        if filters is None:
            streams += ["-map", stream, "-c:a", "copy"]
        else:
            graph = ";".join(filter(None, [graph, f"[{stream}]{filters}[sound]"]))
            streams += ["-map", "[sound]", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
    with TemporaryDirectory(prefix=".vflash-window-", dir=output.parent) as temp:
        staged = Path(temp) / "window.mp4"
        run_media_command(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-n",
                *inputs,
                *(["-filter_complex_threads", "2", "-filter_complex", graph] if graph else []),
                *streams,
                "-sn",
                "-dn",
                "-c:v",
                *(
                    ["copy"]
                    if picture.packet_copy
                    else [
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "17",
                        "-threads:v",
                        "2",
                        *([] if cropped else ["-preset", "fast"]),
                    ]
                ),
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-movflags",
                "+faststart",
                str(staged),
            ],
            timeout=180,
            cancel_check=cancel_check,
        )
        video, tracks = window.inspect(staged, cancel_check, cropped=cropped, complete=True)
        if (
            sound is not None
            and sound[1] is None
            and not _whole_aac(video, tracks, window.active)
        ):
            raise ValueError("The copied audio no longer matches the visible picture clock")
        os.link(staged, output)


def _fit(video, width, height):
    sar = video.get("sample_aspect_ratio", "1:1")
    sar = Fraction(sar.replace(":", "/")) if sar != "N/A" else Fraction(1)
    if sar <= 0:
        raise ValueError("A positive source sample aspect ratio is required")
    rotation = sum(float(row.get("rotation", 0)) for row in video.get("side_data_list", []))
    if rotation % 90:
        raise ValueError(
            "Normalize non-quarter-turn display rotation before preparing a window"
        )
    aspect = Fraction(video["width"], video["height"]) * sar
    if rotation % 180:
        aspect = 1 / aspect
    fit_width = min(width, max(2, int(height * aspect) // 2 * 2))
    fit_height = min(height, max(2, int(width / aspect) // 2 * 2))
    left = (width - fit_width) // 4 * 2
    top = (height - fit_height) // 4 * 2
    return left, top, fit_width, fit_height


def prepare_remake_source(
    source: Path,
    output: Path,
    *,
    width: int,
    height: int,
    start_seconds=0,
    duration_seconds=None,
    soundtrack="preserve",
    cancel_check=None,
) -> dict:
    """Trim, contain and align one window. Publish a new file after verifying it.

    The returned content frame count excludes repeat padding. A preserved track is
    synchronized to the selected video origin, then padded with silence to model length.
    """
    if not valid_canvas(width, height):
        raise ValueError("Choose a 32-aligned canvas within the Remake request limits")
    _new_output(output)
    if soundtrack not in {"preserve", "silent"}:
        raise ValueError("Select preserve or silent sound")
    video, audio = probe_video(source, cancel_check)
    before = source.stat()
    tick = Fraction(video["time_base"])
    origin = int(video["start_pts"]) * tick
    length = int(video["duration_ts"]) * tick
    start = Fraction(str(start_seconds))
    duration = length - start if duration_seconds is None else Fraction(str(duration_seconds))
    if start < 0 or duration <= 0 or start + duration > length:
        raise ValueError("Select a positive interval within the source video")
    active = ceil(duration * 24)
    if active > 345:
        raise ValueError("Select at most 345 frames (14.375 seconds) per source window")
    if soundtrack == "preserve" and not audio:
        raise ValueError("Source has no soundtrack; select silent delivery")
    frames = max(90, 5 + 17 * ceil(Fraction(active - 5, 17)))
    offset = origin + start

    rect = _fit(video, width, height)
    left, top, fit_width, fit_height = rect
    window = Window(width, height, frames, active, rect, soundtrack)
    clock = display_samples(tick, offset, offset + duration)
    vf = (
        f"{clock},scale={fit_width}:{fit_height},setsar=1,"
        f"pad={width}:{height}:{left}:{top},"
        f"tpad=stop_mode=clone:stop={frames - active},settb=1/24,setpts=N"
    )
    picture = PicturePlan(f"[0:v:0]{vf}[picture]", "[picture]")
    # Seek near a late selection, keeping decoder preroll and absolute timestamps.
    seek = (
        ["-seek_timestamp", "1", "-noaccurate_seek", "-ss", _seconds(origin + start - 2)]
        if start > 2
        else []
    )
    extra, sound = _sound(audio[0] if window.preserve else None, offset, duration, frames)
    master = {}
    if (
        window.preserve
        and not start
        and duration == length
        and _whole_aac(video, audio, active)
    ):
        # Never copy a trimmed or padded clock as if it were the original take.
        # Bind the actual file, without saving a path or embedding source media.
        digest = prepared_identity(source)
        after = source.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("The source changed during preparation")
        master["original_aac_source_sha256"] = digest
    _publish(
        output,
        window,
        ["-copyts", *seek, *_input(source), *extra],
        picture,
        sound,
        cancel_check,
    )
    return {
        **master,
        "version": 1,
        "content_rect": [left, top, fit_width, fit_height],
        "source_start_seconds": float(start),
        "source_duration_seconds": float(duration),
        "content_frames": active,
        "model_frames": frames,
        "padding_frames": frames - active,
        "width": width,
        "height": height,
        "fps": 24,
        "soundtrack": soundtrack,
    }


def finish_remake_window(
    model_output: Path,
    output: Path,
    receipt: dict,
    *,
    original_audio: Path | None = None,
    visible_picture: bool = False,
    cancel_check=None,
) -> dict:
    """Deliver the active picture and its matching sound in a single encode."""
    _new_output(output)
    window = Window.read(receipt)
    if type(visible_picture) is not bool:
        raise ValueError("Choose the full or visible model output explicitly")
    rendered, tracks = window.inspect(model_output, cancel_check, cropped=visible_picture)
    if visible_picture and tracks:
        raise ValueError("A visible model output must contain picture only")
    inputs = _input(model_output)
    audio_path = model_output
    stream = "0:a:0"
    copy_audio = False
    if original_audio is not None:
        if not window.preserve:
            raise ValueError("The preparation receipt must request preserved audio")
        if not original_audio.is_file() or original_audio.is_symlink():
            raise ValueError("A regular original soundtrack source is required")
        if verify_original(original_audio, receipt, allow_master=True):
            video, tracks = probe_video(original_audio, cancel_check)
            if (
                receipt.get("source_start_seconds") != 0
                or receipt.get("source_duration_seconds") != window.active / 24
                or not _whole_aac(video, tracks, window.active)
            ):
                raise ValueError("The original AAC requires the whole selected take")
            copy_audio = True
        elif original_audio != model_output:
            _, tracks = window.inspect(original_audio, cancel_check)
        if original_audio != model_output:
            audio_path = original_audio
            inputs += _input(audio_path)
            stream = "1:a:0"
    active = window.active
    sound = None
    if window.preserve:
        if not tracks:
            raise ValueError("The generated window is missing its preserved soundtrack")
        require_audio_coverage(tracks[0], active, path=audio_path, cancel_check=cancel_check)
        sound = (
            stream,
            None if copy_audio else f"aresample=48000,atrim=end_sample={active * 2000}",
        )
    x, y, w, h = window.rect
    part = PicturePart.select(
        0,
        rendered,
        length=active,
        bounds=(0, active),
        crop=(0, 0, 0, 0)
        if visible_picture
        else (x, y, window.width - w - x, window.height - h - y),
    )
    picture = PicturePlan.compose([part], (w, h), copy_verified=True)
    _publish(output, window, inputs, picture, sound, cancel_check, cropped=True)
    return {
        **({"picture_delivery": "model_h264_copy"} if picture.packet_copy else {}),
        **({"audio_delivery": "source_aac_copy"} if copy_audio else {}),
        "frames": active,
        "fps": 24,
        "width": w,
        "height": h,
        "soundtrack": window.soundtrack,
    }
