"""Decode exact presentation frames in one pass per source window."""

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from vflash.media.probe import MP4_INPUT, run_media_command


@contextmanager
def source_pictures(source: Path, video: dict, frames, *, directory: Path, cancel_check=None):
    """Yield ordered RGB PNG paths valid only inside this context.

    Supply stream metadata from the normalized video probe. A seek reduces preroll on
    long sources. Filenames are actual presentation positions, never output ordinals.
    """
    frames = tuple(frames)
    if (
        not 1 <= len(frames) <= 4
        or any(type(i) is not int or not 0 <= i < int(video["nb_frames"]) for i in frames)
        or len(set(frames)) != len(frames)
        or max(frames) - min(frames) >= 345
    ):
        raise ValueError("Select one to four distinct frames in one source window")
    tick = Fraction(video["time_base"])
    if tick <= 0 or tick > Fraction(1, 24) or int(video["start_pts"]) != 0:
        raise ValueError("A normalized picture clock is required")
    # A time base such as 1/1000 can round 1/24 to a neighboring tick.
    # Accept only the nearest tick(s), with the same tolerance as the probe.
    stamps = []
    for frame in sorted(frames):
        point = Fraction(frame, 24) / tick
        nearest = round(point)
        stamps.append(nearest)
        if abs(nearest - point) == Fraction(1, 2):
            stamps.append(int(2 * point - nearest))
    select = "+".join(f"eq(pts\\,{value})" for value in stamps)
    with TemporaryDirectory(prefix=".vflash-frames-", dir=directory) as temp:
        root = Path(temp)
        run_media_command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-xerror",
                "-n",
                "-copyts",
                "-ss",
                f"{max(0, min(frames) / 24 - 1):.12f}",
                *MP4_INPUT,
                "-threads",
                "2",
                "-i",
                str(source.absolute()),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"select={select},settb=1/24",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(len(frames)),
                "-threads:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-enc_time_base",
                "1:24",
                "-frame_pts",
                "1",
                str(root / "frame-%d.png"),
            ],
            timeout=60,
            cancel_check=cancel_check,
        )
        paths = {n: root / f"frame-{n}.png" for n in frames}
        if any(not path.is_file() or not path.stat().st_size for path in paths.values()):
            raise ValueError("The decoder did not produce every requested presentation frame")
        yield paths
