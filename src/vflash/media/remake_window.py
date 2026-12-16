"""Source-window invariants shared by preparation, frame selection and delivery."""

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction

from vflash.media.probe import MP4_INPUT, probe_normalized_video, run_media_command


def valid_canvas(width: int, height: int) -> bool:
    return (
        all(
            type(edge) is int and 480 <= edge <= 3072 and edge % 32 == 0
            for edge in (width, height)
        )
        and min(width, height) <= 1440
        and width * height <= 2048**2
        and max(width, height) <= 4 * min(width, height)
    )


def prepared_identity(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_original(path, receipt, *, allow_master=False):
    """Validate the file identity. True selects a whole, unpadded audio master."""
    expected = receipt.get("prepared_window_sha256")
    master = receipt.get("original_aac_source_sha256") if allow_master else None
    if expected is None and master is None:
        return False  # Unpaired version-1 receipts can still validate the canvas and clock.
    digest = prepared_identity(path)
    if master is not None and digest == master:
        return True
    if expected is not None and digest != expected:
        raise ValueError("Use the exact source window saved with this preparation receipt")
    return False


def require_audio_coverage(track, frames, *, path=None, cancel_check=None):
    """Check the selected picture interval against the audio presentation clock."""
    tick = Fraction(track["time_base"])
    start = int(track["start_pts"]) * tick
    end = start + int(track["duration_ts"]) * tick
    tolerance = max(tick, Fraction(1, 1000))
    if abs(start) > tolerance or end + tolerance < Fraction(frames, 24):
        raise ValueError(
            "The preserved soundtrack does not cover the selected picture interval"
        )
    if path is None:
        return
    # In MP4 a missing run of AAC packets can be represented as a single
    # long packet duration. Only decoded sample counts prove audible coverage.
    stop = Fraction(frames, 24)
    sample_rate = int(track["sample_rate"])
    if sample_rate <= 0:
        raise ValueError("A positive audio sample rate is required")
    decoded = run_media_command(
        [
            "ffprobe",
            "-v",
            "error",
            *MP4_INPUT,
            "-select_streams",
            "a:0",
            "-read_intervals",
            f"%+{float(stop) + 0.1:.6f}",
            "-show_frames",
            "-show_entries",
            "frame=pts,nb_samples",
            "-of",
            "json",
            str(path.absolute()),
        ],
        timeout=30,
        cancel_check=cancel_check,
    )
    covered = Fraction(0)
    for frame in json.loads(decoded.stdout)["frames"]:
        pts, count = frame.get("pts"), frame.get("nb_samples")
        if not isinstance(pts, int) or not isinstance(count, int) or count <= 0:
            raise ValueError("Decoded audio lacks a usable sample clock")
        begin = pts * tick
        if begin > covered + tolerance:
            break
        covered = max(covered, begin + Fraction(count, sample_rate))
        if covered + tolerance >= stop:
            return
    raise ValueError(
        f"Decoded audio covers only {float(covered):.3f}s of continuous picture time"
    )


@dataclass(frozen=True)
class Window:
    width: int
    height: int
    frames: int
    active: int
    rect: tuple[int, int, int, int]
    soundtrack: str

    @classmethod
    def read(cls, receipt):
        """Read the original version-1 wire format, including older unpaired windows."""
        if not isinstance(receipt, dict) or receipt.get("version") != 1:
            raise ValueError("Use the receipt from prepare-remake-source")
        width, height = receipt.get("width"), receipt.get("height")
        active, frames = receipt.get("content_frames"), receipt.get("model_frames")
        rect = receipt.get("content_rect")
        if (
            not valid_canvas(width, height)
            or type(active) is not int
            or type(frames) is not int
            or not 1 <= active <= frames <= 345
            or frames < 90
            or (frames - 5) % 17
            or receipt.get("fps") != 24
            or receipt.get("soundtrack") not in {"preserve", "silent"}
            or not isinstance(rect, list)
            or len(rect) != 4
            or any(type(n) is not int or n < 0 or n % 2 for n in rect)
            or receipt.get("padding_frames", frames - active) != frames - active
        ):
            raise ValueError("Invalid prepared window receipt")
        x, y, w, h = rect
        if not w or not h or x + w > width or y + h > height:
            raise ValueError("Content rectangle must be inside the prepared canvas")
        return cls(width, height, frames, active, tuple(rect), receipt["soundtrack"])

    @property
    def preserve(self):
        return self.soundtrack == "preserve"

    def inspect(self, path, cancel_check=None, *, cropped=False, complete=False):
        """Check exactly one file in its role. Audio may live in another input."""
        video, tracks = probe_normalized_video(path, cancel_check)
        expected = (
            (*self.rect[2:], self.active) if cropped else (self.width, self.height, self.frames)
        )
        if (video["width"], video["height"], int(video["nb_frames"])) != expected:
            raise ValueError(
                "The receipt and prepared window must share a valid canvas and clock"
            )
        if complete:
            if bool(tracks) != self.preserve:
                raise ValueError("The output differs from the requested soundtrack")
            if self.preserve:
                require_audio_coverage(
                    tracks[0], expected[2], path=path, cancel_check=cancel_check
                )
        return video, tracks
