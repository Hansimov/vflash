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
class VisiblePicture:
    """Unpadded result, on the 24 Hz model clock and in model pixel coordinates."""

    width: int
    height: int
    frames: int
    left: int = 0
    top: int = 0

    def __post_init__(self):
        edges = (self.left, self.top, self.width, self.height)
        if (
            any(type(n) is not int or n < 0 or n % 2 for n in edges)
            or not self.width
            or not self.height
            or type(self.frames) is not int
            or not 1 <= self.frames <= 345
        ):
            raise ValueError(
                "Expected even visible dimensions and a positive content frame count"
            )

    def check(self, width, height, frames):
        if (
            self.left + self.width > width
            or self.top + self.height > height
            or self.frames > frames
        ):
            raise ValueError("Content rectangle or duration exceeds the prepared window")

    @property
    def shape(self):
        return self.width, self.height, self.frames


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
            or receipt.get("padding_frames", frames - active) != frames - active
        ):
            raise ValueError("Invalid prepared window receipt")
        window = cls(width, height, frames, active, tuple(rect), receipt["soundtrack"])
        window.visible.check(width, height, frames)
        return window

    @property
    def visible(self):
        x, y, w, h = self.rect
        return VisiblePicture(w, h, self.active, x, y)

    @property
    def preserve(self):
        return self.soundtrack == "preserve"

    def inspect(self, path, cancel_check=None, *, cropped=False, complete=False):
        """Check exactly one file in its role. Audio may live in another input."""
        video, tracks = probe_normalized_video(path, cancel_check)
        expected = self.visible.shape if cropped else (self.width, self.height, self.frames)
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


def display_samples(time_base, start, end):
    """FFmpeg filter for the picture on screen at start + n/24, up to (not including) end.

    PTS must already be expressed on the requested clock. Keep decoder preroll
    through the fps filter. Dropping it at a trim would select a future picture.
    The caller may append model padding, scaling and delivery filters.
    """
    from math import ceil, floor, lcm

    tick, start, end = (Fraction(str(value)) for value in (time_base, start, end))
    if tick <= 0 or start >= end:
        raise ValueError("A positive time base and nonempty interval are required")
    count = ceil((end - start) * 24)
    # Every packet PTS and every output step is integral on this grid.
    # Floor the inclusive start and ceil the exclusive end. This gives the
    # same comparisons even for an arbitrarily long input decimal.
    rate = lcm(tick.denominator, 24)
    if rate > 2**31 - 1 or max(abs(start), abs(end)) * rate > 2**52:
        raise ValueError("The requested interval exceeds the exact FFmpeg time base")
    return (
        f"settb=1/{rate},trim=end_pts={ceil(end * rate)},setpts=PTS-({floor(start * rate)}),"
        "tpad=stop_mode=clone:stop_duration=1,fps=24:start_time=0:round=up,"
        f"trim=end_frame={count},settb=1/24,setpts=N"
    )


@dataclass(frozen=True)
class PicturePart:
    """An owned, half-open interval of an already normalized video input."""

    stream: int
    start: int
    end: int
    frames: int
    content: tuple[int, int, int, int]
    copyable: bool

    @classmethod
    def select(cls, stream, video, *, length, bounds=None, crop=(0, 0, 0, 0)):
        """Select visible frames and even margins. The caller owns the input indices."""
        count = int(video["nb_frames"])
        if bounds is None:
            bounds = (0, count)
        if (
            type(stream) is not int
            or stream < 0
            or type(length) is not int
            or not isinstance(bounds, tuple)
            or len(bounds) != 2
            or any(type(v) is not int for v in bounds)
            or not 0 <= bounds[0] < bounds[1] <= count
            or bounds[1] - bounds[0] != length
        ):
            raise ValueError("Edited artifact must retain every real segment frame")
        if (
            not isinstance(crop, (tuple, list))
            or len(crop) != 4
            or any(type(n) is not int or n < 0 or n % 2 for n in crop)
        ):
            raise ValueError("Explicit even model-padding crop margins are required")
        left, top, right, bottom = crop
        w, h = video["width"] - left - right, video["height"] - top - bottom
        if min(w, h) <= 0 or w % 2 or h % 2:
            raise ValueError("Invalid picture crop")
        copyable = (
            count == length
            and count <= 345
            and not any(crop)
            and video.get("codec_name") == "h264"
            and video.get("pix_fmt") == "yuv420p"
            and video.get("field_order") in (None, "unknown", "progressive")
            and int(video["start_pts"]) == 0
            and Fraction(video["time_base"]) * int(video["duration_ts"]) == Fraction(count, 24)
            and Fraction(video["avg_frame_rate"]) == Fraction(video["r_frame_rate"]) == 24
            and video.get("sample_aspect_ratio", "1:1") in {"1:1", "N/A"}
            and not any(s.get("rotation", 0) for s in video.get("side_data_list", []))
        )
        return cls(stream, *bounds, count, (left, top, w, h), copyable)


@dataclass(frozen=True)
class PicturePlan:
    """Filter graph and stream mapping for an ordered timeline with a separate audio owner."""

    graph: str
    mapping: str

    @property
    def packet_copy(self):
        return not self.graph

    @classmethod
    def compose(cls, parts, size, *, copy_verified=False):
        """Only pass copy_verified after checking every timestamp of the complete take."""
        if not 1 <= len(parts) <= 256:
            raise ValueError("Expected one to 256 picture parts")
        if any(part.content[2:] != size for part in parts):
            raise ValueError(
                "Edited canvas must match the source after its declared padding crop"
            )
        if copy_verified and len(parts) == 1 and parts[0].copyable:
            return cls("", f"{parts[0].stream}:v:0")
        filters = []
        for i, part in enumerate(parts):
            x, y, w, h = part.content
            filters.append(
                f"[{part.stream}:v:0]trim=start_frame={part.start}:end_frame={part.end},"
                f"setpts=PTS-STARTPTS,crop={w}:{h}:{x}:{y},setsar=1[v{i}]"
            )
        streams = "".join(f"[v{i}]" for i in range(len(parts)))
        filters.append(f"{streams}concat=n={len(parts)}:v=1:a=0,settb=1/24,setpts=N[picture]")
        return cls(";".join(filters), "[picture]")
