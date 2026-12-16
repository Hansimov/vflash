"""Select up to four source positions in a single continuous shot.

The selection is separate from decoding the final attachment pixels. All frame
numbers, including observed events and fixed pins, are absolute on the normalized
24 fps source. Call once per shot, excluding generated history and tail padding.
"""

from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from vflash.media.probe import MP4_INPUT, run_media_command


def source_anchor_frames(
    source: Path,
    start: int,
    end: int,
    *,
    directory: Path,
    fixed_frames: tuple[int, ...] = (),
    short_end_anchor: bool = False,
    short_events: bool = False,
    distinct_events: bool = False,
    observed_frames: tuple[int, ...] = (),
    prioritize_observations: bool = False,
    cancel_check=None,
) -> tuple[int, ...]:
    """Keep short takes unchanged; cover long takes with at most four real frames.

    Interior references capture the largest departure from the interpolation of
    their surrounding observations. These thumbnails choose times only; the image
    and video models receive the original full-canvas frames. No pixels are masked,
    frozen or copied back into generated output.
    """
    if any(type(f) is not int for f in (start, end, *fixed_frames, *observed_frames)):
        raise ValueError("Frame positions are integers")
    length = end - start
    if not 0 <= start < end or length > 345:
        raise ValueError("Select one bounded source window")
    if len(set(fixed_frames)) > 4 or any(not start <= frame < end for frame in fixed_frames):
        raise ValueError("Supplied anchors must fit their original source window")
    fixed_frames = tuple(sorted(set(fixed_frames)))
    if observed_frames:
        if fixed_frames or any(not start <= frame < end for frame in observed_frames):
            raise ValueError("Use source observations from the current automatic window")
        # Keep the opening and ending even when every semantic observation is interior.
        # Only excess observations compete on the source pictures' visual differences.
        observed = sorted({start, end - 1, *observed_frames})
        if len(observed) <= 4:
            return tuple(observed)
        fixed_frames = (start, end - 1)
    candidates_from_source = {frame - start for frame in observed_frames}
    if length <= (24 if short_events else 124) and not (
        prioritize_observations and observed_frames
    ):
        return fixed_frames or (
            (start, end - 1) if short_end_anchor and length > 1 else (start,)
        )
    if len(fixed_frames) == 4:
        return fixed_frames
    import numpy as np

    fixed = {frame - start for frame in fixed_frames}
    frames = sorted({*range(0, length, 6), length - 1, *fixed, *candidates_from_source})
    selection = "+".join(
        [
            "not(mod(n\\,6))",
            *(
                f"eq(n\\,{frame})"
                for frame in sorted({length - 1, *fixed, *candidates_from_source})
            ),
        ]
    )
    with TemporaryDirectory(prefix=".temporal-anchors-", dir=directory) as raw:
        output = Path(raw) / "frames.rgb"
        run_media_command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-ss",
                f"{start / 24:.12f}",
                *MP4_INPUT,
                "-threads",
                "2",
                "-i",
                str(source),
                "-an",
                "-vf",
                f"trim=end_frame={length},select={selection},scale=96:54",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(len(frames)),
                "-threads",
                "2",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                str(output),
            ],
            timeout=30,
            cancel_check=cancel_check,
        )
        pixels = np.frombuffer(output.read_bytes(), dtype=np.uint8)
    if pixels.size != len(frames) * 96 * 54 * 3:
        raise ValueError("Source observations must retain their exact frame indices")
    features = pixels.reshape(len(frames), -1).astype(np.float32) / 255
    tiles = (
        features.reshape(len(frames), 6, 9, 8, 12, 3).mean(axis=(2, 4))
        if distinct_events
        else None
    )
    selected = _choose(
        frames, features, tiles, fixed, candidates_from_source, prioritize_observations
    )
    return tuple(start + frames[index] for index in selected)


def _choose(frames, features, tiles, fixed, candidates_from_source, prioritize_observations):
    """Greedily split the largest interpolation error, preserving all fixed positions."""
    import numpy as np

    selected = [frames.index(frame) for frame in sorted(fixed)]
    for boundary in (0, len(frames) - 1):
        if boundary not in selected and len(selected) < 4:
            selected.append(boundary)
    selected.sort()
    while len(selected) < 4:
        candidates = []
        for left, right in pairwise(selected):
            for index in range(left + 1, right):
                if candidates_from_source and frames[index] not in candidates_from_source:
                    continue
                if (
                    not (prioritize_observations and candidates_from_source)
                    and min(frames[index] - frames[left], frames[right] - frames[index]) < 12
                ):
                    continue
                if tiles is not None and not (
                    prioritize_observations and candidates_from_source
                ):
                    # Both bounding appearances already have pins. Additional guidance
                    # must represent a visibly different, sustained source state.
                    lo, hi = max(left + 1, index - 1), min(right, index + 2)
                    sample = tiles[lo:hi]
                    departures = [
                        np.abs(sample - tiles[bound]).mean(axis=-1).reshape(len(sample), -1)
                        for bound in (left, right)
                    ]
                    changed = np.minimum(
                        *(
                            np.partition(delta, -3, axis=1)[:, -3:].mean(axis=1)
                            for delta in departures
                        )
                    )
                    if (
                        len(changed) < 2
                        or np.count_nonzero(changed >= 0.055) < 2
                        or changed[index - lo] < 0.055
                    ):
                        continue
                weight = (frames[index] - frames[left]) / (frames[right] - frames[left])
                interpolated = features[left] * (1 - weight) + features[right] * weight
                score = float(np.abs(features[index] - interpolated).mean())
                candidates.append((score, index))
        if not candidates:
            break
        selected.append(max(candidates, key=lambda item: (item[0], -item[1]))[1])
        selected.sort()
    return selected
