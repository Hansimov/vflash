"""End-to-end checks for a single-shot handoff using local synthetic sources."""

import shutil
import subprocess

import pytest

from vflash.media import remake_source
from vflash.media.motion import source_anchor_frames
from vflash.media.probe import probe_normalized_video
from vflash.media.remake_footage import export_frames, finish_window, prepare_window
from vflash.media.source_pictures import source_pictures

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def clip(source, *args):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=192x108:r=24:d=5",
            *args,
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(source),
        ],
        check=True,
    )


def test_action_times_preserve_endpoints_and_explicit_order(tmp_path):
    source = tmp_path / "clip.mp4"
    clip(source)
    root = tmp_path / "prepared"
    info = prepare_window(
        source, root, width=512, height=480, start="1", duration="3", soundtrack="silent"
    )
    path = root / "window.mp4"
    rows = export_frames(path, tmp_path / "action", info, events=(52, 15))
    assert [row["frame"] for row in rows] == [0, 15, 52, 71]
    assert rows[1]["source_seconds"] == 1.625
    rows = export_frames(path, tmp_path / "auto", info)
    assert 2 <= len(rows) <= 4
    assert (rows[0]["frame"], rows[-1]["frame"]) == (0, 71)
    with pytest.raises(ValueError):
        export_frames(path, tmp_path / "bad", info, events=(18, 72))
    video, _ = probe_normalized_video(path)
    with source_pictures(path, video, [71, 52], directory=tmp_path) as images:
        assert list(images) == [71, 52]
        assert images[52].read_bytes() == (tmp_path / "action/frame-052.png").read_bytes()
    assert not any(p.exists() for p in images.values())


def test_event_candidates_never_cross_a_cut_or_overwrite_fixed_frames(tmp_path):
    path = tmp_path / "clip.mp4"
    clip(path)

    def select(**options):
        return source_anchor_frames(
            path, 44, 104, directory=tmp_path, short_events=True, **options
        )

    assert set(select(fixed_frames=(62, 68, 84, 89))) == {62, 68, 84, 89}
    positions = select(observed_frames=(45, 46, 48, 102), prioritize_observations=True)
    assert len(positions) == 4 and positions[0] == 44 and positions[-1] == 103
    assert set(positions) <= {44, 45, 46, 48, 102, 103}
    with pytest.raises(ValueError):
        select(observed_frames=(104,))
    with pytest.raises(ValueError):
        select(fixed_frames=(True,))
    with pytest.raises(ValueError):
        select(observed_frames=(50,), fixed_frames=(60,))


def test_seek_cannot_substitute_a_neighbor_and_leaves_no_temporary_pictures(tmp_path):
    source = tmp_path / "input.mp4"
    clip(source, "-g", "24", "-bf", "0")
    irregular = tmp_path / "irregular.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-c",
            "copy",
            "-bsf:v",
            "setts=pts='if(eq(N,87),PTS+96,PTS)'",
            str(irregular),
        ],
        check=True,
    )
    video, _ = probe_normalized_video(source)
    with (
        pytest.raises(ValueError, match="presentation frame"),
        source_pictures(irregular, video, (89, 87), directory=tmp_path),
    ):
        pytest.fail("A missing presentation instant was silently replaced")
    assert not list(tmp_path.glob(".vflash-frames-*"))


@pytest.mark.parametrize(("offset", "start"), [("3", "0"), ("0", "3")])
def test_silent_interval_is_actually_covered_in_one_mux(tmp_path, monkeypatch, offset, start):
    source = tmp_path / "clip.mp4"
    clip(source, "-itsoffset", offset, "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac")
    calls = []
    run = remake_source.run_media_command

    def observe(argv, **options):
        calls.append(argv[0])
        return run(argv, **options)

    monkeypatch.setattr(remake_source, "run_media_command", observe)
    directory = tmp_path / "prepared"
    info = prepare_window(source, directory, width=480, height=480, start=start, duration="1")
    window = directory / "window.mp4"
    other = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(window), "-an", "-c:v", "copy", str(other)],
        check=True,
    )
    result = tmp_path / "out.mp4"
    finish_window(other, result, info, window)
    assert calls == ["ffmpeg", "ffmpeg"]
    samples = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(result), "-map", "0:a:0", "-f", "s16le", "-"]
    )
    assert len(samples) >= 48000 * 4 and not any(samples)
