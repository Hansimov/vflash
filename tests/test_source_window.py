"""Exercise a complete source-window exchange using only FFmpeg and the CPU."""

import json
import shutil
import subprocess

import pytest

from vflash.cli import main
from vflash.media.probe import probe_normalized_video
from vflash.media.remake_source import finish_remake_window, prepare_remake_source

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def encode(path, *args):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", *args, "-threads", "1", str(path)], check=True
    )


def test_prepare_and_finish_preserve_real_content_and_delayed_audio(tmp_path, capsys):
    source, window, result = (
        tmp_path / name for name in ("source.mp4", "window.mp4", "result.mp4")
    )
    encode(
        source,
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=192x108:r=30:d=2",
        "-itsoffset",
        "0.35",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=600:duration=1.5",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
    )
    assert (
        main(
            [
                "prepare-remake-source",
                str(source),
                str(window),
                "--width",
                "512",
                "--height",
                "512",
                "--start",
                "0.05",
                "--duration",
                "1.10",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert "original_aac_source_sha256" not in receipt
    assert receipt["content_rect"] == [0, 112, 512, 288]
    assert (receipt["content_frames"], receipt["model_frames"], receipt["padding_frames"]) == (
        27,
        90,
        63,
    )
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(window),
            "-map",
            "0:a",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ]
    )
    assert not any(data[:1600]) and any(data[8000:10000])
    assert finish_remake_window(window, result, receipt)["frames"] == 27
    video, audio = probe_normalized_video(result)
    assert (video["width"], video["height"], video["nb_frames"]) == (512, 288, "27")
    assert audio and abs(float(audio[0]["duration"]) - 27 / 24) < 0.01
    with pytest.raises(ValueError, match="new MP4"):
        finish_remake_window(window, result, receipt)


def test_select_last_displayed_picture_and_reject_outside_interval(tmp_path):
    source, window = tmp_path / "silent.mp4", tmp_path / "window.mp4"
    encode(source, "-f", "lavfi", "-i", "color=red:s=120x160:r=25:d=3", "-c:v", "libx264")
    receipt = prepare_remake_source(
        source,
        window,
        width=480,
        height=640,
        start_seconds="2.991",
        duration_seconds=".009",
        soundtrack="silent",
    )
    assert receipt["content_frames"] == 1
    assert probe_normalized_video(window)[0]["nb_frames"] == "90"
    with pytest.raises(ValueError, match="within the source"):
        prepare_remake_source(
            source, tmp_path / "outside.mp4", width=480, height=640, start_seconds=4
        )


def test_long_prefix_checks_only_its_consumed_picture_clock(tmp_path):
    source, irregular = tmp_path / "source.mp4", tmp_path / "irregular.mp4"
    encode(
        source,
        "-f",
        "lavfi",
        "-i",
        "color=s=96x64:r=24:d=20",
        "-g",
        "24",
        "-bf",
        "0",
        "-c:v",
        "libx264",
    )
    encode(
        irregular,
        "-i",
        str(source),
        "-c",
        "copy",
        "-bsf:v",
        "setts=pts='if(eq(N,390),PTS+96,PTS)'",
    )
    assert probe_normalized_video(irregular, history_interval=(30, 17))[0]["nb_frames"] == "480"
    with pytest.raises(ValueError, match="presentation timestamps"):
        probe_normalized_video(irregular, history_interval=(380, 34))


def packet_data(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-f",
            "data",
            "-",
        ]
    )


def test_whole_authenticated_master_retains_aac_under_model_padding(tmp_path):
    from vflash.media.remake_footage import finish_window, prepare_window

    source, other = tmp_path / "body.mp4", tmp_path / "other.mp4"
    for file, tone in ((source, 500), (other, 700)):
        encode(
            file,
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x96:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={tone}:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
        )
    paired = tmp_path / "paired"
    receipt = prepare_window(source, paired, width=480, height=480)
    assert receipt["padding_frames"] == 42 and receipt.get("original_aac_source_sha256")
    model = tmp_path / "silent.mp4"
    encode(model, "-i", str(paired / "window.mp4"), "-an", "-c:v", "copy")
    delivery = tmp_path / "done.mp4"
    with pytest.raises(ValueError, match="exact source window"):
        finish_window(model, delivery, receipt, other)
    with pytest.raises(ValueError, match="whole"):
        finish_window(model, delivery, dict(receipt, source_start_seconds=1), source)
    assert not delivery.exists()
    assert (
        finish_window(model, delivery, receipt, source)["audio_delivery"] == "source_aac_copy"
    )
    assert packet_data(source) == packet_data(delivery)
    video, audio = probe_normalized_video(delivery)
    assert int(video["nb_frames"]) == 48 and float(audio[0]["duration"]) == 2
    assert (
        finish_window(model, tmp_path / "normalized.mp4", receipt, paired / "window.mp4")[
            "frames"
        ]
        == 48
    )
    # A sub-frame trim still rounds to the same picture count. Its audio must stop earlier.
    cut = prepare_window(source, tmp_path / "cut", width=480, height=480, duration="1.996")
    assert cut["content_frames"] == 48 and "original_aac_source_sha256" not in cut
    with pytest.raises(ValueError, match="exact source window"):
        finish_window(model, tmp_path / "wrong.mp4", cut, source)


def packet_hashes(path, stream):
    rows = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                stream,
                "-show_packets",
                "-show_data_hash",
                "sha256",
                "-show_entries",
                "packet=data_hash",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    return [p["data_hash"] for p in rows["packets"]]


def test_frame_aligned_delivery_reuses_only_the_verified_picture(tmp_path):
    src, model, output, muted = [tmp_path / f"{k}.mp4" for k in ("src", "model", "out", "mute")]
    for path, pitch, color in ((src, 400, "red"), (model, 800, "blue")):
        encode(
            path,
            "-f",
            "lavfi",
            "-i",
            f"color={color}:s=480x480:r=24:d=3.75",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={pitch}:sample_rate=48000:duration=3.75",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-metadata",
            "title=Input note",
        )
    receipt = prepare_remake_source(src, tmp_path / "prep.mp4", width=480, height=480)
    result = finish_remake_window(model, output, receipt, original_audio=src)
    assert result["picture_delivery"] == "model_h264_copy"
    assert result["audio_delivery"] == "source_aac_copy"
    assert packet_hashes(output, "v") == packet_hashes(model, "v") != packet_hashes(src, "v")
    assert packet_hashes(output, "a") == packet_hashes(src, "a") != packet_hashes(model, "a")
    assert b"Input note" not in output.read_bytes()
    silent = {**receipt, "soundtrack": "silent"}
    assert finish_remake_window(model, muted, silent)["picture_delivery"] == "model_h264_copy"
    assert packet_hashes(muted, "v") == packet_hashes(model, "v")
    assert not probe_normalized_video(muted)[1]
    for name, options in (
        ("vertical", {"content_rect": [0, 2, 480, 476]}),
        ("short", {"content_frames": 89, "padding_frames": 1}),
    ):
        record = finish_remake_window(model, tmp_path / (name + ".mp4"), {**silent, **options})
        assert "picture_delivery" not in record


def test_sampling_at_sub_tick_boundaries_does_not_advance_the_picture(tmp_path):
    from vflash.media.remake_window import display_samples

    src = tmp_path / "ramp.mp4"
    encode(
        src,
        "-f",
        "lavfi",
        "-i",
        "nullsrc=s=64x64:r=25:d=2,geq=lum='N*4':cb=128:cr=128",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-video_track_timescale",
        "100",
    )
    for start, first in (("0.039999999999999999999", 0), ("0.04", 1), ("0.04001", 1)):
        import fractions

        end = fractions.Fraction(start) + 1
        clock = display_samples("1/100", start, end)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(src),
                "-vf",
                clock + ",extractplanes=y",
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        pixels = list(raw[::4096])
        assert len(pixels) == 24 and pixels[0] == first * 4
        assert pixels == [
            int((fractions.Fraction(start) + fractions.Fraction(i, 24)) * 25) * 4
            for i in range(24)
        ]


def test_picture_plan_never_copies_partial_or_unverified_sources():
    from vflash.media.remake_window import PicturePart, PicturePlan

    metadata = dict(
        width=480,
        height=480,
        nb_frames="90",
        start_pts=0,
        duration_ts=9000,
        time_base="1/2400",
        r_frame_rate="24/1",
        avg_frame_rate="24/1",
        codec_name="h264",
        pix_fmt="yuv420p",
    )
    pick = PicturePart.select(1, metadata, length=90)
    assert not PicturePlan.compose([pick], (480, 480)).packet_copy
    assert PicturePlan.compose([pick], (480, 480), copy_verified=True).mapping == "1:v:0"
    assert not PicturePlan.compose([pick, pick], (480, 480), copy_verified=True).packet_copy
    for changes in (dict(duration_ts=9001), dict(pix_fmt="yuv444p"), dict(start_pts=1)):
        assert not PicturePart.select(1, metadata | changes, length=90).copyable
    with pytest.raises(ValueError, match="crop"):
        PicturePart.select(0, metadata, length=90, crop=(1, 0, 1, 0))
    with pytest.raises(ValueError, match="frame"):
        PicturePart.select(1, metadata, length=89, bounds=(1, 91))
