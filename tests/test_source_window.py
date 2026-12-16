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
