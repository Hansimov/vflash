"""Actual local HTTP and MP4s exercise ownership, never claim model quality."""

import json
import shutil
import socket
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import UUID

import pytest
from PIL import Image

from vflash.cancellation import GenerationCancelled
from vflash.media.remake_window import VisiblePicture
from vflash.pipeline.remake import RemakeReference, RemakeRequest, remake_graph
from vflash.pipeline.remake_execution import (
    LocalRemakeRuntime,
    RemakeExecutionError,
    execute_remake,
    recover_completed_remake,
)


@pytest.fixture
def media(tmp_path):
    inputs, outputs = tmp_path / "input", tmp_path / "output"
    inputs.mkdir()
    outputs.mkdir()
    source = inputs / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=480x480:rate=24",
            "-frames:v",
            "90",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
        timeout=15,
    )
    picture = inputs / "picture.png"
    Image.new("RGB", (480, 480), "green").save(picture)
    request = RemakeRequest(
        source,
        "Apply <Picture 1> to <Video 1>.",
        "edit",
        90,
        480,
        480,
        (RemakeReference(picture, 0),),
        "silent",
    )
    return request, inputs, outputs


@contextmanager
def model_server(media, *, mode="complete"):
    request, _, outputs = media
    state = {"posts": [], "history": {}, "stops": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value, status=200):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/queue":
                self.reply({"queue_running": [], "queue_pending": []})
            else:
                ident = self.path.removeprefix("/history/")
                self.reply(
                    {ident: state["history"][ident]} if ident in state["history"] else {}
                )

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert (
                self.path == "/prompt" and str(UUID(value["prompt_id"])) == value["prompt_id"]
            )
            state["posts"].append(value)
            ident = value["prompt_id"]
            if mode == "rejected":
                self.reply({"error": {"type": "prompt_outputs_failed_validation"}}, 400)
                return
            prefix = Path(value["prompt"]["20"]["inputs"]["filename_prefix"]).parent.as_posix()
            directory = outputs / prefix
            directory.mkdir()
            result = directory / "video_00001_.mp4"
            if mode == "visible":
                picture = request.visible_picture
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(request.source),
                        "-vf",
                        f"crop={picture.width}:{picture.height}:{picture.left}:{picture.top}",
                        "-frames:v",
                        str(picture.frames),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "2",
                        str(result),
                    ],
                    check=True,
                    timeout=20,
                )
            elif mode == "silent_copy":
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(request.source),
                        "-an",
                        "-c:v",
                        "copy",
                        str(result),
                    ],
                    check=True,
                )
            else:
                shutil.copyfile(request.source, result)
            entry = {
                "status": {"status_str": "success"},
                "outputs": {
                    "7": {
                        "images": [{"type": "input", "filename": "source.mp4", "subfolder": ""}]
                    },
                    "20": {
                        "images": [
                            {
                                "type": "output",
                                "filename": result.name,
                                "subfolder": prefix if mode != "foreign" else "other-owner",
                            }
                        ]
                    },
                },
                "prompt": [0, ident, value["prompt"], {}, ["20"]],
            }
            if mode == "wrong_graph":
                entry["prompt"][2]["12"]["inputs"]["seed"] += 1
            if mode != "missing":
                state["history"][ident] = entry
            if mode == "lost_reply":
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
            else:
                self.reply({"prompt_id": ident})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=lambda: server.serve_forever(poll_interval=0.02), daemon=True
    )
    thread.start()

    def stop():
        state["stops"] += 1
        return True

    try:
        yield LocalRemakeRuntime(f"http://127.0.0.1:{server.server_port}"), stop, state
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.mark.parametrize("mode", ["complete", "lost_reply"])
def test_single_submission_recovers_lost_reply_and_only_publishes_real_output(
    tmp_path,
    media,
    mode,
):
    request, inputs, outputs = media
    with model_server(media, mode=mode) as (runtime, stop, server):
        result = execute_remake(
            request,
            input_directory=inputs,
            output_directory=outputs,
            execution_directory=tmp_path / "execution",
            runtime=runtime,
            stop_runtime=stop,
            timeout_seconds=5,
        )
        assert result["media"]["frames"] == 90 and not result["media"]["has_audio"]
        assert Path(result["artifact"]).read_bytes() == request.source.read_bytes()
        assert len(server["posts"]) == 1 and server["stops"] == 0
        journal = json.loads((tmp_path / "execution/execution.json").read_text())
        assert journal["status"] == "completed" and journal["submission_count"] == 1
        assert journal["submission_response"] == (
            "lost_or_invalid" if mode == "lost_reply" else "accepted"
        )
        with pytest.raises(ValueError, match="fresh"):
            execute_remake(
                request,
                input_directory=inputs,
                output_directory=outputs,
                execution_directory=tmp_path / "execution",
                runtime=runtime,
                stop_runtime=stop,
            )
        assert len(server["posts"]) == 1


@pytest.mark.parametrize("mode", ["rejected", "foreign", "missing", "cancelled", "wrong_graph"])
def test_failed_or_interrupted_original_execution_has_explicit_runtime_ownership(
    tmp_path,
    media,
    mode,
):
    request, inputs, outputs = media
    with model_server(media, mode=mode) as (runtime, stop, server):
        expected = (
            TimeoutError
            if mode == "missing"
            else (GenerationCancelled if mode == "cancelled" else RemakeExecutionError)
        )
        with pytest.raises(expected):
            execute_remake(
                request,
                input_directory=inputs,
                output_directory=outputs,
                execution_directory=tmp_path / "execution",
                runtime=runtime,
                stop_runtime=stop,
                timeout_seconds=1,
                cancel_check=lambda: mode == "cancelled" and bool(server["posts"]),
            )
        journal = json.loads((tmp_path / "execution/execution.json").read_text())
        assert len(server["posts"]) == 1
        assert journal["status"] == ("rejected" if mode == "rejected" else "interrupted")
        assert server["stops"] == (0 if mode == "rejected" else 1)
        if mode != "rejected":
            assert journal["runtime_stop"] == "confirmed"


def test_runtime_rejects_foreign_endpoint_and_concurrent_lane(tmp_path, media):
    for endpoint in [
        "http://example.com:8188",
        "http://127.0.0.1:8188/other",
        "http://127.0.0.1:0",
    ]:
        with pytest.raises(ValueError):
            LocalRemakeRuntime(endpoint)
    request, inputs, outputs = media
    with model_server(media) as (runtime, stop, server), runtime.lane:
        with pytest.raises(ValueError, match="available"):
            execute_remake(
                request,
                input_directory=inputs,
                output_directory=outputs,
                execution_directory=tmp_path / "execution",
                runtime=runtime,
                stop_runtime=stop,
            )
        assert not server["posts"] and not (tmp_path / "execution").exists()


def test_unconfirmed_runtime_stop_is_recorded_without_hiding_original_timeout(tmp_path, media):
    request, inputs, outputs = media
    with model_server(media, mode="missing") as (runtime, _, server):
        with pytest.raises(TimeoutError):
            execute_remake(
                request,
                input_directory=inputs,
                output_directory=outputs,
                execution_directory=tmp_path / "execution",
                runtime=runtime,
                stop_runtime=lambda: False,
                timeout_seconds=0.5,
            )
        journal = json.loads((tmp_path / "execution/execution.json").read_text())
        assert journal["runtime_stop"] == "needs_reconciliation"
        assert journal["error_type"] == "TimeoutError" and len(server["posts"]) == 1


@pytest.mark.parametrize(
    "change", [None, "input", "mask", "artifact", "seed", "history", "unknown"]
)
def test_completed_recovery_is_offline_and_checks_original_evidence(tmp_path, media, change):
    request, inputs, outputs = media
    if change == "mask":
        mask = inputs / "source-mask.png"
        Image.new("RGB", (480, 480), "white").save(mask)
        request = replace(request, source_mask=mask)
    directory = tmp_path / "execution"
    options = dict(
        input_directory=inputs, output_directory=outputs, execution_directory=directory
    )
    with model_server(media, mode="lost_reply") as (runtime, stop, server):
        result = execute_remake(request, **options, runtime=runtime, stop_runtime=stop)
    # The server is gone. Recovery has no transport argument and cannot submit work.
    if change == "input":
        request.references[0].path.touch()
    elif change == "mask":
        request.source_mask.touch()
    elif change == "artifact":
        Path(result["artifact"]).touch()
    elif change == "seed":
        request = replace(request, seed=request.seed + 1)
    elif change in {"history", "unknown"}:
        path = directory / ("history.json" if change == "history" else "execution.json")
        value = json.loads(path.read_text())
        if change == "history":
            value["prompt"][2]["12"]["inputs"]["seed"] += 1
        else:
            value["status"] = "interrupted"
        path.write_text(json.dumps(value))
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    if change:
        with pytest.raises(RemakeExecutionError):
            recover_completed_remake(request, **options)
    else:
        assert recover_completed_remake(request, **options) == result
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    assert len(server["posts"]) == 1 and server["stops"] == 0


def test_journal_update_survives_scratch_file_from_interrupted_writer(tmp_path):
    from vflash.pipeline.remake_execution import _save

    receipt = tmp_path / "execution.json"
    scratch = receipt.with_suffix(".tmp")
    scratch.write_bytes(b"interrupted")
    _save(receipt, {"status": "submitted"})
    _save(receipt, {"status": "completed"})
    assert json.loads(receipt.read_bytes()) == {"status": "completed"}
    assert scratch.read_bytes() == b"interrupted"
    assert receipt.stat().st_mode & 0o777 == 0o600


def test_completed_preserve_graph_requires_an_audio_stream(tmp_path, media):
    request, inputs, outputs = media
    with (
        model_server(media) as (runtime, stop, state),
        pytest.raises(RemakeExecutionError, match="media contract"),
    ):
        execute_remake(
            replace(request, soundtrack="preserve"),
            input_directory=inputs,
            output_directory=outputs,
            execution_directory=tmp_path / "execution",
            runtime=runtime,
            stop_runtime=stop,
            timeout_seconds=5,
        )
    assert len(state["posts"]) == state["stops"] == 1


def test_source_with_anamorphic_pixels_is_rejected_before_submission(tmp_path, media):
    request, inputs, outputs = media
    anamorphic = inputs / "anamorphic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(request.source),
            "-c",
            "copy",
            "-bsf:v",
            "h264_metadata=sample_aspect_ratio=2/1",
            "-aspect",
            "2:1",
            str(anamorphic),
        ],
        check=True,
        timeout=10,
    )
    with (
        model_server(media) as (runtime, stop, state),
        pytest.raises(ValueError, match="pixel aspect"),
    ):
        execute_remake(
            replace(request, source=anamorphic),
            input_directory=inputs,
            output_directory=outputs,
            execution_directory=tmp_path / "execution",
            runtime=runtime,
            stop_runtime=stop,
            timeout_seconds=5,
        )
    assert not state["posts"] and not state["stops"]


def test_average_rate_cannot_hide_a_displaced_presentation_frame(tmp_path):
    import shutil
    import subprocess

    from vflash.media.probe import probe_normalized_video

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg media tools required")
    source = tmp_path / "constant.mp4"
    jitter = tmp_path / "irregular.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=96x64:r=24",
            "-t",
            "4",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-threads",
            "1",
            str(source),
        ],
        check=True,
    )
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
            "setts=pts='if(eq(N,21),PTS+96,PTS)'",
            str(jitter),
        ],
        check=True,
    )
    assert probe_normalized_video(source)[0]["nb_frames"] == "96"
    with pytest.raises(ValueError, match="presentation timestamps"):
        probe_normalized_video(jitter)


def test_three_second_example_recovers_offline_and_binds_the_actual_files(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import remake_example as demo

    root = tmp_path / "example"
    demo.prepare(root)
    info = demo.inspect(root)
    assert info["pictures"] == [[f"gold-{n}.png", n] for n in (0, 35, 71)]
    assert (info["visible_frames"], info["model_frames"], info["padding"]) == (72, 90, 18)
    request, paths, _ = demo.example(root)
    media = request, paths["input_directory"], paths["output_directory"]
    with model_server(media, mode="silent_copy") as (runtime, stop, state):
        result = demo.run(root, runtime=runtime, stop_runtime=stop)
        assert len(state["posts"]) == 1 and not result["media"]["has_audio"]
        graph = state["posts"][0]["prompt"]
        assert graph["11"]["inputs"]["pins"] == "0, 35, 71"
        assert "audio" not in graph["11"]["inputs"]
    delivery = root / "delivered.mp4"
    demo.recover(root, delivery)
    from vflash.media.probe import probe_normalized_video

    video, audio = probe_normalized_video(delivery)
    assert int(video["nb_frames"]) == 72 and audio
    with pytest.raises(FileExistsError):
        demo.prepare(root)
    with pytest.raises(ValueError, match="new MP4"):
        demo.recover(root, delivery)
    for source in (request.references[1].path, request.source):
        original = source.read_bytes()
        source.write_bytes(original + b"x")
        with pytest.raises((ValueError, RemakeExecutionError)):
            demo.recover(root, root / "other.mp4")
        source.write_bytes(original)
    assert not (root / "other.mp4").exists()


def test_visible_picture_owns_only_the_saved_shape_and_recovery(tmp_path, media):
    base, inputs, outputs = media
    crop = VisiblePicture(470, 476, 73, left=4, top=2)
    request = replace(base, visible_picture=crop)
    options = dict(
        input_directory=inputs, output_directory=outputs, execution_directory=tmp_path / "run"
    )
    with model_server((request, inputs, outputs), mode="visible") as (runtime, stop, state):
        saved = execute_remake(request, runtime=runtime, stop_runtime=stop, **options)
        assert (
            saved["media"]["width"],
            saved["media"]["height"],
            saved["media"]["frames"],
        ) == crop.shape
        graph = state["posts"][0]["prompt"]
        assert graph["11"]["inputs"]["frames"] == 90
        assert graph["40"]["inputs"] == {
            "image": ["17", 0],
            "crop_region": {"x": 4, "y": 2, "width": 470, "height": 476},
        }
        assert graph["41"]["inputs"] == {"image": ["40", 0], "batch_index": 0, "length": 73}
        assert graph["19"]["inputs"]["images"] == ["41", 0]
    assert recover_completed_remake(request, **options)["artifact"] == saved["artifact"]
    for variant in (base, replace(request, visible_picture=replace(crop, left=6))):
        with pytest.raises(RemakeExecutionError, match="graph"):
            recover_completed_remake(variant, **options)


def test_visible_picture_rejects_full_take_and_incompatible_bindings(tmp_path, media):
    base, inputs, outputs = media
    for args in [
        (471, 480, 60),
        (480, 480, 91),
        (478, 480, 90, 4),
        (480, 480, False),
        (480, 0, 90),
    ]:
        with pytest.raises(ValueError):
            replace(base, visible_picture=VisiblePicture(*args))
    crop = VisiblePicture(480, 480, 60)
    with pytest.raises(ValueError):
        replace(base, visible_picture=crop, soundtrack="preserve")
    with pytest.raises(ValueError):
        replace(base, visible_picture=crop, references=(replace(base.references[0], frame=60),))
    request = replace(base, visible_picture=crop)
    graph = remake_graph(request, input_directory=inputs, output_prefix="preview")
    assert "40" not in graph and graph["41"]["inputs"]["image"] == ["17", 0]
    with (
        model_server(media) as (runtime, stop, _),
        pytest.raises(RemakeExecutionError, match="media contract"),
    ):
        execute_remake(
            request,
            input_directory=inputs,
            output_directory=outputs,
            execution_directory=tmp_path / "bad",
            runtime=runtime,
            stop_runtime=stop,
        )


def test_finish_visible_picture_keeps_video_packets_and_uses_receipt_audio(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import remake_example as demo

    root = tmp_path / "media"
    demo.prepare(root)
    request, paths, _ = demo.example(root, visible_picture=True)
    assert demo.inspect(root, visible_picture=True)["saved_shape"] == [480, 480, 72]
    args = request, paths["input_directory"], paths["output_directory"]
    with model_server(args, mode="visible") as (runtime, stop, _):
        result = demo.run(root, runtime=runtime, stop_runtime=stop, visible_picture=True)
    output = root / "finish.mp4"
    with pytest.raises(RemakeExecutionError):
        demo.recover(root, output)
    demo.recover(root, output, visible_picture=True)

    def video(path):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-f",
                "data",
                "-",
            ],
            timeout=20,
        )

    assert video(output) == video(result["artifact"])
    from vflash.media.probe import probe_normalized_video

    stream, tracks = probe_normalized_video(output)
    assert int(stream["nb_frames"]) == 72 and len(tracks) == 1


def test_prefix_decode_and_detail_are_independent_and_recover_by_graph(tmp_path, media):
    base, inputs, outputs = media
    view = VisiblePicture(480, 480, 39)
    plain = replace(base, visible_picture=view)
    req = replace(plain, decode_visible_prefix=True, visible_encoding="detail")
    options = dict(
        input_directory=inputs, output_directory=outputs, execution_directory=tmp_path / "run"
    )
    with model_server((req, inputs, outputs), mode="visible") as (runtime, stop, state):
        saved = execute_remake(req, runtime=runtime, stop_runtime=stop, **options)
        graph = state["posts"][0]["prompt"]
        assert graph["11"]["inputs"]["frames"] == 90
        assert graph["42"]["inputs"] == dict(
            samples=["16", 0], vae=["5", 0], model_frames=90, visible_frames=39
        )
        assert graph["17"]["inputs"]["samples"] == ["42", 0]
        assert graph["19"] == {
            "class_type": "VFlashRemakeDetailVideo",
            "inputs": {"images": ["41", 0]},
        }
        assert graph["20"]["class_type"] == "SaveVideo"
    assert recover_completed_remake(req, **options)["artifact"] == saved["artifact"]
    for other in (
        replace(req, visible_encoding="standard"),
        replace(req, decode_visible_prefix=False),
        plain,
    ):
        with pytest.raises(RemakeExecutionError, match="graph"):
            recover_completed_remake(other, **options)
    for bad in (
        dict(decode_visible_prefix=True),
        dict(visible_encoding="detail"),
        dict(visible_encoding="other"),
        dict(decode_visible_prefix=1),
    ):
        with pytest.raises(ValueError):
            replace(base, **bad)
