"""Make a local three-second Remake example and recover an owned execution."""

import argparse
import json
import subprocess
from pathlib import Path

from vflash.media.remake_footage import finish_window, prepare_window, verify_original
from vflash.media.remake_window import Window
from vflash.pipeline.remake import RemakeReference, RemakeRequest, remake_graph
from vflash.pipeline.remake_execution import execute_remake, recover_completed_remake

PINS = (0, 35, 71)
PROMPT = """subject_definitions
<Video 1> shows a red square crossing a dark blue field. <Picture 1>,
<Picture 2> and <Picture 3> show the square in gold at the start, middle and end.
summary
The square follows the original path in gold.
retention_analysis
The square retains its size, straight edges, speed and vertical position.
detailed_description
A locked square frame shows a small gold square on the left. It glides right
through the center in a straight line and comes to rest on the right.
overall_soundscape
A steady pure tone accompanies the motion.
non_diegetic_music
N/A"""


def paint(color):
    return (
        "color=c=0x132742:s=480x480:r=24:d=3[bg];"
        f"color=c={color}:s=60x60:r=24:d=3[box];"
        "[bg][box]overlay=x='32+5*n':y=210:shortest=1"
    )


def prepare(root):
    root.mkdir()
    (root / "output").mkdir()
    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i"]
    source = root / "motion.mp4"
    subprocess.run(
        [
            *ffmpeg,
            paint("red"),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    inputs = root / "input"
    prepare_window(source, inputs, width=480, height=480, duration="3")
    for frame in PINS:
        subprocess.run(
            [
                *ffmpeg,
                paint("gold"),
                "-vf",
                f"select=eq(n\\,{frame})",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(inputs / f"gold-{frame}.png"),
            ],
            check=True,
        )
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")


def example(root, *, visible_picture=False):
    inputs = root / "input"
    receipt = json.loads((inputs / "window.json").read_bytes())
    source = inputs / "window.mp4"
    verify_original(source, receipt)
    request = RemakeRequest(
        source=source,
        prompt=(root / "prompt.txt").read_text(encoding="utf-8"),
        mode="edit",
        width=receipt["width"],
        height=receipt["height"],
        frames=receipt["model_frames"],
        seed=42,
        references=tuple(RemakeReference(inputs / f"gold-{n}.png", n) for n in PINS),
        soundtrack="silent",
        audio_condition=None,
        attention="veda-r2va",
        visible_picture=Window.read(receipt).visible if visible_picture else None,
    )
    paths = dict(
        input_directory=inputs,
        output_directory=root / "output",
        execution_directory=root / "execution",
    )
    return request, paths, receipt


def inspect(root, *, visible_picture=False):
    request, paths, receipt = example(root, visible_picture=visible_picture)
    graph = remake_graph(
        request, input_directory=paths["input_directory"], output_prefix="preview"
    )
    return {
        "canvas": [request.width, request.height],
        "saved_shape": list(request.saved_shape),
        "seed": request.seed,
        "visible_frames": receipt["content_frames"],
        "model_frames": request.frames,
        "padding": request.frames - receipt["content_frames"],
        "pictures": [[ref.path.name, ref.frame] for ref in request.references],
        "model_audio": request.audio_condition,
        "raw_audio": request.soundtrack,
        "delivery_audio": receipt["soundtrack"],
        "graph_nodes": len(graph),
    }


def run(root, *, runtime, stop_runtime, cancel_check=None, visible_picture=False):
    """Use the caller's existing local runtime and its own confirmed stop callback."""
    request, paths, _ = example(root, visible_picture=visible_picture)
    return execute_remake(
        request, **paths, runtime=runtime, stop_runtime=stop_runtime, cancel_check=cancel_check
    )


def recover(root, destination, *, visible_picture=False):
    request, paths, receipt = example(root, visible_picture=visible_picture)
    result = recover_completed_remake(request, **paths)
    finish_window(
        Path(result["artifact"]),
        destination,
        receipt,
        original_audio=request.source,
        visible_picture=visible_picture,
    )
    return {"video": str(destination), "frames": receipt["content_frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "inspect", "recover"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--visible-picture",
        action="store_true",
        help="Save only the active picture in the model graph",
    )
    args = parser.parse_args()
    if args.action == "recover":
        if not args.output:
            parser.error("recover requires a new --output path")
        result = recover(args.directory, args.output, visible_picture=args.visible_picture)
    else:
        if args.action == "prepare":
            prepare(args.directory)
        result = inspect(args.directory, visible_picture=args.visible_picture)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
