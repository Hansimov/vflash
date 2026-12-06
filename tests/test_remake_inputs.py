import subprocess
from dataclasses import replace
from itertools import pairwise

import pytest
from PIL import Image

from vflash.pipeline.remake import RemakePrefix, RemakeReference, RemakeRequest, remake_graph


@pytest.fixture
def remake_request(tmp_path):
    source, picture = tmp_path / "source.mp4", tmp_path / "target.png"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=832x480:rate=24",
            "-frames:v",
            "90",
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
    Image.new("RGB", (832, 480), "green").save(picture)
    return RemakeRequest(
        source,
        "Apply <Picture 1> to <Video 1>.",
        "edit",
        90,
        832,
        480,
        (RemakeReference(picture, 12),),
        "preserve",
    )


def test_reference_pin_and_generated_prefix_have_distinct_condition_roles(
    tmp_path, remake_request
):
    base = remake_graph(remake_request, input_directory=tmp_path, output_prefix="test/edit")
    assert base["11"]["inputs"]["pins"] == "12"
    assert base["11"]["inputs"]["ref_1"] == ["9", 0]
    assert base["11"]["inputs"]["source"] == ["8", 0]
    with pytest.raises(ValueError, match="clean generated history"):
        replace(remake_request, prefix=RemakePrefix(remake_request.source, 0, 17))
    continued = replace(
        remake_request,
        references=(RemakeReference(remake_request.references[0].path),),
        prefix=RemakePrefix(remake_request.source, 73, 17),
    )
    graph = remake_graph(continued, input_directory=tmp_path, output_prefix="test/continuation")
    assert graph["11"]["inputs"]["pins"] == ""
    assert graph["23"]["inputs"]["prefix_at"] == 73
    assert graph["23"]["inputs"]["prefix_frames"] == 17
    assert graph["16"]["inputs"]["latent_image"] == ["23", 0]
    with pytest.raises(ValueError, match="complete history interval"):
        remake_graph(
            replace(continued, prefix=RemakePrefix(remake_request.source, 74, 17)),
            input_directory=tmp_path,
            output_prefix="test/short",
        )


def test_wrong_clock_canvas_and_pin_geometry_fail_before_execution(tmp_path, remake_request):
    for changed in [replace(remake_request, width=864), replace(remake_request, frames=107)]:
        with pytest.raises(ValueError):
            remake_graph(changed, input_directory=tmp_path, output_prefix="test/mismatch")
    Image.new("RGB", (480, 832), "green").save(remake_request.references[0].path)
    with pytest.raises(ValueError, match="pins cannot stretch"):
        remake_graph(remake_request, input_directory=tmp_path, output_prefix="test/stretch")
    with pytest.raises(ValueError, match="not supplied"):
        replace(remake_request, prompt="Use <Picture 2>")


def test_independent_appearance_can_follow_a_timed_scene(tmp_path, remake_request):
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (480, 640), "blue").save(portrait)
    mixed = replace(
        remake_request,
        references=(*remake_request.references, RemakeReference(portrait)),
        keyframe_until=0.5,
    )
    graph = remake_graph(mixed, input_directory=tmp_path, output_prefix="mixed")
    conditioning = graph["11"]
    assert conditioning["class_type"] == "VFlashRemakeCanvas"
    assert conditioning["inputs"]["pins"] == ""
    assert (
        conditioning["inputs"]["reference_frames"] == f"{remake_request.references[0].frame},-"
    )
    assert graph["3"]["inputs"]["keyframe_until"] == 0.5
    with pytest.raises(ValueError, match="cutoff"):
        replace(mixed, keyframe_until=float("nan"))


def test_silent_graph_preserves_owned_paths(tmp_path, remake_request):
    graph = remake_graph(
        replace(remake_request, soundtrack="silent"),
        input_directory=tmp_path,
        output_prefix="test/silent",
    )
    assert "audio" not in graph["11"]["inputs"]
    assert "audio" not in graph["19"]["inputs"] and "18" not in graph
    with pytest.raises(ValueError, match="relative output prefix"):
        remake_graph(remake_request, input_directory=tmp_path, output_prefix="../another-owner")
    link = tmp_path / "alias.mp4"
    link.symlink_to(remake_request.source)
    with pytest.raises(ValueError, match="regular files"):
        remake_graph(
            replace(remake_request, source=link),
            input_directory=tmp_path,
            output_prefix="test/symlink",
        )


def test_unpinned_reference_requires_prepared_grid_instead_of_implicit_stretch(
    tmp_path,
    remake_request,
):
    picture = remake_request.references[0].path
    Image.new("RGB", (1024, 1536), "green").save(picture)
    appearance = replace(remake_request, references=(RemakeReference(picture),))
    with pytest.raises(ValueError, match="Prepare reference geometry"):
        remake_graph(appearance, input_directory=tmp_path, output_prefix="test/appearance")
    Image.new("RGB", (480, 736), "green").save(picture)
    graph = remake_graph(appearance, input_directory=tmp_path, output_prefix="test/appearance")
    assert graph["11"]["inputs"]["pins"] == ""
    assert graph["11"]["inputs"]["ref_1"] == ["9", 0]


def test_reference_attention_is_an_explicit_recipe_choice(tmp_path, remake_request):
    dense = remake_graph(remake_request, input_directory=tmp_path, output_prefix="test/edit")
    sparse = remake_graph(
        replace(remake_request, attention="veda-r2va"),
        input_directory=tmp_path,
        output_prefix="test/edit",
    )
    assert "30" not in dense
    assert sparse["30"]["inputs"]["predictor"] == "minimax_h3_r2va_veda_preview_fp8.safetensors"
    assert sparse["30"]["inputs"]["generated_sparsity"] == "trained"
    assert sparse["30"]["inputs"]["reference_sparsity"] == "trained"
    assert sparse["13"]["inputs"]["model"] == ["30", 0]
    del sparse["30"]
    sparse["13"]["inputs"]["model"] = ["3", 0]
    assert sparse == dense
    with pytest.raises(ValueError):
        replace(remake_request, attention="implicit")


@pytest.mark.parametrize("mode", ["edit", "swap"])
def test_distillation_adds_only_turbo_delta_to_existing_task_weights(
    tmp_path,
    remake_request,
    mode,
):
    request = replace(remake_request, mode=mode, attention="veda-r2va")
    original = remake_graph(request, input_directory=tmp_path, output_prefix="test/edit")
    candidate = remake_graph(
        replace(request, distillation="fl2v-v1.2-4step"),
        input_directory=tmp_path,
        output_prefix="test/edit",
    )
    assert candidate["1"] == original["1"]
    assert candidate["24"]["inputs"]["model"] == ["1", 0]
    assert candidate["24"]["inputs"]["lora_name"].startswith("minimax_h3_fl2v_turbo_")
    assert candidate["24"]["class_type"] == "LoraLoaderBypassModelOnly"
    assert candidate["3"]["inputs"]["model"] == ["24", 0]
    assert candidate["30"]["inputs"]["model"] == ["3", 0]
    sigmas = [float(value) for value in candidate["15"]["inputs"]["sigmas"].split(",")]
    assert len(sigmas) - 1 == 4 and sigmas[0] == 1 and sigmas[-1] == 0
    assert all(left > right for left, right in pairwise(sigmas))
    del candidate["24"]
    candidate["3"] = original["3"]
    candidate["15"] = original["15"]
    assert candidate == original
    with pytest.raises(ValueError):
        replace(request, distillation="implicit")


def test_source_mask_keeps_reference_roles_and_binds_owned_exact_canvas(
    tmp_path,
    remake_request,
):
    mask = tmp_path / "mask.png"
    Image.new("RGB", (832, 480), "white").save(mask)
    request = replace(remake_request, source_mask=mask)
    original = remake_graph(remake_request, input_directory=tmp_path, output_prefix="test/edit")
    graph = remake_graph(request, input_directory=tmp_path, output_prefix="test/edit")
    assert graph["11"] == original["11"]  # The mask is not a new picture reference.
    assert graph["12"] == original["12"]  # Preserve the original random-noise stream.
    assert graph["26"]["inputs"]["latent"] == ["11", 1]
    assert graph["16"]["inputs"]["latent_image"] == ["26", 0]
    continued = replace(
        request,
        references=(RemakeReference(request.references[0].path),),
        prefix=RemakePrefix(request.source, 0, 17),
    )
    graph = remake_graph(continued, input_directory=tmp_path, output_prefix="test/continued")
    assert graph["26"]["inputs"]["latent"] == ["23", 0]
    Image.new("RGB", (416, 240), "white").save(mask)
    with pytest.raises(ValueError, match="match the prepared canvas"):
        remake_graph(request, input_directory=tmp_path, output_prefix="test/mismatch")


def test_prepared_text_binds_exact_segment_order_and_owned_file(
    tmp_path, remake_request, monkeypatch
):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vflash.pipeline.remake_text import (
        VFlashRemakePreparedText,
        prepare_remake_text,
        text_segments,
    )

    seen = []

    class Clip:
        def tokenize(self, segment):
            seen.append(segment)
            return {"qwen3vl_32b": [[len(seen)]]}

        def encode_from_tokens_scheduled(self, tokens):
            assert tokens == {"qwen3vl_32b": [list(range(1, len(seen) + 1))]}
            return [
                [
                    torch.ones((1, len(seen), 5120)),
                    {"minimax_token_tags": torch.arange(len(seen)), "pooled_output": None},
                ]
            ]

    path = tmp_path / "prepared.safetensors"
    kwargs = dict(prompt=remake_request.prompt, frames=90, references=1, destination=path)
    prepared = prepare_remake_text(Clip(), **kwargs)
    assert seen == [
        "<Video 1>: ",
        "<0.2 seconds>",
        "<1.2 seconds>",
        "<2.2 seconds>",
        "<3.2 seconds>",
        "<Picture 1>: ",
        remake_request.prompt,
    ]
    assert text_segments("sample", 107, 2)[-4:] == [
        "<4.0 seconds>",
        "<Picture 1>: ",
        "<Picture 2>: ",
        "sample",
    ]
    graph = remake_graph(
        replace(remake_request, prepared_text=prepared),
        input_directory=tmp_path,
        output_prefix="case/prepared",
    )
    assert graph["4"]["class_type"] == "VFlashRemakePreparedText"
    monkeypatch.setitem(
        sys.modules, "folder_paths", SimpleNamespace(get_input_directory=lambda: tmp_path)
    )
    node = VFlashRemakePreparedText()
    (clip,) = node.load(**graph["4"]["inputs"])
    cond, extra = clip.encode_from_tokens_scheduled({"qwen3vl_32b": [seen]})[0]
    assert torch.all(cond == 1) and extra["minimax_token_tags"].tolist() == list(
        range(len(seen))
    )
    with pytest.raises(ValueError, match="does not match"):
        clip.encode_from_tokens_scheduled({"qwen3vl_32b": [[*seen[:-1], "different"]]})
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="content differs"):
        node.load(**graph["4"]["inputs"])


def test_phone_reference_uses_display_orientation_and_requires_a_still(
    tmp_path, remake_request
):
    picture = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (480, 832), "green").save(picture, exif=exif)
    pinned = replace(remake_request, references=(RemakeReference(picture, 12),))
    assert (
        remake_graph(pinned, input_directory=tmp_path, output_prefix="phone")["11"]["inputs"][
            "pins"
        ]
        == "12"
    )
    animated = tmp_path / "animation.png"
    Image.new("RGB", (832, 480), "green").save(
        animated, save_all=True, append_images=[Image.new("RGB", (832, 480), "blue")]
    )
    with pytest.raises(ValueError, match="one still"):
        remake_graph(
            replace(pinned, references=(RemakeReference(animated, 12),)),
            input_directory=tmp_path,
            output_prefix="animation",
        )


def test_recorded_audio_conditions_picture_only_output(tmp_path, remake_request):
    import wave

    recording = tmp_path / "voice.wav"
    with wave.open(str(recording), "wb") as wav:
        wav.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(64000))
    request = replace(remake_request, audio_condition=recording, soundtrack="silent")
    graph = remake_graph(request, input_directory=tmp_path, output_prefix="speech")
    assert graph["35"] == {"class_type": "LoadAudio", "inputs": {"audio": "voice.wav"}}
    assert graph["11"]["inputs"]["audio"] == ["35", 0]
    assert "18" not in graph and "audio" not in graph["19"]["inputs"]
    from vflash.pipeline.remake_execution import _input_identities

    assert _input_identities(request)[-1]["path"] == str(recording)
    with pytest.raises(ValueError, match="no recorded performance"):
        remake_graph(
            replace(request, audio_condition="source"),
            input_directory=tmp_path,
            output_prefix="speech",
        )


def test_observed_action_points_use_their_own_shot_and_clock(remake_request, tmp_path):
    from vflash.pipeline.remake import RemakeMotionCue

    prompt = (
        "detailed_description:\n[Shot 1] A wide view.\n[Shot 2] The hand returns."
        "\n\noverall_soundscape:\nRoom sound."
    )
    cues = (
        RemakeMotionCue(48, "Fingertips reach the rim.", shot=2),
        RemakeMotionCue(6, "The hand enters at screen left."),
    )
    request = replace(remake_request, prompt=prompt, motion_cues=cues)
    graph = remake_graph(request, input_directory=tmp_path, output_prefix="motion")
    actual = graph["11"]["inputs"]["prompt"]
    assert actual.index("00:00.250") < actual.index("[Shot 2]") < actual.index("00:02.000")
    with pytest.raises(ValueError, match="observations"):
        replace(request, motion_cues=(RemakeMotionCue(request.frames, "Too late."),))
