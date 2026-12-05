from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_remake_inputs import remake_request as remake_request

from vflash.pipeline.remake_canvas import VFlashRemakeCanvas


def test_extended_canvas_reuses_original_conditioning_without_mutating_its_schema(monkeypatch):
    original = {
        "required": {"short_edge": ("INT", {"min": 480, "max": 736}), "ref_1": ("IMAGE",)}
    }
    before = deepcopy(original)
    calls = []

    class Original:
        @classmethod
        def INPUT_TYPES(cls):
            return original

        def run(self, **inputs):
            calls.append(inputs)
            return ("original conditioning", "original latent")

    monkeypatch.setitem(
        __import__("sys").modules,
        "nodes",
        SimpleNamespace(NODE_CLASS_MAPPINGS={"RemakeConditioning": Original}),
    )
    assert VFlashRemakeCanvas.INPUT_TYPES()["required"]["short_edge"][1]["max"] == 1440
    assert original == before
    source, ref = object(), object()
    inputs = dict(source=source, ref_1=ref, short_edge=1088, frames=226, pins="")
    assert VFlashRemakeCanvas().run(**inputs) == ("original conditioning", "original latent")
    assert calls == [inputs]


def test_pinned_reference_shares_only_the_same_image_within_one_request(monkeypatch):
    class Latent(list):
        def clone(self):
            return Latent(self)

    class Encoder:
        def __init__(self):
            self.inputs = []

        def encode(self, pixels):
            self.inputs.append(pixels)
            return Latent([id(pixels)])

    class Original:
        def run(self, vae, source, ref_1, ref_2, pins):
            video = vae.encode(source)
            ref = vae.encode(ref_1)
            other = vae.encode(ref_2)
            return video, ref, other, vae.encode(ref_1), vae.encode(ref_2)

    monkeypatch.setitem(
        __import__("sys").modules,
        "nodes",
        SimpleNamespace(NODE_CLASS_MAPPINGS={"RemakeConditioning": Original}),
    )
    vae = Encoder()
    video = SimpleNamespace(shape=(90, 1088, 1920, 3))
    first = SimpleNamespace(shape=(1, 1088, 1920, 3))
    second = SimpleNamespace(shape=first.shape)
    inputs = dict(vae=vae, source=video, ref_1=first, ref_2=second, pins="0, 89")
    for _ in range(2):
        _, a, b, pinned_a, pinned_b = VFlashRemakeCanvas().run(**inputs)
        assert a == pinned_a and b == pinned_b and a != b
        assert a is not pinned_a and b is not pinned_b
    assert list(map(id, vae.inputs)) == list(map(id, [video, first, second] * 2))


@pytest.mark.parametrize("width,height", [(1920, 1088), (1088, 1920), (1440, 1440)])
def test_two_megapixel_request_keeps_grid_and_reference_contract(remake_request, width, height):
    request = replace(remake_request, width=width, height=height)
    assert (request.width, request.height) == (width, height)
    with pytest.raises(ValueError):
        replace(request, width=width + 1)
    with pytest.raises(ValueError):
        replace(request, references=())


def test_half_size_video_keeps_time_and_full_size_image_pins(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []
    source = torch.arange(5 * 64 * 128 * 3).reshape(5, 64, 128, 3).float()
    picture = source[:1]

    class Encoder:
        def encode(self, pixels):
            calls.append(pixels)
            return torch.zeros(
                1, 24, pixels.shape[0], pixels.shape[1] // 16, pixels.shape[2] // 16
            )

    class Original:
        def run(self, vae, source, ref_1, pins):
            z = vae.encode(source)
            image = vae.encode(ref_1)
            image.add_(2)
            pin = vae.encode(ref_1)
            assert pin.count_nonzero() == 0
            meta = {
                "minimax_refs": [
                    {"kind": "video", "latent": z, "latent_h": 4, "latent_w": 8},
                    {"kind": "image", "latent": image},
                ],
                "minimax_keyframes": [pin],
            }
            return [[None, meta]], "original-target"

    monkeypatch.setattr("vflash.pipeline.remake_canvas.original_conditioning", lambda: Original)
    positive, latent = VFlashRemakeCanvas().run(
        half_size_source_reference=True,
        vae=Encoder(),
        source=source,
        ref_1=picture,
        pins="0",
    )
    assert latent == "original-target" and len(calls) == 2
    pooled = source.reshape(5, 32, 2, 64, 2, 3).mean((2, 4))
    assert torch.equal(calls[0], pooled) and calls[1] is picture
    video, ref = positive[0][1]["minimax_refs"]
    assert (video["latent_h"], video["latent_w"]) == (2, 4)
    assert (
        ref["latent"].shape[-2:] == positive[0][1]["minimax_keyframes"][0].shape[-2:] == (4, 8)
    )


def test_half_size_source_rejects_incompatible_canvas_or_mask(remake_request, tmp_path):
    with pytest.raises(ValueError, match="aligned large edit canvas"):
        replace(remake_request, half_size_source_reference=True)
    request = replace(remake_request, width=1920, height=1088, half_size_source_reference=True)
    with pytest.raises(ValueError, match="aligned large edit canvas"):
        replace(request, source_mask=tmp_path / "mask.png")


def test_selective_pins_reuse_only_the_chosen_full_frame_latents(monkeypatch):
    from types import SimpleNamespace

    from vflash.pipeline import remake_canvas as canvas

    class Latent(list):
        def clone(self):
            return Latent(self)

    old = {
        "minimax_refs": [
            {"kind": "video"},
            *[{"kind": "image", "latent": Latent([n])} for n in range(3)],
        ]
    }

    class Original:
        def run(self, **inputs):
            assert inputs["pins"] == ""
            return [["text", old]], "shared audio and noise"

    monkeypatch.setattr(canvas, "original_conditioning", lambda: Original)
    pixels = SimpleNamespace(shape=(1, 480, 832, 3))
    portrait = SimpleNamespace(shape=(1, 640, 480, 3))
    args = dict(pins="", frames=90, source=pixels, ref_1=pixels, ref_2=portrait, ref_3=pixels)
    positive, latent = canvas.VFlashRemakeCanvas().run(reference_frames="3,-,25", **args)
    keys = positive[0][1]["minimax_keyframes"]
    assert [(r["resolved_frame_index"], r["latent"]) for r in keys] == [(3, [0]), (25, [2])]
    assert latent == "shared audio and noise" and "minimax_keyframes" not in old
    keys[0]["latent"].append(4)
    assert old["minimax_refs"][1]["latent"] == [0]
    with pytest.raises(ValueError, match="canvas"):
        canvas.VFlashRemakeCanvas().run(reference_frames="-,3,25", **args)


@pytest.mark.parametrize("half", [False, True])
def test_prepared_source_reuses_only_exact_normalized_frames_and_vae(monkeypatch, half):
    torch = pytest.importorskip("torch")
    from vflash.pipeline import remake_canvas as canvas

    class Encoder:
        def __init__(self):
            self.calls = []

        def encode(self, pixels):
            self.calls.append(tuple(pixels.shape))
            return pixels[..., 0].unsqueeze(0).unsqueeze(0).clone()

    class Original:
        def run(self, vae, source, ref_1, frames, **kwargs):
            video = vae.encode(source[..., :3][:frames])
            picture = vae.encode(ref_1[..., :3][:1])
            return [
                [
                    None,
                    {
                        "minimax_refs": [
                            {"kind": "video", "latent": video},
                            {"kind": "image", "latent": picture},
                        ]
                    },
                ]
            ], {}

    monkeypatch.setattr(canvas, "original_conditioning", lambda: Original)
    native = Encoder()
    source = torch.rand(6, 64, 64, 4)
    image = source[:1]
    (encoded,) = canvas.VFlashRemakeSourceCache().run(native, source, half_size=half)
    assert native.calls == []

    def render(clip=source, frames=6, vae=native, half_size=half):
        result, _ = canvas.VFlashRemakeCanvas().run(
            vae=vae,
            source=clip,
            ref_1=image,
            frames=frames,
            short_edge=64,
            half_size_source_reference=half_size,
            source_cache=encoded,
        )
        return result[0][1]["minimax_refs"][0]["latent"]

    full_shape = (6, 32 if half else 64, 32 if half else 64, 3)
    first = render()
    reference = first.clone()
    first.fill_(10)
    torch.testing.assert_close(render(), reference, rtol=0, atol=0)
    assert native.calls == [full_shape, (1, 64, 64, 3), (1, 64, 64, 3)]
    assert not torch.equal(render(clip=source + 1), reference)
    assert render(frames=5).shape[2] == 5
    changed_vae = Encoder()
    render(vae=changed_vae)
    assert changed_vae.calls[0] == full_shape
    render(half_size=not half)
    assert native.calls[-2][1] != full_shape[1]


def test_source_encoding_is_a_prompt_independent_graph_dependency(tmp_path, remake_request):
    from vflash.pipeline.remake import remake_graph

    def graph(request):
        return remake_graph(request, input_directory=tmp_path, output_prefix="test/source")

    original = graph(remake_request)
    assert "27" not in original and "source_cache" not in original["11"]["inputs"]
    request = replace(remake_request, reuse_source_encoding=True)
    result = graph(request)
    assert result["27"] == {
        "class_type": "VFlashRemakeSourceCache",
        "inputs": {"vae": ["5", 0], "source": ["8", 0], "half_size": False},
    }
    assert result["11"]["inputs"]["source_cache"] == ["27", 0]
    assert result["27"] == graph(replace(request, prompt="A matte finish."))["27"]
    with pytest.raises(ValueError):
        replace(request, reuse_source_encoding=1)
