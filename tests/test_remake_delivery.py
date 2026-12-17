"""The sampler owns the complete latent. Only the decoder sees a prefix."""

from types import SimpleNamespace

import pytest

from vflash.pipeline.remake_delivery import DecodeSpan, VFlashRemakeDecodePrefix


def test_overlap_owns_the_first_five_frames_of_the_next_chunk():
    for model in range(90, 346, 17):
        for active in range(1, model + 1):
            plan = DecodeSpan(model, active)
            assert active <= plan.decoded_frames <= model
            assert 7 <= plan.tokens <= (model - 5) // 17 * 5 + 2
            if plan.decoded_frames < model:
                assert plan.decoded_frames - 22 < active <= plan.decoded_frames - 5
    assert [DecodeSpan(90, k).tokens for k in (17, 18, 34, 35, 39, 51, 52, 68, 69, 90)] == [
        7,
        12,
        12,
        17,
        17,
        17,
        22,
        22,
        27,
        27,
    ]
    for pair in ((90, True), (90, 0), (90, 91), (89, 17), (346, 6)):
        with pytest.raises(ValueError):
            DecodeSpan(*pair)


def test_joint_latent_preserves_stored_video_and_audio_and_unknown_vaes():
    torch = pytest.importorskip("torch")
    model = type("MiniMaxH3VideoVAE", (), {"__module__": "comfy.ldm.minimax.vae"})()
    model.clip_length, model.token_drop, model.vae_ratio_t = 17, 3, 4
    model.frame_pre_padding, model.frame_overlap = 3, 5
    model.tokens_chunk_size, model.token_overlap = 5, 2
    vae = SimpleNamespace(first_stage_model=model)
    video = torch.randn(1, 24, 27, 2, 3)
    audio = torch.randn(1, 5, 12)
    samples = {
        "samples": SimpleNamespace(is_nested=True, unbind=lambda: (video, audio)),
        "noise_mask": object(),
    }
    run = VFlashRemakeDecodePrefix().run
    for inp in (samples, {"samples": video}):
        assert run(inp, vae, 90, 69)[0] is inp
        assert run(inp, None, 90, 39)[0] is inp
        (cropped,) = run(inp, vae, 90, 39)
        assert list(cropped) == ["samples"]
        assert torch.equal(cropped["samples"], video[:, :, :17])
        assert cropped["samples"].data_ptr() == video.data_ptr()
    assert samples["samples"].unbind()[1] is audio and video.size(2) == 27
    for tensor in (video[:, :, :22], video[:, :, 0], video.expand(2, -1, -1, -1, -1)):
        inp = {"samples": tensor}
        assert run(inp, vae, 90, 39)[0] is inp
    model.token_overlap = 1
    assert run(samples, vae, 90, 39)[0] is samples


def test_runtime_encoder_tags_and_order():
    torch = pytest.importorskip("torch")
    av = pytest.importorskip("av")
    from vflash.pipeline.remake_delivery import encode_detail

    image = torch.linspace(0, 1, 9)[:, None, None, None].expand(9, 32, 66, 3)
    with av.open(encode_detail(image)) as clip:
        (video,) = clip.streams
        assert video.codec_context.name == "h264" and video.average_rate == 24
        frames = list(clip.decode(video))
        assert len(frames) == 9
        assert (frames[0].width, frames[0].height) == (66, 32)
        assert [round(f.pts * f.time_base * 24) for f in frames] == list(range(9))
        assert (
            video.color_primaries,
            video.color_trc,
            video.colorspace,
            video.color_range,
        ) == (1, 13, 1, 1)
        assert frames[0].to_ndarray().mean() < frames[-1].to_ndarray().mean()
