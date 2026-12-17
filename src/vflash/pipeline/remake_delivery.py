"""Terminal H3 video processing. No changes to the denoiser, references or audio."""

import io
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeSpan:
    """Temporal extent of a standalone H3 take, before its final frame trim."""

    model_frames: int
    visible_frames: int

    def __post_init__(self):
        if (
            type(self.model_frames) is not int
            or type(self.visible_frames) is not int
            or not 90 <= self.model_frames <= 345
            or (self.model_frames - 5) % 17
            or not 1 <= self.visible_frames <= self.model_frames
        ):
            raise ValueError("Expected a visible prefix of a complete H3 window")

    @property
    def full_chunks(self):
        return (self.model_frames - 5) // 17

    @property
    def chunks(self):
        # The final five frames of a shorter decode are *unblended*. They
        # cannot replace any part of a subsequent chunk of a longer decode.
        return min(self.full_chunks, (self.visible_frames + 16) // 17)

    @property
    def tokens(self):
        return 5 * self.chunks + 2

    @property
    def decoded_frames(self):
        return 17 * self.chunks + 5


# This contract is specific to the pinned temporal VAE. Let the normal decoder
# handle alternate models or unfamiliar layouts without slicing their inputs.
_TEMPORAL = {
    "clip_length": 17,
    "tokens_chunk_size": 5,
    "token_overlap": 2,
    "frame_overlap": 5,
    "frame_pre_padding": 3,
    "token_drop": 3,
    "vae_ratio_t": 4,
}


class VFlashRemakeDecodePrefix:
    CATEGORY = "vflash/remake"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "model_frames": ("INT", {"min": 90, "max": 345}),
                "visible_frames": ("INT", {"min": 1, "max": 345}),
            }
        }

    def run(self, samples, vae, model_frames, visible_frames):
        span = DecodeSpan(model_frames, visible_frames)
        model = getattr(vae, "first_stage_model", None)
        if (
            span.chunks == span.full_chunks
            or type(model).__module__ != "comfy.ldm.minimax.vae"
            or type(model).__name__ != "MiniMaxH3VideoVAE"
            or any(getattr(model, k, None) != v for k, v in _TEMPORAL.items())
        ):
            return (samples,)
        # VAEDecode consumes just the first (video) member of a joint sample.
        # Leave all masks, the complete latent and any audio on the original edge.
        video = samples["samples"]
        if video.is_nested:
            video = video.unbind()[0]
        if video.ndim != 5 or tuple(video.shape[:3]) != (1, 24, 5 * span.full_chunks + 2):
            return (samples,)
        return ({"samples": video[:, :, : span.tokens]},)


def _srgb(target):
    # FFmpeg's BT.709 primaries and matrix, IEC 61966-2-1 transfer, limited-range YUV.
    target.color_primaries = 1
    target.colorspace = 1
    target.color_trc = 13
    target.color_range = 1


def encode_detail(images):
    """Encode a silent 24 Hz sRGB batch once using the runtime's PyAV installation."""
    import av

    if (
        images.ndim != 4
        or images.shape[-1] != 3
        or not 1 <= images.shape[0] <= 345
        or any(n < 2 or n % 2 for n in images.shape[1:3])
    ):
        raise ValueError("Expected a nonempty, even-sized RGB frame batch")
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=24)
        stream.height, stream.width = images.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_type = "FRAME"
        stream.codec_context.thread_count = 8
        stream.options = {
            "crf": "17",
            "preset": "fast",
            "x264-params": "sliced-threads=0:lookahead-threads=1:sync-lookahead=0",
        }
        _srgb(stream.codec_context)
        for i, picture in enumerate(images):
            rgb = (picture * 255).clamp(0, 255).byte().cpu().numpy()
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace=1)
            _srgb(frame)
            frame.pts = i
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    buffer.seek(0)
    return buffer


class VFlashRemakeDetailVideo:
    CATEGORY = "vflash/remake"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    def run(self, images):
        # The original SaveVideo node owns naming, metadata and publication.
        # A matching H.264/MP4 stream is copied without a second encode.
        from comfy_api.latest._input_impl.video_types import VideoFromFile

        return (VideoFromFile(encode_detail(images)),)
