"""Prepared canvases and exact VAE reuse through the original Remake conditioning.

The original node owns canvas transforms, noise, pins, text and audio. An image
that it encodes as both a reference and an exact-size pin can share its latent.
The caller owns hardware and complete-output qualification for each geometry.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock
from weakref import ref


def original_conditioning():
    from nodes import NODE_CLASS_MAPPINGS

    return NODE_CLASS_MAPPINGS["RemakeConditioning"]


class _PinnedFrameEncoder:
    """Reuse an identical image tensor only during this conditioning call."""

    def __init__(self, vae):
        self.vae = vae
        self.frames = {}

    def encode(self, pixels):
        if pixels.shape[0] != 1:
            return self.vae.encode(pixels)
        key = id(pixels)
        if key in self.frames:
            # Give each native role independent storage, as with two encodes.
            return self.frames[key][1].clone()
        latent = self.vae.encode(pixels)
        # Retaining the tensor prevents ID reuse for a later resized view.
        # The native reference role may modify its latent before encoding the pin.
        # Keep the cache independent from the tensor handed to that role.
        self.frames[key] = (pixels, latent.clone())
        return latent


class _HalfSizeSourceEncoder:
    def __init__(self, vae):
        self.vae = vae

    def encode(self, pixels):
        if pixels.shape[0] == 1:
            return self.vae.encode(pixels)
        import torch.nn.functional as F

        frames, height, width, channels = pixels.shape
        if height % 64 or width % 64:
            raise ValueError("The source reference must preserve its aspect and 32-pixel grid")
        smaller = pixels.new_empty((frames, height // 2, width // 2, channels))
        for start in range(0, frames, 4):
            chunk = pixels[start : start + 4].movedim(-1, 1)
            smaller[start : start + 4] = F.avg_pool2d(chunk, 2).movedim(1, -1)
        return self.vae.encode(smaller)


class VFlashRemakeSourceCache:
    """Let the owning execution graph cache one exact source video VAE encode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "source": ("IMAGE",),
                "half_size": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("VFLASH_REMAKE_SOURCE",)
    FUNCTION = "run"
    CATEGORY = "Vflash/Remake"

    def run(self, vae, source, half_size=False):
        if source.ndim != 4 or source.shape[0] <= 1 or source.shape[-1] < 3:
            raise ValueError("Provide the normalized source video frames")
        return (_SourceCache(ref(vae), ref(source), half_size),)


@dataclass(eq=False)
class _SourceCache:
    vae: ref
    source: ref
    half_size: bool
    lock: Lock = field(default_factory=Lock)
    device: object = None
    latent: object = None


class _SourceEncoder:
    def __init__(self, fallback, encoded):
        self.fallback = fallback
        self.encoded = encoded

    def encode(self, pixels):
        source = self.encoded.source()
        # The original conditioner slices RGB and the requested frames. A distinct
        # clip, a different range or a resized view must go through the native VAE.
        if source is None or not pixels.is_set_to(source[..., :3]):
            return self.fallback.encode(pixels)
        # Fill at the native source call, after text encoding; cold requests keep
        # their original model-loading order. Only the compact CPU copy survives.
        with self.encoded.lock:
            if self.encoded.latent is None:
                latent = self.fallback.encode(pixels)
                self.encoded.device = latent.device
                self.encoded.latent = latent.detach().to(device="cpu", copy=True)
                return latent
            return self.encoded.latent.to(device=self.encoded.device, copy=True)


class VFlashRemakeCanvas:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = deepcopy(original_conditioning().INPUT_TYPES())
        inputs["required"]["short_edge"][1]["max"] = 1440
        inputs["required"]["short_edge"][1]["tooltip"] = (
            "Explicit prepared 32-pixel-grid canvas; "
            "qualify memory and quality on the selected runtime."
        )
        inputs.setdefault("optional", {})["half_size_source_reference"] = (
            "BOOLEAN",
            {"default": False},
        )
        inputs["optional"]["reference_frames"] = ("STRING", {"default": ""})
        inputs["optional"]["source_cache"] = ("VFLASH_REMAKE_SOURCE",)
        return inputs

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "run"
    CATEGORY = "Vflash/Remake"

    def run(
        self,
        half_size_source_reference=False,
        reference_frames="",
        source_cache=None,
        **inputs,
    ):
        slots = []
        if reference_frames:
            images = [
                inputs[k]
                for k in ("ref_1", "ref_2", "ref_3", "ref_4")
                if inputs.get(k) is not None
            ]
            tokens = [part.strip() for part in reference_frames.split(",")]
            if len(tokens) != len(images) or inputs.get("pins", "").strip():
                raise ValueError("Bind one frame or '-' to each ordered reference")
            slots = [None if part == "-" else int(part) for part in tokens]
            frames = [frame for frame in slots if frame is not None]
            if not frames or len(frames) == len(slots) or len(set(frames)) != len(frames):
                raise ValueError(
                    "Use distinct timed frames together with appearance references"
                )
            for frame, image in zip(slots, images, strict=True):
                if frame is not None and (
                    not 0 <= frame < inputs["frames"]
                    or image.shape[1:3] != inputs["source"].shape[1:3]
                ):
                    raise ValueError("A timed reference must match the source canvas and clock")
        if half_size_source_reference or source_cache is not None:
            vae = inputs["vae"]
            encoder = _HalfSizeSourceEncoder(vae) if half_size_source_reference else vae
            if (
                source_cache is not None
                and source_cache.vae() is vae
                and source_cache.half_size == half_size_source_reference
            ):
                encoder = _SourceEncoder(encoder, source_cache)
            inputs["vae"] = encoder
        if inputs.get("pins", "").strip():
            inputs["vae"] = _PinnedFrameEncoder(inputs["vae"])
        result = original_conditioning()().run(**inputs)
        if slots:
            positive, latent = result
            conditioned = []
            for embedding, metadata in positive:
                blocks = metadata["minimax_refs"]
                if len(blocks) != len(slots) + 1 or any(
                    b["kind"] != "image" for b in blocks[1:]
                ):
                    raise ValueError(
                        "The native conditioner returned different reference roles"
                    )
                keys = [
                    {"resolved_frame_index": frame, "latent": block["latent"].clone()}
                    for frame, block in zip(slots, blocks[1:], strict=True)
                    if frame is not None
                ]
                conditioned.append([embedding, {**metadata, "minimax_keyframes": keys}])
            result = (conditioned, latent)
        if half_size_source_reference:
            positive, _ = result
            for _, metadata in positive:
                source = metadata["minimax_refs"][0]
                if source["kind"] != "video":
                    raise ValueError("Expected the original source-video reference first")
                source["latent_h"], source["latent_w"] = source["latent"].shape[-2:]
        return result
