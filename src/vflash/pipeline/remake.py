"""Explicit inputs for the pinned original Viggle Remake Comfy implementation.

This model-side adapter builds only a fixed, owned local graph. It does not run a
server, download models, choose hardware, track people or admit a public workflow.
The original H3 FL2VA premerged INT8 models remain separate from Pika/Larry recipes.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vflash.media.remake_window import VisiblePicture, valid_canvas
from vflash.pipeline.remake_delivery import DecodeSpan
from vflash.pipeline.remake_inputs import bind_inputs
from vflash.pipeline.remake_text import (
    PreparedRemakeText,
    segment_digest,
    text_segments,
)

SOURCE_REVISION = "7e5be143702dd53b9154482de673b8519ed2d4d6"
COMFY_REVISION = "355cd6b14c92c19ac3188fe528e47a3f21ef5178"
SIGMAS = {
    "swap": "1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0",
    "edit": "1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0",
}
DISTILLATION_ADAPTER = "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors"
DISTILLATION_SIGMAS = "1.0, 0.947368, 0.857143, 0.666667, 0.0"


@dataclass(frozen=True)
class RemakeReference:
    path: Path
    # A real frame of the desired target, not an arbitrary appearance photograph.
    frame: int | None = None

    def __post_init__(self):
        if not isinstance(self.path, Path) or (
            self.frame is not None
            and (type(self.frame) is not int or not 0 <= self.frame < 345)
        ):
            raise ValueError(
                "A reference requires a local image and optional exact target frame"
            )


@dataclass(frozen=True)
class RemakePrefix:
    take: Path
    start: int
    frames: int

    def __post_init__(self):
        if (
            not isinstance(self.take, Path)
            or type(self.start) is not int
            or not 0 <= self.start <= 100000
            or type(self.frames) is not int
            or not 17 <= self.frames <= 323
            or self.frames % 17
        ):
            raise ValueError("A generated prefix requires an explicit 17-frame-grid history")


@dataclass(frozen=True)
class RemakeMotionCue:
    """An observed performance at an exact 24 fps frame of this source window."""

    frame: int
    description: str
    shot: int = 1


def _timed_prompt(prompt, cues):
    if not cues:
        return prompt
    header, sep, rest = prompt.partition("detailed_description:")
    description, end, tail = rest.partition("overall_soundscape:")
    if not sep or not end:
        raise ValueError("Timed motion requires a structured source-edit description")
    shots = list(re.finditer(r"\[Shot (\d+)\]", description))
    sections = {int(match[1]): match for match in shots}
    if len(sections) != len(shots) or any(cue.shot not in sections for cue in cues):
        raise ValueError("Bind each timed motion cue to a distinct existing shot section")
    for index in range(len(shots) - 1, -1, -1):
        shot = int(shots[index][1])
        selected = sorted((cue for cue in cues if cue.shot == shot), key=lambda cue: cue.frame)
        if selected:
            position = shots[index + 1].start() if index + 1 < len(shots) else len(description)
            lines = []
            for cue in selected:
                seconds = cue.frame / 24
                lines.append(
                    f"{int(seconds // 60):02}:{seconds % 60:06.3f}: {cue.description.strip()}"
                )
            description = (
                description[:position].rstrip()
                + "\n"
                + "\n".join(lines)
                + "\n\n"
                + description[position:]
            )
    return header + sep + description + end + tail


@dataclass(frozen=True)
class RemakeRequest:
    source: Path
    prompt: str
    mode: Literal["swap", "edit"]
    frames: int
    width: int
    height: int
    references: tuple[RemakeReference, ...]
    soundtrack: Literal["preserve", "silent"]
    seed: int = 0
    prefix: RemakePrefix | None = None
    attention: Literal["full", "veda-r2va"] = "full"
    distillation: Literal["none", "fl2v-v1.2-4step"] = "none"
    source_mask: Path | None = None
    prepared_text: PreparedRemakeText | None = None
    half_size_source_reference: bool = False
    keyframe_until: float = 0.9
    reuse_source_encoding: bool = False
    # Independent of whether to decode a soundtrack in the returned model clip.
    # "source" uses the prepared video clock; a WAV starts at frame zero.
    audio_condition: Path | Literal["source"] | None = None
    motion_cues: tuple[RemakeMotionCue, ...] = ()
    # Optional terminal take. The full input, conditioning and sampling canvas stay intact.
    visible_picture: VisiblePicture | None = None
    decode_visible_prefix: bool = False
    visible_encoding: Literal["standard", "detail"] = "standard"

    @property
    def saved_shape(self):
        if self.visible_picture is not None:
            return self.visible_picture.shape
        return self.width, self.height, self.frames

    def __post_init__(self):
        if (
            (
                self.prepared_text is not None
                and not isinstance(self.prepared_text, PreparedRemakeText)
            )
            or (
                self.audio_condition is not None
                and self.audio_condition != "source"
                and not isinstance(self.audio_condition, Path)
            )
            or type(self.reuse_source_encoding) is not bool
            or not isinstance(self.source, Path)
            or not isinstance(self.prompt, str)
            or not self.prompt.strip()
            or len(self.prompt) > 65536
            or self.mode not in SIGMAS
            or type(self.frames) is not int
            or not 90 <= self.frames <= 345
            or (self.frames - 5) % 17
            or not valid_canvas(self.width, self.height)
            or type(self.seed) is not int
            or not 0 <= self.seed <= 2**64 - 1
            or self.soundtrack not in {"preserve", "silent"}
            or self.attention not in {"full", "veda-r2va"}
            or self.distillation not in {"none", "fl2v-v1.2-4step"}
            or (self.source_mask is not None and not isinstance(self.source_mask, Path))
            or not isinstance(self.references, tuple)
            or not 1 <= len(self.references) <= 4
            or any(not isinstance(ref, RemakeReference) for ref in self.references)
        ):
            raise ValueError("An explicit bounded original Remake request is required")
        if (
            not isinstance(self.motion_cues, tuple)
            or len(self.motion_cues) > 64
            or any(
                not isinstance(c, RemakeMotionCue)
                or type(c.frame) is not int
                or not 0 <= c.frame < self.frames
                or type(c.shot) is not int
                or c.shot < 1
                or not isinstance(c.description, str)
                or not c.description.strip()
                or len(c.description) > 480
                or "\n" in c.description
                or re.search(
                    r"<(?:Picture|Video|Audio|Subject) \d+>|\[Shot \d+\]", c.description
                )
                for c in self.motion_cues
            )
            or len({(c.shot, c.frame) for c in self.motion_cues}) != len(self.motion_cues)
        ):
            raise ValueError(
                "Use bounded, distinct motion observations on the source window clock"
            )
        if (
            type(self.decode_visible_prefix) is not bool
            or self.visible_encoding not in ("standard", "detail")
            or (
                self.visible_picture is None
                and (self.decode_visible_prefix or self.visible_encoding != "standard")
            )
        ):
            raise ValueError("Decode and encoding options require a visible picture")
        if self.visible_picture is not None:
            if (
                not isinstance(self.visible_picture, VisiblePicture)
                or self.soundtrack != "silent"
                or self.prefix is not None
            ):
                raise ValueError(
                    "A visible picture needs a standalone window with separate audio"
                )
            self.visible_picture.check(self.width, self.height, self.frames)
        for ref in self.references:
            ref.__post_init__()
        pins = [ref.frame for ref in self.references if ref.frame is not None]
        if type(self.half_size_source_reference) is not bool or (
            self.half_size_source_reference
            and (
                self.mode != "edit"
                or self.source_mask is not None
                or min(self.width, self.height) < 960
                or self.width % 64
                or self.height % 64
            )
        ):
            raise ValueError(
                "Half-size source conditioning requires an aligned large edit canvas"
            )
        if any(frame >= self.saved_shape[2] for frame in pins):
            raise ValueError("Use target frames inside this window")
        if pins and len(pins) < len(self.references) and len(set(pins)) != len(pins):
            raise ValueError("Each timed scene picture must own a distinct frame")
        if type(self.keyframe_until) not in (int, float) or not 0 <= self.keyframe_until <= 1:
            raise ValueError("The keyframe sigma cutoff must be between zero and one")
        if self.prefix is not None:
            if not isinstance(self.prefix, RemakePrefix):
                raise ValueError("Generated history is a separate typed input")
            self.prefix.__post_init__()
            if self.prefix.frames >= self.frames or any(p < self.prefix.frames for p in pins):
                raise ValueError("Target pins cannot replace clean generated history")
        if any(
            int(n) > len(self.references) or int(n) < 1
            for n in re.findall(r"<Picture (\d+)>", self.prompt)
        ):
            raise ValueError("The prompt refers to an image not supplied to this window")
        if any(n != "1" for n in re.findall(r"<Video (\d+)>", self.prompt)):
            raise ValueError("This window has exactly one source video")


def remake_graph(
    request: RemakeRequest,
    *,
    input_directory: Path,
    output_prefix: str,
    cancel_check=None,
) -> dict:
    """Bind owned files to the original graph or an explicit distilled composition.

    Inspect actual frame/canvas metadata before selecting the original nodes. The
    caller owns source display normalization; this decoder consumes raw pixels,
    as the author graph does. Pins must already match that exact target canvas.
    No remote URL or arbitrary node is accepted.
    """
    if not isinstance(request, RemakeRequest):
        raise ValueError("An explicit Remake request is required")
    request.__post_init__()
    if not isinstance(input_directory, Path) or input_directory.is_symlink():
        raise ValueError("The runtime owns a regular input directory")
    directory = input_directory.resolve(strict=True)
    if (
        not directory.is_dir()
        or not isinstance(output_prefix, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}(?:/[A-Za-z0-9_-]{1,80}){0,3}", output_prefix)
    ):
        raise ValueError("An owned input directory and relative output prefix are required")

    prompt = _timed_prompt(request.prompt, request.motion_cues)
    inputs = bind_inputs(request, directory, cancel_check)
    graph = _network(request, inputs, prompt)
    latent = _condition(graph, request, inputs, prompt)
    _sampler(graph, request, latent)
    _delivery(graph, request, output_prefix)
    return graph


def _node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def _network(request, inputs, prompt):
    """Resolve model and text branches before binding source conditioning."""
    if request.prepared_text is None:
        text = _node(
            "CLIPLoader",
            clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            type="minimax",
        )
    else:
        text = _node(
            "VFlashRemakePreparedText",
            file=inputs.text,
            sha256=request.prepared_text.sha256,
            segments=segment_digest(
                text_segments(prompt, request.frames, len(request.references))
            ),
        )
    graph = {
        "1": _node(
            "UNETLoader",
            unet_name=f"viggle_remake_{request.mode}_pruned_int8_convrot.safetensors",
            weight_dtype="default",
        ),
        "4": text,
        "5": _node("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors"),
        "6": _node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors"),
    }
    model = "1"
    schedule = SIGMAS[request.mode]
    if request.distillation == "fl2v-v1.2-4step":
        # Only the pure turbo delta belongs on the premerged task model.
        graph["24"] = _node(
            "LoraLoaderBypassModelOnly",
            model=[model, 0],
            lora_name=DISTILLATION_ADAPTER,
            strength_model=1.0,
        )
        model = "24"
        schedule = DISTILLATION_SIGMAS
    graph["3"] = _node(
        "RemakeKeyframeUntil", model=[model, 0], keyframe_until=request.keyframe_until
    )
    graph["15"] = _node("ManualSigmas", sigmas=schedule)
    return graph


def _condition(graph, request, inputs, prompt):
    """Keep attachment order independent of frame order and appearance roles."""
    graph["7"] = _node("LoadVideo", file=inputs.source)
    graph["8"] = _node("GetVideoComponents", video=["7", 0])
    frames = [ref.frame for ref in request.references]
    selective = None in frames and any(frame is not None for frame in frames)
    options = dict(
        clip=["4", 0],
        vae=["5", 0],
        audio_vae=["6", 0],
        source=["8", 0],
        prompt=prompt,
        frames=request.frames,
        short_edge=min(request.width, request.height),
        pins="" if selective else ", ".join(str(n) for n in frames if n is not None),
    )
    if selective:
        options["reference_frames"] = ",".join("-" if n is None else str(n) for n in frames)
    if inputs.recording is not None:
        graph["35"] = _node("LoadAudio", audio=inputs.recording)
        options["audio"] = ["35", 0]
    elif request.soundtrack == "preserve" or request.audio_condition == "source":
        options["audio"] = ["8", 1]
    if request.reuse_source_encoding:
        graph["27"] = _node(
            "VFlashRemakeSourceCache",
            vae=["5", 0],
            source=["8", 0],
            half_size=request.half_size_source_reference,
        )
        options["source_cache"] = ["27", 0]
    if request.half_size_source_reference:
        options["half_size_source_reference"] = True
    for index, path in enumerate(inputs.pictures, 1):
        ident = ("9", "10", "33", "34")[index - 1]
        graph[ident] = _node("LoadImage", image=path)
        options[f"ref_{index}"] = [ident, 0]
    canvas = request.reuse_source_encoding or selective or options["short_edge"] > 736
    graph["11"] = _node("VFlashRemakeCanvas" if canvas else "RemakeConditioning", **options)
    latent = ["11", 1]
    if request.prefix is not None:
        graph["21"] = _node("LoadVideo", file=inputs.history)
        graph["22"] = _node("GetVideoComponents", video=["21", 0])
        graph["23"] = _node(
            "RemakePrefix",
            vae=["5", 0],
            latent=latent,
            prefix=["22", 0],
            prefix_frames=request.prefix.frames,
            prefix_at=request.prefix.start,
        )
        latent = ["23", 0]
    if inputs.mask is not None:
        graph["25"] = _node("LoadImage", image=inputs.mask)
        graph["26"] = _node(
            "VFlashRemakeSourceMask", positive=["11", 0], latent=latent, edit_mask=["25", 0]
        )
        latent = ["26", 0]
    return latent


def _sampler(graph, request, latent):
    model = "3"
    if request.attention == "veda-r2va":
        graph["30"] = _node(
            "VedaSparseAttention",
            model=["3", 0],
            predictor="minimax_h3_r2va_veda_preview_fp8.safetensors",
            generated_sparsity="trained",
            reference_sparsity="trained",
            full_attention_layers="",
            full_attention_steps="",
            verbose=False,
        )
        model = "30"
    graph["12"] = _node("RemakeNoise", positive=["11", 0], seed=request.seed)
    graph["13"] = _node("BasicGuider", model=[model, 0], conditioning=["11", 0])
    graph["14"] = _node("KSamplerSelect", sampler_name="euler")
    graph["16"] = _node(
        "SamplerCustomAdvanced",
        noise=["12", 0],
        guider=["13", 0],
        sampler=["14", 0],
        sigmas=["15", 0],
        latent_image=latent,
    )


def _delivery(graph, request, prefix):
    # Conditioning a motion with audio does not require decoding model audio.
    view = request.visible_picture
    video = ["16", 0]
    if request.decode_visible_prefix:
        span = DecodeSpan(request.frames, view.frames)
        if span.chunks < span.full_chunks:
            graph["42"] = _node(
                "VFlashRemakeDecodePrefix",
                samples=video,
                vae=["5", 0],
                model_frames=request.frames,
                visible_frames=view.frames,
            )
            video = ["42", 0]
    graph["17"] = _node("VAEDecode", samples=video, vae=["5", 0])
    image = ["17", 0]
    if view is not None:
        # Operate on the single VAE decode, before the first lossy encode.
        # The crop is a view. Select the active batch only after dropping the margins.
        if (view.width, view.height) != (request.width, request.height):
            graph["40"] = _node(
                "ImageCropV2",
                image=image,
                crop_region={
                    "x": view.left,
                    "y": view.top,
                    "width": view.width,
                    "height": view.height,
                },
            )
            image = ["40", 0]
        if view.frames < request.frames:
            graph["41"] = _node(
                "ImageFromBatch", image=image, batch_index=0, length=view.frames
            )
            image = ["41", 0]
    tracks = {}
    if request.soundtrack == "preserve":
        graph["18"] = _node("VAEDecodeAudio", samples=["16", 0], vae=["6", 0])
        tracks["audio"] = ["18", 0]
    if request.visible_encoding == "detail":
        graph["19"] = _node("VFlashRemakeDetailVideo", images=image)
    else:
        graph["19"] = _node("CreateVideo", images=image, fps=24.0, **tracks)
    graph["20"] = _node(
        "SaveVideo", video=["19", 0], filename_prefix=prefix, format="mp4", codec="h264"
    )
