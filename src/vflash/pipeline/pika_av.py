"""Prepared Pika picture sampling and optional native Larry soundtrack.

This explicit approximate runtime preserves the original six-evaluation sampler.
It is separate from the full-precision Pika reference pipeline.
"""

import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path


@contextmanager
def selected_clock(model, clock):
    """Swap all prepared projections together and restore even after failure."""
    from vflash.adapters.h3_reference_assets import CachedProjection

    modules = [m for m in model.modules() if isinstance(m, CachedProjection)]
    if len(modules) != 51:
        raise ValueError("Expected all 51 original prepared projections")
    prior = [(m, m.clock) for m in modules]
    embedding = model.time_embedder.forward
    try:
        for module, _ in prior:
            module.clock = clock
        model.time_embedder.forward = clock.time_embedding
        yield
    finally:
        model.time_embedder.forward = embedding
        for module, original in prior:
            module.clock = original


@contextmanager
def selected_input_duration(pipe, request, steps):
    """Own the pinned upstream duration floor without changing its other checks."""
    short = request.duration_seconds == 4
    prior = vars(pipe).get("_min_duration")
    local = "_min_duration" in vars(pipe)
    if short and getattr(pipe, "_min_duration", None) != 5.0:
        raise ValueError("Short input requires the pinned five-second upstream boundary")
    try:
        if short:
            pipe._min_duration = 4.0
        # Validate the actual upstream consumer before conditioning or sampling.
        pipe.check_inputs(
            request.prompt, request.height, request.width, request.model_frames, steps
        )
        yield
    finally:
        if short:
            if local:
                pipe._min_duration = prior
            else:
                del pipe._min_duration


@dataclass(frozen=True)
class PikaAVRecipe:
    audio_steps: int = 10
    visual_attention: str = "veda"
    overlap_decode: bool = True
    decode_tile_batch_size: int = 1
    strict_rotary: bool = False
    visual_weights: str = "original-row-fp8"

    def __post_init__(self):
        if (
            type(self.audio_steps) is not int
            or self.audio_steps not in {0, 10, 12}
            or self.visual_attention not in {"sdpa", "veda"}
            or type(self.overlap_decode) is not bool
            or type(self.strict_rotary) is not bool
            or self.visual_weights not in {"original-row-fp8", "nvfp4-qad"}
            or type(self.decode_tile_batch_size) is not int
            or self.decode_tile_batch_size not in {1, 2, 4}
        ):
            raise ValueError(
                "Pika AV requires explicit six-picture and zero/ten/twelve-audio settings"
            )

    @property
    def identity(self):
        if self.visual_weights == "nvfp4-qad":
            return (
                f"pika-qad6-larry{self.audio_steps}-v1"
                if self.audio_steps
                else "pika-h3-qad6-v1"
            )
        return f"pika6-larry{self.audio_steps}-v1" if self.audio_steps else "pika-h3-flex-6-v1"


def validate_pika_av_request(request, recipe, *, audio_prompt: str | None = None):
    """CPU admission for the explicit Pika pipeline, before any CUDA work.

    Four-second and 768P text inputs keep their native clock and exact canvas.
    Allocation owners still qualify the selected runtime and hardware scope.
    """
    from vflash.pipeline.contracts import PIKA_T2_MAX_CANVAS_PIXELS, VideoRequest

    if not isinstance(request, VideoRequest) or type(recipe) is not PikaAVRecipe:
        raise ValueError("Explicit Pika video request and recipe required")
    if audio_prompt is not None:
        if not recipe.audio_steps:
            raise ValueError("An audio prompt requires a separate soundtrack pass")
        # Check text and media labels against the same immutable inputs as the picture.
        replace(request, prompt=audio_prompt)
    pixels = request.width * request.height
    maximum = (
        PIKA_T2_MAX_CANVAS_PIXELS
        if request.duration_seconds == 4 or request.mode == "t2va"
        else 2 * 1024**2
    )
    if (
        not request.generate_audio
        or request.keyframe_delivery_profile != "decoded"
        or request.mode not in {"t2va", "i2va"}
        or request.duration_seconds not in {4, 5}
        or (request.duration_seconds == 4 and recipe.audio_steps != 10)
        or request.width % 32
        or request.height % 32
        or min(request.width, request.height) < 32
        or pixels > maximum
        or (recipe.decode_tile_batch_size > 1 and pixels > 960 * 544)
        or (
            recipe.visual_weights != "original-row-fp8"
            and (request.duration_seconds != 5 or (request.mode == "t2va" and pixels > 1024**2))
        )
    ):
        raise ValueError("Explicit bounded Pika six and optional Larry ten/twelve required")


class PikaAVSession:
    """One exclusively owned FL runtime; four/five-second text or first-frame inputs.

    Source loading and component lifetime belong to PikaAVRuntime. The optional
    soundtrack pass uses the frozen generated picture. It shares the picture
    prompt unless the caller supplies its own complete audio prompt.
    """

    def __init__(self, runtime, pika_adapter, pika_clock, *, sampling, predictor=None):
        self.runtime, self.pika_adapter, self.pika_clock = runtime, pika_adapter, pika_clock
        self.sampling = sampling
        self.predictor = predictor
        self.owner = threading.Lock()

    def generate(
        self,
        request,
        output,
        *,
        recipe=None,
        on_progress=lambda *_: None,
        video_crop=None,
        audio_prompt: str | None = None,
    ):
        recipe = recipe or PikaAVRecipe()
        if type(recipe) is not PikaAVRecipe:
            raise ValueError("A frozen Pika AV recipe is required")
        validate_pika_av_request(request, recipe, audio_prompt=audio_prompt)
        soundtrack = request.prompt if audio_prompt is None else audio_prompt
        qad = (
            getattr(self.runtime, "qad_visual", None)
            if recipe.visual_weights == "nvfp4-qad"
            else None
        )
        if recipe.visual_weights == "nvfp4-qad" and (
            qad is None
            or self.runtime.text_encoder_residency != "resident"
            or self.runtime.trunk_cpu_master is not None
        ):
            raise ValueError(
                "QAD requires explicit resident visual weights and independent original audio"
            )
        import torch
        from PIL import Image
        from safetensors.torch import save_file

        source = self.sampling
        G = source.geometry
        prepare_conditioning = source.numerics.prepare_conditioning
        configure_numerics_backend = source.numerics.configure_numerics_backend
        BF16_CONDITIONING = source.numerics.BF16_CONDITIONING
        video_rows_to_external = source.packing.video_rows_to_external
        audio_external_to_storage = source.packing.audio_external_to_storage
        sample_ladder = source.sampler.sample_ladder
        H3DiffusionWrapper = source.wrapper.H3DiffusionWrapper
        from types import SimpleNamespace

        from vflash.adapters.h3_reference_audio import native_audio_context
        from vflash.adapters.h3_reference_execution import dense_reference_execution
        from vflash.media.overlap import AudioVideoOverlap
        from vflash.native.h3_latent_layout import (
            unpack_h3_audio_rows,
            unpatchify_h3_video_rows,
        )
        from vflash.pipeline.residency import staged_text_conditioning

        audio_steps, attention, overlap_enabled = (
            recipe.audio_steps,
            recipe.visual_attention,
            recipe.overlap_decode,
        )
        if self.runtime.closed or self.runtime.pipe.transformer.training:
            raise ValueError("Pika requires an open inference runtime")
        from vflash.media.canvas import crop_geometry

        crop_geometry(request.width, request.height, video_crop)
        if not self.owner.acquire(blocking=False):
            raise ValueError("The mixed runtime already owns an active request")
        rt = self.runtime
        pipe = rt.pipe
        model = pipe.transformer
        output = Path(output)
        original_encode, original_keyframes = pipe.encode_prompt, pipe.encode_keyframes
        schedulers = (pipe.scheduler, pipe.audio_scheduler)
        strengths = (rt.adapter.strength, self.pika_adapter.strength)
        original_attention = rt.attention.backend
        original_flags = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        image = None
        condition_rows = None
        prompt_cache = []
        events = []
        started = time.monotonic()
        total = 6 + audio_steps
        spatial = request.width // 32 * (request.height // 32) if request.mode == "i2va" else 0
        conditioning = {
            "prompt_calls": 0,
            "distinct_audio_prompt": soundtrack != request.prompt,
            "prompt_reuses": 0,
            "keyframe_calls": 0,
            "keyframe_reuses": 0,
        }
        execution = {}
        decode_scope_owner = ExitStack()
        decode_batches = {"limit": 1}

        def reuse_audio_text(prompt, *args, **kwargs):
            if prompt != soundtrack or not prompt_cache:
                raise ValueError("Audio conditioning differs from the selected soundtrack")
            conditioning["prompt_reuses"] += 1
            return tuple(v.clone() for v in prompt_cache[0])

        def encode_frames(images, *args, **kwargs):
            nonlocal condition_rows
            if image is None or len(images) != 1 or images[0].size != image.size:
                raise ValueError("Audio changed the prepared keyframe allocation")
            if condition_rows is not None:
                conditioning["keyframe_reuses"] += 1
                return condition_rows.clone()
            conditioning["keyframe_calls"] += 1
            condition_rows = original_keyframes(images, *args, **kwargs).detach().clone()
            return condition_rows.clone()

        try:
            decode_scope_owner.enter_context(
                selected_input_duration(pipe, request, audio_steps or 6)
            )
            if recipe.decode_tile_batch_size > 1:
                from vflash.adapters.h3_decode_batches import batch_spatial_tiles

                decode_batches = decode_scope_owner.enter_context(
                    batch_spatial_tiles(
                        rt.decoder.video.module.model, recipe.decode_tile_batch_size
                    )
                )
            output.mkdir(parents=True, exist_ok=True)
            if (output / "native.mp4").exists():
                raise ValueError("New owned output required")
            if request.mode == "i2va":
                with Image.open(request.first_frame) as original_image:
                    image = original_image.convert("RGB")
                if image.size != (request.width, request.height):
                    raise ValueError("Prepare exact canvas keyframe")
            pipe.encode_prompt, pipe.encode_keyframes = reuse_audio_text, encode_frames
            configure_numerics_backend(BF16_CONDITIONING, runtime="inference")
            on_progress("conditioning", 0, 1)
            began = time.monotonic()
            with (
                staged_text_conditioning(
                    getattr(pipe, "text_encoder", None),
                    master=getattr(rt, "text_cpu_master", None),
                    enabled=getattr(rt, "text_encoder_residency", "resident") == "staged",
                ) as text_residency,
                torch.inference_mode(),
            ):
                images = [image] if image else None
                embeddings, tags = original_encode(request.prompt, images=images)
                conditioning["prompt_calls"] += 1
                if audio_steps:
                    # Finish both reads while the text encoder is resident. Retain only
                    # the soundtrack embeddings for the pass after picture sampling.
                    audio_text = (embeddings, tags)
                    if soundtrack != request.prompt:
                        audio_text = original_encode(soundtrack, images=images)
                        conditioning["prompt_calls"] += 1
                    prompt_cache.append(tuple(v.detach().clone() for v in audio_text))
                    del audio_text
                geom = SimpleNamespace(
                    num_latent_frames=G.video_latent_num_frames(request.model_frames),
                    latent_height=request.height // 16,
                    latent_width=request.width // 16,
                    num_audio_latents=G.audio_latent_num_frames(request.model_frames),
                )
                cond = {
                    "prompt_embeds": embeddings,
                    "text_token_tags": tags,
                    "geometry": geom,
                    "keyframes": [],
                    "references": [],
                }
                if image:
                    rows = encode_frames([image])
                    cond["keyframes"] = [
                        {
                            "anchor": "first",
                            "latents": video_rows_to_external(
                                rows[None], 1, geom.latent_height, geom.latent_width
                            ),
                        }
                    ]
                cond = prepare_conditioning(cond, "cuda:0", policy=BF16_CONDITIONING)
            torch.cuda.synchronize()
            conditioning["seconds"] = time.monotonic() - began
            conditioning["text_residency"] = text_residency
            on_progress("conditioning", 1, 1)
            on_progress("denoising", 0, total)
            self.pika_clock.select_mode(request.mode)
            rt.adapter.strength = 0
            self.pika_adapter.strength = 0 if qad is not None else 1
            rt.attention.select(attention)
            rt.attention.reset()
            if attention == "veda":
                rt.attention.configure(
                    model,
                    {
                        "width": request.width,
                        "height": request.height,
                        "frames": request.model_frames,
                    },
                    self.predictor,
                )
                rt.attention.profile.num_condition_video_rows = spatial
            adapter_before = dict(self.pika_adapter.calls)

            def after(model, args, result):
                self.pika_clock.after(model, args, result)
                on_progress("denoising", self.pika_clock.completed_forwards, total)

            execution = {}
            with torch.inference_mode():
                with (
                    (
                        qad.selected(adapters=(self.pika_adapter, rt.adapter))
                        if qad is not None
                        else nullcontext({})
                    ) as visual_weights_execution,
                    dense_reference_execution(
                        model, qkv=qad is None, rotary=recipe.strict_rotary
                    ) as visual_execution,
                ):
                    began = time.monotonic()
                    with selected_clock(model, self.pika_clock):
                        handles = [
                            model.register_forward_pre_hook(
                                self.pika_clock.before, with_kwargs=True
                            ),
                            model.register_forward_hook(after),
                        ]
                        try:
                            wrapper = H3DiffusionWrapper(model).eval()
                            v, a = sample_ladder(
                                wrapper, cond, seed=request.seed, device="cuda:0"
                            )
                        finally:
                            for handle in handles:
                                handle.remove()
                    torch.cuda.synchronize()
                    if self.pika_clock.completed_forwards != 6:
                        raise ValueError("Actual Pika forward count differs")
                    if any(
                        self.pika_adapter.calls[k] - v != (0 if qad is not None else 6)
                        for k, v in adapter_before.items()
                    ):
                        raise ValueError("Not every Pika target executed in all six steps")
                    if attention == "veda":
                        rt.attention.veda.validate_calls(6)
                    visual = {
                        "video_latents": v.permute(0, 2, 1, 3, 4).contiguous().cpu(),
                        "audio_latents": audio_external_to_storage(a[0]).contiguous().cpu(),
                    }
                    events.append(
                        {
                            "role": "pika_joint_visual",
                            "forwards": 6,
                            "seconds": time.monotonic() - began,
                            "attention": attention,
                            "adapter": "merged-pika-fl-r128-alpha128"
                            if qad is not None
                            else "original-pika-fl-r128-alpha128",
                            "clock": "original-renoise-six",
                            "weight_format": "nvfp4-qad-merged"
                            if qad is not None
                            else "unmerged-row-fp8",
                        }
                    )
                    visual_execution["live_bytes_before_release"] = (
                        torch.cuda.memory_allocated()
                    )
                    del v, a, cond, wrapper
                execution["visual"] = visual_execution
                if qad is not None:
                    execution["visual_weights"] = visual_weights_execution
                execution["after_visual_live_bytes"] = torch.cuda.memory_allocated()
                execution["after_visual_reserved_bytes"] = torch.cuda.memory_reserved()
                if attention == "veda":
                    events[0]["attention_policy"] = rt.attention.veda.metadata()
                    rt.attention.veda.engine.reset()
                    rt.attention.veda.layout = rt.attention.veda.choice = None
                save_file(visual, str(output / "visual.safetensors"))
                self.pika_adapter.strength = 0
                final = visual
                decode_scope = (
                    AudioVideoOverlap(rt.decoder, width=request.width, height=request.height)
                    if audio_steps and overlap_enabled
                    else nullcontext(None)
                )
                with (
                    dense_reference_execution(
                        model, qkv=False, rotary=recipe.strict_rotary
                    ) as audio_execution,
                    decode_scope as overlap,
                ):
                    if overlap:
                        overlap.submit(visual["video_latents"])
                    if audio_steps:
                        rt.adapter.strength = 1
                        rt.attention.select("sdpa")
                        rt.attention.reset()
                        rt.clock.select(audio_steps, 12.0)
                        pipe.scheduler = type(schedulers[0])(shift=12.0)
                        pipe.audio_scheduler = type(schedulers[1])(shift=3.0)
                        captured = {}
                        count = 0

                        def count_forward(*_):
                            nonlocal count
                            count += 1

                        def callback(p, index, t, values):
                            rt.clock.step = index + 1
                            on_progress("denoising", 6 + index + 1, total)
                            if index + 1 == audio_steps:
                                captured["video_latents"] = unpatchify_h3_video_rows(
                                    values["latents"][spatial:][None].float().cpu(),
                                    num_latent_frames=G.video_latent_num_frames(
                                        request.model_frames
                                    ),
                                    latent_height=request.height // 16,
                                    latent_width=request.width // 16,
                                )
                                captured["audio_latents"] = unpack_h3_audio_rows(
                                    values["audio_latents"][None].float().cpu()
                                )
                            return {}

                        handles = [
                            model.register_forward_pre_hook(rt.clock.before, with_kwargs=True),
                            model.register_forward_hook(count_forward),
                        ]
                        began = time.monotonic()
                        try:
                            with native_audio_context(
                                model,
                                pipe.scheduler,
                                visual["video_latents"],
                                condition_rows=spatial,
                                expected_forwards=audio_steps,
                                reuse_visual_context=True,
                                spatial_stride=2,
                                latent_frames=G.video_latent_num_frames(request.model_frames),
                            ) as context:
                                pipe(
                                    prompt=soundtrack,
                                    image=image,
                                    height=request.height,
                                    width=request.width,
                                    num_frames=request.model_frames,
                                    num_inference_steps=audio_steps,
                                    flow_shift=12.0,
                                    audio_flow_shift=3.0,
                                    guidance_scale=1.0,
                                    generator=torch.Generator(device="cuda:0").manual_seed(
                                        request.seed
                                    ),
                                    output_type="latent",
                                    callback_on_step_end=callback,
                                    callback_on_step_end_tensor_inputs=[
                                        "latents",
                                        "audio_latents",
                                    ],
                                )
                        finally:
                            for handle in handles:
                                handle.remove()
                        torch.cuda.synchronize()
                        if count != audio_steps or not torch.equal(
                            captured["video_latents"], visual["video_latents"]
                        ):
                            raise ValueError("Audio count or frozen picture differs")
                        final = captured
                        events.append(
                            {
                                "role": "larry_audio",
                                "forwards": count,
                                "seconds": time.monotonic() - began,
                                "context": context,
                                "attention": "sdpa",
                            }
                        )
                    predecoded = overlap.finish() if overlap else None
                execution["audio"] = audio_execution
            save_file(final, str(output / "native.safetensors"))
            on_progress("decoding", 0, 1)
            media = rt.decoder.generate_mp4(
                output / "native.safetensors",
                output / "native.mp4",
                width=request.width,
                height=request.height,
                duration_seconds=request.duration_seconds,
                fps=24,
                audio_delivery_profile=request.audio_delivery_profile,
                video_input="pipe",
                video_threads=16,
                predecoded_video=predecoded,
                **({"video_crop": video_crop} if video_crop is not None else {}),
            )
            on_progress("decoding", 1, 1)
            return {
                "recipe": recipe.identity,
                "source_revision": source.source_revision,
                "weight_format": "nvfp4-qad-merged" if qad is not None else "unmerged-row-fp8",
                **({"audio_weight_format": "unmerged-row-fp8"} if qad is not None else {}),
                "stages": events,
                "conditioning": conditioning,
                "execution": execution,
                "overlap": dict(overlap.record) if overlap else {"applied": False},
                "decode_tile_batches": dict(decode_batches),
                "media_stage_seconds": media.stage_durations,
                "media": media.media,
                "actual_forwards": total,
                "video_preserved_during_audio": True,
                "seconds": time.monotonic() - started,
                "path": str(output / "native.mp4"),
            }
        finally:
            decode_scope_owner.close()
            pipe.encode_prompt, pipe.encode_keyframes = original_encode, original_keyframes
            pipe.scheduler, pipe.audio_scheduler = schedulers
            rt.adapter.strength, self.pika_adapter.strength = strengths
            rt.attention.select(original_attention)
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
                original_flags
            )
            prompt_cache.clear()
            self.owner.release()
