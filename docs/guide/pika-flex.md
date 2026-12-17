# Pika video generation and soundtrack selection

Choose the prepared runtime for repeated text or first-frame jobs on a complete 96 GiB SM120 device. Start with one five-second take before changing duration, canvas or audio recipe.

## Prepared Pika AV {#prepared-pika-av}

The Pika adapter performs six visual evaluations. Joint audio comes from the AV pass; Larry10 and Larry12 perform separate native audio refinement. A four-second request has a qualified Larry10 path. The Python constructor takes prepared visual and audio components, manifests and a text loader. Keep those assets bound to the same recipe.

```python
from vflash.pipeline import VideoRequest
from vflash.pipeline.pika_av import PikaAVRecipe
from vflash.pipeline.pika_av_runtime import PikaAVRuntime

# All paths, manifests and the text loader are explicit caller-owned components.
runtime = PikaAVRuntime(**prepared_components, **pika_components, trust_local_code=True)
try:
    result = runtime.generate(
        VideoRequest("A ceramic bird unfolds its wings.", width=960, height=544),
        output_directory,
        recipe=PikaAVRecipe(audio_steps=10, visual_attention="veda", overlap_decode=True),
    )
finally:
    runtime.close()
```

## Write a separate soundtrack prompt {#soundtrack-prompt}

Pass `audio_prompt` to `PikaAVRuntime.generate`. For a scene with only ambient sound, describe the audible events. For dialogue, include the speaker and the exact words. The text completely specifies the second pass, so include any dialogue and effects that should carry over from the picture prompt.

```python
result = runtime.generate(
    VideoRequest("A shelf of ceramic birds rattles as a train passes.", width=960, height=544),
    output_directory,
    recipe=PikaAVRecipe(audio_steps=10),
    audio_prompt=(
        "integrated_multimodal_description: [Shot 1] Two porcelain birds rock on a shelf."
        "\n\noverall_soundscape: A train rumbles past. Porcelain clinks twice."
        "\n\nnon_diegetic_music: N/A"
    ),
)
```

Choose one example before calling `runtime.close()` and use a fresh output directory. Both passes share the same clock and optional first frame. Distinct prompts each use one encoding while the text encoder is resident. Omit the argument or repeat the picture prompt to reuse one encoding. Inspect `conditioning.distinct_audio_prompt` and `conditioning.prompt_calls` in the result. Joint-only audio (`audio_steps=0`) rejects this argument.

The separate pass verifies that picture latents stay fixed. The model may still introduce speech or misread a line. Check the delivered audio for content and timing. This argument applies to the prepared Pika text and first-frame Python path. Reference and Remake runtimes have their own audio contracts.

## Prepare a photograph before starting the GPU {#prepare-first-frame}

A Pika first frame sets the opening composition. Its file must match the **model** canvas exactly. The decoded picture can change fine text, even in the first displayed frame. When a visible marking matters, describe the verified characters and their position on the object. Check the result across the shot.

[Download the CPU example](https://hansimov.github.io/vflash/prepare_first_frame.py) and save it as `prepare_first_frame.py`. Use the pipeline environment, or install Pillow 13 and NumPy 2.3 alongside Vflash for the preparation step alone.

```bash
python prepare_first_frame.py dial.jpg dial.png --width 540 --height 960
```

The example applies the photo's orientation, composites transparency over white and fits a centered crop to the visible 540 × 960 rectangle. It extends the left and right edges by two pixels each to make a 544 × 960 model input. Check the PNG before allocating a device, particularly when a label sits near the edge. Supply an sRGB photograph with the intended framing. The example accepts a single still up to 25 megapixels and leaves existing files untouched.

For this size, use the returned dimensions and crop with a prepared runtime. The offsets are **left, top, right, bottom** in pixels. The decoder removes the extension before encoding. Keep the original first frame distinct from the padded PNG.

```python
from pathlib import Path

from vflash.pipeline import VideoRequest
from vflash.pipeline.pika_av import PikaAVRecipe

shot = VideoRequest(
    "A silver radio sits on a desk. The white FM letters above the dial "
    "remain legible as window light crosses the speaker grille. Soft room tone.",
    first_frame=Path("dial.png"), width=544, height=960, seed=73,
)
result = runtime.generate(
    shot, Path("outputs/radio"),
    recipe=PikaAVRecipe(audio_steps=10),
    video_crop=(2, 0, 2, 0),
)
```

## Choose the reference contract

For a new shot informed by appearance photos, use the [Pika reference runtime](./pika-reference-weights); it owns a separate Ref trunk. For a source film with an already-defined gesture, use [Remake](./remake).


<span id="bounded-decoder-tile-batches" aria-hidden="true"></span>

## Original BF16 implementation {#original-bf16-reference-execution}

Use the original upstream environment to compare Pika output or integrate a released upstream FL/Ref model. Pin the upstream source and model files in that environment and release the runtime after the last request.

```python
from pathlib import Path
from vflash.pipeline.pika_flex import PikaFlexRequest
from vflash.pipeline.pika_flex_runtime import PikaFlexRuntime

runtime = PikaFlexRuntime(
    source_root=Path("Pika-H3-Flex"),
    base_path=Path("models/MiniMax-H3"),
    adapters_root=Path("models/Pika-H3-Flex"),
    trust_local_code=True,
)
try:
    result = runtime.generate(
        PikaFlexRequest(prompt="integrated_multimodal_description: [Shot 1] ...\n"
                               "overall_soundscape: ...\nnon_diegetic_music: N/A"),
        Path("outputs/take.mp4"),
    )
finally:
    runtime.close()
```
