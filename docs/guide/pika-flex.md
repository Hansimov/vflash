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

## Choose the reference contract

Use a first frame to fix the opening picture. For a new shot informed by appearance photos, use the [Pika reference runtime](./pika-reference-weights); it owns a separate Ref trunk. For a source film with an already-defined gesture, use [Remake](./remake).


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
