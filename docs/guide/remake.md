# Edit a window of source footage

Use Remake when an existing shot supplies the action and timing. Prepare an `edit` window to change a scene or product surface, or a `swap` window for a replacement subject. The application selects the subject and prepares source-aligned references.

For a phone clip, screen recording or non-24-fps input, follow [prepare and finish footage](./source-window). Keep the preparation receipt to remove model padding after the edit.

## Decide what each input controls

The source supplies movement. A painted full scene specifies the picture at a particular instant. A standalone photo describes the subject or finish. Pinning a white-background catalog photo at frame zero tells the model to start on that white background.

[Select positions by action](./source-window#positions) to retain the beginning and end plus one or two observations. Split at cuts. For a surface change, inspect lines and reflections outside the painted region before running inference.

## Pass a prepared edit to the engine {#prepared-edit}

Choose the source interval and the edit mode before creating a `RemakeRequest`. Keep a copy of the decisions and the source-window receipt alongside the result. These bindings also work when a planner chose the edit from a brief.

| Creative input | Native binding |
| --- | --- |
| Scene change guided by the original clip | Use `mode="edit"`, the normalized source window, a prompt describing the change, and a still exported from that window. Use `RemakeReference(path)` for appearance or `frame=0` to pin the opening pose. |
| Product finish or character appearance | Supply an unpinned `RemakeReference`. Refer to the pictures in tuple order in the prompt. Use `mode="swap"` for a prepared replacement. |
| Edited picture at a specific instant | Supply `RemakeReference(path, frame=n)` on the normalized window clock. A window accepts up to four pictures in total. |
| Action that must follow the source | Write the structured H3 editing prompt with its numbered shots. Convert source observations into `RemakeMotionCue` values on the same clock. Frame zero is the start of this window. |
| Brief, transcript or analysis-only picture | Use its observations to write the prompt. Send only materials selected for model conditioning in the request. |
| Original sound or new dialogue | Keep the source/window audio clock through finishing. For an uploaded line, follow [recorded performance](#recorded-performance) and [speaker turns](#speaker-turns). |

Export the source pin using the [normalized footage and its receipt](./source-window).

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 pins --receipt prepared/window.json --frames 0
```

Decode the finished file and check both its picture count and soundtrack against the source-window receipt. Use a new execution directory for a changed prompt or media binding.

## Prepare the environment

Install the wheel’s `remake-client` extra for the caller. Provision the local Comfy runtime separately using [Viggle’s pinned setup](https://huggingface.co/Viggle/Viggle-Remake/blob/7e5be143702dd53b9154482de673b8519ed2d4d6/COMFYUI.md), ComfyUI revision `355cd6b14c92c19ac3188fe528e47a3f21ef5178`, the premerged INT8 model for the selected mode and its original VAEs. Register the Vflash conditioning nodes in that environment.

```bash
git clone --branch v0.39.0 --depth 1 https://github.com/Hansimov/vflash.git
cd vflash
python -m pip install '.[remake-client]'
```

```python
from vflash.pipeline.remake_conditioning import NODE_CLASS_MAPPINGS
```

## Prepare the source and target

Use a local H.264 MP4 on a 24 fps clock with square pixels, zero start time and matching canvas. Normalize rotation first. Use a target pin at an exact model frame only for a complete edited picture at that moment. A catalog photo can guide appearance as an unpinned reference. For a preserved soundtrack, check the final audio stream; for silence, request `silent`.

To supply a portrait or product photograph independently of a frame, fit it to the selected video's model scale. The packaged command reads the display orientation and saves the selected region alongside its grid-aligned PNG.

```bash
python -m pip install "Pillow>=13,<14"
vflash prepare-remake-appearance portrait.jpg portrait-view --receipt prepared/window.json --box 250 40 740 650
```

Pass `RemakeReference(Path("portrait-view/appearance.png"))` for appearance guidance. Use `frame=n` for a complete edited picture aligned to a source instant. Version 0.30 also accepts a mixture of timed scenes and independent appearance pictures.

### Select a view of the portrait or location {#reference-view}

The selected view and fitted appearance come from the same decoded crop. Both PNGs and their SHA-256 values are saved in the output directory.

Choose left, top, right and bottom on the upright photo’s 0 to 1000 grid. Omit `--box` for the whole image and choose a new output directory. Give `portrait-view/view.png` to the image editor and use `portrait-view/appearance.png` as the independent reference for this video window. Both use the same original pixels. Frame the face and hair when retaining source clothes. For a setting, include enough of its layout and inspect bystanders at the edges.

### Compare products in the same shot

To make three complete versions, prepare the source window once. Give each version its own product photo and execution directory. Reuse the source, dimensions, frame count and seed. Paint a separate opening frame for each version if you need to control the object's position or its contact with a hand.

```bash
vflash prepare-remake-appearance tote.png tote-product --receipt prepared/window.json
vflash prepare-remake-appearance shoulder.png shoulder-product --receipt prepared/window.json
vflash prepare-remake-appearance flap.png flap-product --receipt prepared/window.json
```

In the Python request below, use the photos for **one** version at a time. For example, the first version can use `RemakeReference(Path("tote-product/appearance.png"))` by itself or after a tote-specific opening pinned to frame zero. Set separate output and execution directories before submitting the next version. Record the photo, request and finished file together so a resumed run retrieves the intended product.

Finish each full video against the same source receipt. Compare frames at the same time and inspect the product outline, the handle and the fingers around it. A common seed leaves room for movement and small hardware details to differ.

### Combine a scene frame with an appearance photo

For an edit changing a presenter and a setting, use the first picture for the desired scene at frame zero and a second picture for the presenter’s appearance. Picture numbers in the prompt follow tuple order. A window accepts up to four pictures.

```python
from pathlib import Path
from vflash.pipeline.remake import RemakeReference

references = (
    RemakeReference(Path("edited-opening.png"), frame=0),
    RemakeReference(Path("portrait-view/appearance.png")),
)
```

Pass this tuple to `RemakeRequest(references=references, ...)` in the execution example below. Each timed picture must match the prepared window canvas exactly. Frame zero starts at the beginning of that window. An independent portrait or product photo keeps its own composition. People in a location photo can influence the result. Use a photograph of the empty location when you want only its setting. Review the original gestures, people at the edges and product shape throughout the delivered clip.

### Budget the four reference pictures

A timed frame and an independent photo each occupy one slot. With one portrait you can guide the opening, a distinctive action and the end. With two photos you can guide two instants. Choose the interior instant by inspecting the source, especially when the visible side of a product changes briefly.

In the [three-second source-window example](./source-window), the active frames are 0–71. If the meaningful action occurs at frame 35, export the three source pictures together.

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 action-pins \
  --receipt prepared/window.json --frames 0 35 71
```

Edit each exported PNG on its own canvas. Keep the hand, contact point, camera angle and visible surface from **that instant**. Use the same new identity or finish across all three. Pass the three edited files with their original frame numbers and the portrait without a frame number. Verify the result just before and after the contact as well as at the pins.

The optional `keyframe_until` parameter is a sigma threshold between 0 and 1, default 0.9. Lower values keep the keyframes active into later denoising steps. Video timestamps still come from the frame numbers.


## Keep a held item or a brief graphic through an edit

For a background replacement, inspect a source frame where the hand and item overlap the old background. Edit that frame on the full model canvas and check that the fingertips, held item and contact point remain. For a short overlay, inspect frames before its appearance, late in the visible interval and after it disappears. Select up to four useful references within each window. Check both transitions in the finished film.

Use [the frame exporter](./source-window) to create `pins/frames.json`. Save your edited PNGs under the same filenames in `edited/`. The manifest carries the precise frame numbers and original order. Pass the resulting tuple as `references` in the request below.

```python
import json
from pathlib import Path
from vflash.pipeline.remake import RemakeReference

pins = Path("pins")
edited = Path("edited")
references = tuple(
    RemakeReference(edited / row["file"], frame=row["frame"])
    for row in json.loads((pins / "frames.json").read_text())
)
```

The [upstream prompt guide](https://huggingface.co/Viggle/Viggle-Remake/blob/main/PROMPTING.md) explains how the frame indices and six prompt sections work together.


<span id="extended-canvas-preview" aria-hidden="true"></span>

## Inspect a complete example {#motion-example}

From a checkout of this repository, install the Remake client and put FFmpeg and FFprobe on your path. The [example script](https://github.com/Hansimov/vflash/blob/main/scripts/remake_example.py) creates a moving red square and a 440 Hz tone locally. Preparation builds the actual inference graph on CPU. It does not contact a model server.

```bash
python -m pip install ".[remake-client]"
python scripts/remake_example.py prepare motion
python scripts/remake_example.py inspect motion
```

Open `motion/input/window.mp4` beside the three gold targets. The source clock is 24 fps. Frames 0, 35 and 71 are the first, middle and last edited pictures. The 480 × 480 model window contains 72 visible frames followed by 18 repeated frames. Seed 42 stays fixed. The model receives no audio condition and returns silent video. Delivery restores the prepared tone.

For inference, point a dedicated local Remake runtime at `motion/input` and `motion/output`. The following call runs inside the application that owns its endpoint and stop callback. Use a fresh directory per execution.

```python
from pathlib import Path
from scripts.remake_example import run
from vflash.pipeline.remake_execution import LocalRemakeRuntime

run(Path("motion"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
    stop_runtime=runtime_owner.stop_and_confirm)
```

After completion you can shut down the runtime. Keep all files in place. Recover offline to a new MP4, including after the caller lost the completed result.

```bash
python scripts/remake_example.py recover motion --output gold.mp4
```

Check for 72 frames and one audio track. Changing the source, pictures, prompt or model artifact invalidates recovery. If completion is uncertain, the owner must reconcile the recorded submission ID. The recovery command never submits work.

### Save only the projected picture {#visible-picture}

Keep the first result for comparison. Prepare a second directory and point the local runtime at its input and output.

```bash
python scripts/remake_example.py prepare short --visible-picture
python scripts/remake_example.py inspect short --visible-picture
```

Expect `model_frames=90` and `saved_shape=[480,480,72]`. Use the same imports and runtime owner as above.

```python
run(Path("short"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
    stop_runtime=runtime_owner.stop_and_confirm, visible_picture=True)
```

```bash
python scripts/remake_example.py recover short --visible-picture --output short.mp4
ffprobe -v error -show_entries stream=codec_type,nb_frames,duration -of json short.mp4
```

Expect 72 frames and three seconds of sound. Keep the inputs and targets on the full canvas. Use the full output above for history prefixes, model sound or subsequent edits that need the padded window. Recovery must use the original choice. See [non-square pictures and single encoding](./source-window#one-encode).

### How much to decode for 39 frames {#short-take}

Use a fresh directory for a 1.625-second motion. Install the same wheel in the client and the Python environment serving the graph. Restart the server if it has loaded earlier nodes. Preparation and inspection use only the CPU.

```bash
python scripts/remake_example.py prepare closeup --short-take
python scripts/remake_example.py inspect closeup --short-take
```

The three pins land on frames 0, 19 and 38. `model_frames=90` covers conditioning and sampling. `planned_decode_frames=56` includes the next chunk needed to blend the tail. `saved_shape=[480,480,39]` describes the file on disk. Use the existing local runtime and stop callback from the [complete example](#motion-example).

```python
from pathlib import Path
from scripts.remake_example import run
from vflash.pipeline.remake_execution import LocalRemakeRuntime

receipt = run(Path("closeup"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
              stop_runtime=runtime_owner.stop_and_confirm, short_take=True)
```

```bash
python scripts/remake_example.py recover closeup --short-take --output closeup.mp4
ffprobe -v error -show_entries stream=codec_type,nb_frames,duration -of json closeup.mp4
```

Recover with the same directory, pictures, options and execution receipt. Inspect the last four frames and check that the sound covers all 1.625 seconds. Use another execution directory to change the encoder, visible duration or input pictures.

[Calculate the decode extent and choose an encoder](./source-window#temporal-decode)

## Run once and recover

Place the preceding guide’s `prepared/window.mp4` and `prepared/window.json` in the Comfy input directory. Edit the opening frame on that same canvas and save it there as `edited-opening.png`. Put the six-section H3 editing prompt in `prompt.txt` in your working directory. This product edit reads its frame count, canvas and soundtrack directly from the preparation receipt.

The following integration fragment assumes a runtime owner that can stop and confirm its process. Give each execution a fresh journal directory. After a caller restart, `recover_completed_remake` can read a completed execution with the original request, directories and unchanged files. For a pending or uncertain execution, reconcile its recorded ID before further work.

Use the exported `frame-000.png` to paint the opening. For a later pin, pair that picture with its own zero-based index from the exported manifest.

```python
import json
from pathlib import Path
from vflash.pipeline.remake import RemakeReference, RemakeRequest
from vflash.pipeline.remake_execution import LocalRemakeRuntime, execute_remake

inputs = Path('/srv/remake/input')
window = json.loads((inputs / 'window.json').read_text())
request = RemakeRequest(
    source=inputs / 'window.mp4',
    prompt=Path('prompt.txt').read_text(),  # Original H3 six-section editing prompt.
    mode='edit', frames=window['model_frames'],
    width=window['width'], height=window['height'],
    references=(RemakeReference(inputs / 'edited-opening.png', frame=0),),
    soundtrack=window['soundtrack'], seed=0,
)

# runtime_owner is the application's existing allocation/process controller.
# Its stop_and_confirm() must stop this runtime and return True after confirmation.
result = execute_remake(
    request,
    input_directory=inputs,
    output_directory=Path('/srv/remake/output'),
    execution_directory=Path('/srv/remake/executions/window-001'),
    runtime=LocalRemakeRuntime('http://127.0.0.1:8188'),
    stop_runtime=runtime_owner.stop_and_confirm,
    timeout_seconds=600,
    cancel_check=runtime_owner.cancelled,
)
print(result['artifact'], result['media'])
```

Pass the returned `artifact` path to the [finish command](./source-window). If the export is longer than the selected footage, check that the receipt belongs to this window and compare the exported frame count with its `content_frames`.

## Revise a shot on one resident lane

Set `reuse_source_encoding=True` on the first request and each revision. Submit them sequentially to the same owned Comfy process with node-output caching enabled (for example, `--cache-classic`). Keep the prepared source file immutable at the same path. Each revision can change its prompt, ordered pictures or seed and needs its own execution directory.

```python
from dataclasses import replace

first = replace(request, reuse_source_encoding=True)
revision = replace(first, prompt="Give the same ceramic surface a blue glaze.")
```

The first call encodes the source at its normal position in the conditioner. Subsequent calls can reuse the CPU copy in the VAE’s original dtype. Source pixels, VAE instance and full- or half-size mode must match. A different source, an evicted graph entry or a new server needs a fresh encode. The cache belongs to the runner's graph and ends with it. Keep each tenant's inputs and cache within its owned runtime. The default request continues to use ordinary conditioning.

On a single RTX PRO 6000, three warm 90-frame, 480 × 480 edits with sound took 16.5–16.6 s with source reuse and 19.8–20.4 s with ordinary encoding. The source and final sampler tensors matched in the paired renders. Repeated H.264 exports from the same decoded frames can vary. Compare model tensors separately when checking exact reuse. These timings cover an already running lane.

## Edit filmed motion and recorded speech {#recorded-performance}

Identify the visible speaker in the shot description. Give each observed movement a zero-based frame on this window’s 24 fps clock. Put a mono or stereo PCM WAV in the runner’s input directory, aligned to the start of the window. Use `audio_condition="source"` when the source video already contains the aligned recording.

```python
from dataclasses import replace
from vflash.pipeline.remake import RemakeMotionCue

take = replace(request, audio_condition=input_directory / "line.wav",
               soundtrack="silent", reuse_source_encoding=True,
               motion_cues=(RemakeMotionCue(24, "Her right hand touches the cup."),
                            RemakeMotionCue(48, "She lifts the cup to chest height.")))
```

Choose `soundtrack="silent"` to skip model audio decoding when delivering the uploaded recording separately. Mux that recording on the same clock. Choose `soundtrack="preserve"` to decode the model’s sound. Use a fresh execution directory for each revision.

## Select a visible speaker {#speaker-turns}

When replacing existing words or pauses, run the optional visual speech pass. Times are output milliseconds. A position identifies the face on a 0–1000 grid from top left. The pass renders the selected face and copies the aligned AAC track. Give positions for multiple speakers. Frames without an identifiable target retain the input picture.

```python
from vflash.media.recorded_speech import SpeakerTurn, deliver

deliver(source, output, models, (SpeakerTurn(250, 3600, (420, 360)),))
```

Install PyTorch, Diffusers, Transformers, OpenCV and safetensors. The model directory contains the MuseTalk 1.5 UNet config and FP16 safetensors, the SD ft-mse VAE, Whisper Tiny and the YuNet 2023mar detector. Retain the upstream model licenses. [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

Download these upstream revisions. Run the preparation example with the three local model directories and the detector to create the directory accepted by `deliver`. Conversion runs on the CPU and needs PyTorch and safetensors. [MuseTalk 1.5](https://huggingface.co/TMElyralab/MuseTalk/tree/c9ac4cdcedcae22c186fbbf67261961e246c4760) · [SD ft-mse VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) · [Whisper Tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) · [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [prepare_recorded_speech.py](https://github.com/Hansimov/vflash/releases/download/v0.39.0/prepare_recorded_speech.py)

```bash
python prepare_recorded_speech.py --musetalk ./MuseTalk --vae ./sd-vae-ft-mse \
  --whisper ./whisper-tiny --detector ./face_detection_yunet_2023mar.onnx --output ./speech-models
```
