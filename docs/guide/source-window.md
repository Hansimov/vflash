# Take one action from a source clip to delivery

Run this three-second round trip on a CPU. It produces a model window, editable PNGs tied to the original timeline and a cropped preview. Use it to check timing before you spend GPU time. For an actual edit, substitute the [Remake result](./remake#prepared-edit) in step 4.

## 1 Choose a continuous take

Install FFmpeg and FFprobe. These commands install the frame-selection dependencies and make five seconds of footage with a tone. You can substitute your own H.264 MP4.

```bash
python -m pip install "vflash[remake-client] @ https://github.com/Hansimov/vflash/releases/download/v0.39.0/vflash-0.39.0-py3-none-any.whl"
ffmpeg -v error -n -f lavfi -i testsrc2=size=640x360:rate=30:duration=5 -f lavfi -i sine=frequency=440:duration=5 -c:v libx264 -pix_fmt yuv420p -c:a aac source.mp4
python -m vflash.media.remake_footage prepare source.mp4 prepared --width 512 --height 512 --start 1 --duration 3 --soundtrack preserve
```

Start time is relative to the first displayed picture. The interval includes its start and excludes its end. An off-grid cut uses the picture already on screen. Keep `window.mp4` beside `window.json`. The digest distinguishes takes with identical dimensions. Choose a new directory on each run.

| Check | Value in this example | What it means |
| --- | --- | --- |
| Source interval | 1 to 4 seconds | Align action and sound here |
| Visible rectangle | 512 × 288 at (0,112) | Display rotation and pixel aspect are applied before fitting |
| Content | 72 frames at 24 fps | Positions 0–71 are valid |
| Model window | 90 frames at 512 × 512 | The last 18 pictures repeat with silence |
| Delivery | 72 frames at 512 × 288 | Border and tail padding removed |

A model window has 90–345 frames on the `5 + 17k` grid. Split material longer than 14.375 seconds by shot and keep a receipt per window. A delayed track keeps its leading silence. Choose `--soundtrack silent` for a source without audio.

## 2 Choose one to four positions {#positions}

Pick one command. Each writes to its own new directory so you can compare selections.

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 events --receipt prepared/window.json --events 18 43
python -m vflash.media.remake_footage frames prepared/window.mp4 suggested --receipt prepared/window.json --auto
python -m vflash.media.remake_footage frames prepared/window.mp4 exact --receipt prepared/window.json --frames 43 0 71
python -m vflash.media.remake_footage frames prepared/window.mp4 clock --receipt prepared/window.json --source-times 2.25 1
```

| Selection | Use it when | Expected result |
| --- | --- | --- |
| `--events` | You observed a key action and want both endpoints | 0, 18, 43, 71. With more than two internal events, the selector ranks the remaining observations by how much their pictures depart from interpolation |
| `--auto` | You want a first set of frames to inspect | Samples thumbnails every six frames and looks for sustained local changes relative to both neighbors. A static shot may yield only the endpoints |
| `--frames` | You know the positions or need an open slot for a product photo | Manifest order is 43, 0, 71 |
| `--source-times` | Notes refer to the original take | 2.25 seconds minus the 1 second trim lands on frame 30. Two times mapping to one frame are rejected |

Automatic selection cannot identify contact, speech or object identity. A brief light, a logo emerging from occlusion or the tick of a watch may need an explicit pin. Thumbnails choose times only. The PNGs come from the full model canvas. Keep cuts, generated history and repeated padding outside the selection interval.

## 3 Guide the edit

Read `events/frames.json` and inspect the corresponding PNGs. Work on copies, retaining all 512 × 512 pixels including the bars.

- **Post-production**. Change the signal lights as a train passes through a tunnel. Inspect the instant they light up, the obstruction and their reappearance. Check reflections in motion and listen for wheel sounds at the joints.
- **Product shot**. Change the front panel of a sliding storage drawer. Check the handle, seams and printed name. Select three explicit frames if you need the fourth slot for a material photograph.

Set `RemakeRequest.frames` to the receipt’s `model_frames`. Bind each painted scene to its manifest `frame`. Leave a separate appearance photo unpinned. Both roles share four slots. Follow [Remake](./remake) to generate a complete window.

## 4 Deliver and listen {#delivery}

Use the prepared source as a stand-in to check timing. For an edit, replace only the first filename after `finish` with the model output.

```bash
python -m vflash.media.remake_footage finish prepared/window.mp4 review.mp4 --receipt prepared/window.json --original-audio prepared/window.mp4
ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames,duration -of json review.mp4
```

Use `--original-audio` to restore the matching track after a silent or truncated model output. Omit it to use the model file’s own track when the receipt requires sound. Decoded samples must cover the selected interval continuously. Encoded silence counts as coverage. Older standalone receipts still check geometry and duration. Only paired receipts with a digest identify the original file.

Listen near both ends. Pause between pins and inspect occlusions, reflections, lettering and motion continuity. Keep the intermediates. For a second edit, prepare the delivery again and use its new frame numbers.

### Music or narration

This example assumes that the replacement starts at zero and covers the entire picture. Keep the video stream and start step 1 with the resulting file.

```bash
ffmpeg -n -i source.mp4 -i narration.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest narrated.mp4
```

### Keep the AAC packets from a whole take

With 0.36.1 or later, prepare a complete short take. The original picture and AAC streams must both start at zero and end together on a 24 fps boundary. The original track can then be copied directly even if the model window has repeated tail frames. Try this with the five-second source from step 1.

```bash
python -m vflash.media.remake_footage prepare source.mp4 full --width 512 --height 512
python -m vflash.media.remake_footage finish full/window.mp4 master.mp4 --receipt full/window.json --original-audio source.mp4
```

When the receipt includes `original_aac_source_sha256`, pass the original file to `--original-audio`. The result reports `audio_delivery` as `source_aac_copy` after checking the file identity and continuous decoded coverage. For a trim, delayed track, unequal durations or an earlier receipt, use the paired `window.mp4` for aligned re-encoding. For a real edit, replace only the first filename after `finish` with the model result.

## Check the picture and soundtrack separately

Start between two source frames and the first output picture is the one still on screen at that instant. Each subsequent sample advances by 1/24 second on the same source clock. On a 25 fps source, 0.039 seconds selects frame 0 and 0.040 seconds selects frame 1. A picture starting exactly at the end of the selection falls outside it.

A model result that fills the entire active window may skip a second lossy encode. Try this with a complete 90-frame clip. The example stands in the prepared video for the model result to isolate delivery.

```bash
ffmpeg -n -v error -f lavfi -i testsrc2=size=640x480:rate=24:duration=3.75 -f lavfi -i sine=frequency=520:sample_rate=48000:duration=3.75 -c:v libx264 -pix_fmt yuv420p -c:a aac take.mp4
python -m vflash.media.remake_footage prepare take.mp4 work90 --width 640 --height 480
python -m vflash.media.remake_footage finish work90/window.mp4 ready.mp4 --receipt work90/window.json --original-audio take.mp4
```

Read the two optional receipt fields independently.

- `picture_delivery=model_h264_copy` means the full progressive 8-bit 4:2:0 H.264 picture passed the clock check and the model packets were reused. Trimming off padding, cropping or joining multiple parts uses filtered encoding.
- `audio_delivery=source_aac_copy` means the original AAC track was restored from the complete take bound to this preparation receipt. Muting and audio alignment remain independent.

Each field appears only for its corresponding copy path. For a real edit, replace the first video after `finish` with the model result at the same canvas size and frame count. Check the beginning, end, fast motion and brief occlusions. Packet reuse preserves the rendered image. It cannot recover strokes already lost during generation.


## Trim before the first encode {#one-encode}

In step 1 the model sees 90 pictures at 512 × 512. The audience needs 72 pictures at 512 × 288 starting at row 112. For a standalone shot, keep the full input and guides. Apply this choice to the [prepared request](./remake#prepared-edit).

```python
import json
from dataclasses import replace
from pathlib import Path
from vflash.media.remake_window import Window

window = Window.read(json.loads(Path("prepared/window.json").read_text()))
assert window.visible.shape == (512, 288, 72)
request = replace(request, soundtrack="silent", visible_picture=window.visible)
```

Use a runtime with ImageCropV2 for margins and ImageFromBatch for repeated tail frames. Each node is used only when needed. Sampling and decoding stay unchanged. Save the silent result as take-visible.mp4 and finish the take.

```bash
python -m vflash.media.remake_footage finish take-visible.mp4 final.mp4 --receipt prepared/window.json --visible-picture --original-audio prepared/window.mp4
ffprobe -v error -show_entries stream=codec_type,width,height,duration,nb_frames -of json final.mp4
```

Check for `picture_delivery=model_h264_copy`, inspect frames 0 and 71 and listen to the recording. Cropping happens on uncompressed pixels. Packet reuse still depends on format and timing checks. Omit the switch for a full output. Size alone cannot identify content. Keep the request, paired window and completion record. Try the [moving square](./remake#visible-picture) to test recovery.

## Calculate the decode extent {#temporal-decode}

H3 finalizes 17 frames per temporal group. Five more frames must blend with the following group until the actual end of the model window. Decoding two groups gives 39 frames, but the final frames would miss the contribution from group three. Decode that group too, then trim to 39.

| Visible frames | Latent time positions | Decoded frames |
| --- | ---: | ---: |
| 1–17 | 7 | 22 |
| 18–34 | 12 | 39 |
| 35–51 | 17 | 56 |
| 52–68 | 22 | 73 |
| 69–90 | 27 | 90 |

Inspect a 90-frame window with the following code. Both options are independent. They require a single take with `visible_picture` and a separate soundtrack.

```python
from dataclasses import replace
from vflash.pipeline.remake_delivery import DecodeSpan

plan = DecodeSpan(model_frames=90, visible_frames=39)
assert (plan.tokens, plan.decoded_frames) == (17, 56)
request = replace(request, soundtrack="silent", visible_picture=window.visible,
                  decode_visible_prefix=True, visible_encoding="detail")
```

- `decode_visible_prefix=True` reduces work only at video decode. Sampling, visual references and audio conditioning stay complete. An unfamiliar temporal layout or latent shape falls back to a full decode. Savings depend on how many groups can be skipped.
- `visible_encoding="detail"` uses bounded H.264 frame threading, the fast preset, CRF 17 and 8-bit sRGB with 4:2:0 chroma. Use it on the first encode for fine lines, engraving or fabric. Files can grow. The serving environment needs PyAV with libx264. A higher bitrate cannot restore previously lost detail or correct lettering changed by the model.
- The defaults are full decoding and `"standard"` encoding. Recover a previous execution with its original options. Check pixels before encoding and the original audio track separately. Two MP4 hashes alone cannot tell you whether sampling, decoding or compression differed.
