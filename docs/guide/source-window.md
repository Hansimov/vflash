# Take one action from a source clip to delivery

Run this three-second round trip on a CPU. It produces a model window, editable PNGs tied to the original timeline and a cropped preview. Use it to check timing before you spend GPU time. For an actual edit, substitute the [Remake result](./remake#prepared-edit) in step 4.

## 1 Choose a continuous take

Install FFmpeg and FFprobe. These commands install the frame-selection dependencies and make five seconds of footage with a tone. You can substitute your own H.264 MP4.

```bash
python -m pip install "vflash[remake-client] @ https://github.com/Hansimov/vflash/releases/download/v0.36.1/vflash-0.36.1-py3-none-any.whl"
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
