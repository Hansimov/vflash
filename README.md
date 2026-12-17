# Vflash

Generate video with sound or edit existing footage using MiniMax H3, PyTorch and Triton. Use a complete pipeline for MP4s, or integrate a resident inference session into your own service.

[中文](README.zh-CN.md) · [Documentation](https://hansimov.github.io/vflash/) · [Download 0.39.0](https://github.com/Hansimov/vflash/releases/tag/v0.39.0)

**Keep the tail of a short shot intact.** [Run the 39-frame example](https://hansimov.github.io/vflash/guide/remake#short-take). Condition and sample all 90 frames, decode 56 with the required H3 overlap, then save the first 39 and restore the original sound.

## Start with a task

| Task | Interface | Output |
| --- | --- | --- |
| [Generate from text or images](https://hansimov.github.io/vflash/guide/complete-pipeline) | H3Pipeline / CLI | MP4 |
| [Edit a source video](https://hansimov.github.io/vflash/guide/remake) | Remake | Edited clip and recovery journal |
| [Select a portrait or setting](https://hansimov.github.io/vflash/guide/remake#reference-view) | CPU and Pillow | Image-editor view, video appearance reference and receipt |
| [Generate with prepared Pika assets](https://hansimov.github.io/vflash/guide/pika-flex) | PikaAVRuntime | Video and a chosen soundtrack |
| [Serve a conditioning bundle](https://hansimov.github.io/vflash/reference/http-api) | HTTP | Native audiovisual latents |

## Inspect one shot before inference

For a local H.264 clip with sound, start on the CPU. After installing the wheel below, put FFmpeg and FFprobe on your path. These commands take the first three seconds and export the opening, two marked moments and the ending.

```sh
python -m vflash.media.remake_footage prepare take.mp4 cut --width 960 --height 544 --duration 3
python -m vflash.media.remake_footage frames cut/window.mp4 plates --receipt cut/window.json --events 18 43
```

Check `plates/frames.json` and the four PNGs. Edit the intended region on each full canvas and pass the painted pictures to [Remake](https://hansimov.github.io/vflash/guide/remake) at the recorded indices. [Suggest positions, restore sound and check the final frame](https://hansimov.github.io/vflash/guide/source-window)

## Install and select hardware

```sh
python -m pip install https://github.com/Hansimov/vflash/releases/download/v0.39.0/vflash-0.39.0-py3-none-any.whl
vflash doctor
```

[Installation](https://hansimov.github.io/vflash/guide/getting-started) · [GPU and memory requirements](https://hansimov.github.io/vflash/guide/profiles) · [Release notes](https://hansimov.github.io/vflash/reference/releases)

The code uses Apache-2.0. Model and adapter weights have their own terms. [Licenses and credits](https://hansimov.github.io/vflash/reference/license)
