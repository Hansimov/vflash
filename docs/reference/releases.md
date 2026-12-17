# Upgrade to Vflash 0.36

## 0.39.0

Reduce H3 decode work for standalone short takes while retaining full sampling and boundary blending. Enable detail encoding separately. Previous executions recover with their original options. [Run a 39-frame take](../guide/remake#short-take) · [Choose an extent](../guide/source-window#temporal-decode)

## 0.38.0

Standalone edits can now drop margins and tail padding before encoding. The full input, cue positions, sampling and decoding are unchanged. Opt into silent visible output, recover against the same request and saved dimensions, and restore sound separately. Full windows remain the default. [Single encoding](../guide/source-window#one-encode) · [Run and recover](../guide/remake#visible-picture)

## 0.37.0

Sample selected video at exact display times. Reuse H.264 packets for complete, aligned model results while choosing audio independently. See the [picture and soundtrack example](../guide/source-window).

## 0.36.1

Restore [the original AAC packets](../guide/source-window#delivery) when an entire take starts at zero and both tracks have the exact delivery duration. Trims, delayed audio and older receipts retain the aligned-window path.

## 0.36.0

Choose positions, recover the matching audio and deliver one continuous take on the same clock.

- [Automatic selection and event times](../guide/source-window#positions) add `--auto` and `--events`. The `remake-client` extra now includes NumPy and Pillow. The base wheel retains an empty dependency list.
- Extract multiple pictures by presentation time in one pass. Preparation aligns audio and picture in one filter graph. Delivery reads the paired track directly.
- [Remake](../guide/remake) binds validated inputs before graph assembly. Existing version 1 receipts, graph node identities, execution directories and recovery procedures remain supported.

## 0.35.1

Use 0.35.1 to install Veda. The 0.35.0 source archive and its wheel omitted the SageAttention 1.0.6 license that the installer reads. This patch restores the file, includes the example scripts in the source archive and preserves the 0.35.0 inference code.

## 0.35.0

Give the Larry pass its own text in a prepared Pika text or first-frame request. Existing requests continue to reuse the picture prompt. [Soundtrack example](../guide/pika-flex#soundtrack-prompt)

## 0.34.0

An optional recorded-speech pass applies an aligned voice to the selected face after rendering. [Guide](../guide/remake#speaker-turns)

## 0.33.0

Bind filmed motion by frame and supply a recorded voice to the source editor. The model can use this voice while exporting picture only. [Run a recorded performance](../guide/remake#recorded-performance)

## 0.32.0

Remake requests can reuse one immutable source clip's VAE encoding across revisions on a resident lane. Enable `reuse_source_encoding` on the first and subsequent requests. Each revision keeps its own execution identity and result. [Source editing guide](../guide/remake#revise-a-shot-on-one-resident-lane)

## 0.31.2

The reference-view exporter fits the model canvas directly from the selected upright pixels. This avoids a second PNG decode while preserving both PNG files, their hashes and the selection receipt.

## 0.31.1

Extract target images by time on the original source clock with `frames --source-times`. Each exported frame records its original and local time. [Source-window guide](../guide/source-window)

## Changes from 0.30

Use `vflash prepare-remake-appearance` to publish a selected photo, its model-grid reference and a receipt with oriented pixel bounds and file hashes. [Prepare a reference view](../guide/remake#reference-view)

## Changes from 0.29

Remake can bind individual edited frames and independent appearance photographs in the same four-picture window. Each reference retains its original picture number. The caller can set the sampler’s keyframe sigma cutoff with `keyframe_until` (default 0.9). [Run the mixed-reference example](../guide/remake).

## Changes from 0.28

[Prepare and finish footage](../guide/source-window) adds two CPU commands for source editing. Select an interval of a recorded H.264 clip, fit its displayed picture to the model canvas, and use the receipt to remove letterboxing and repeated frames from a generated window. Preserved audio retains its offset from the original picture.

When a Remake request uses a long generated take as history, its selected interval is checked against the presentation clock. Reference geometry follows EXIF display orientation. Each reference supplies one still image.

### Companion tool for 0.29.0

The release attachment `remake_window.py` runs with the original wheel. Extract full-canvas target PNGs, check audio coverage, or finish a generated picture with sound from the original prepared window. [Versioned example and commands](https://github.com/Hansimov/vflash/blob/v0.29.0/docs/guide/source-window.md)

## Install the stable release

Install the wheel from [GitHub 0.31.2](https://github.com/Hansimov/vflash/releases/tag/v0.31.2) in a fresh environment and run `vflash prepare-remake-source --help`. Existing model snapshots and executor provisioning remain compatible. Docker image digests have a [separate inventory](https://github.com/Hansimov/vflash/blob/main/docker/images.json).

<span id="_0-16-1" aria-hidden="true"></span>
<span id="_0-17-0" aria-hidden="true"></span>
<span id="_0-18-0" aria-hidden="true"></span>
<span id="earlier" aria-hidden="true"></span>

[Earlier releases](https://github.com/Hansimov/vflash/releases)
