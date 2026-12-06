"""Apply a recorded voice to the selected visible speaker of an already timed shot."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class SpeakerTurn:
    start_ms: int
    end_ms: int
    # Position of the speaking face in the original upright image, on a 0..1000 grid.
    position: tuple[int, int] | None = None


def select_face(faces, position, previous, width, height):
    """Associate a detected face with its speaker after a short occlusion."""
    if len(faces) == 0:
        return None
    anchors = [(v[0] + v[2] / 2, v[1] + v[3] / 2) for v in faces]
    if previous is not None:
        target = previous
    elif position is not None:
        target = position[0] * width / 1000, position[1] * height / 1000
    elif len(faces) == 1:
        return faces[0]
    else:
        return None
    distances = sorted(
        (math.hypot((x - target[0]) / width, (y - target[1]) / height), i)
        for i, (x, y) in enumerate(anchors)
    )
    distance, i = distances[0]
    if distance > (0.17 if previous is not None else 0.30):
        return None
    if len(distances) > 1 and distances[1][0] - distance < 0.035:
        return None
    return faces[i]


class SpeechModel:
    def __init__(self, root, device):
        import torch
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.bfloat16
        options = {"torch_dtype": self.dtype, "local_files_only": True}
        with torch.device("meta"):
            self.unet = UNet2DConditionModel.from_config(
                json.loads((root / "unet/config.json").read_bytes())
            )
        self.unet.load_state_dict(load_file(str(root / "unet/model.safetensors")), assign=True)
        self.unet.eval().to(device=device, dtype=self.dtype)
        self.vae = AutoencoderKL.from_pretrained(root / "vae", **options).eval().to(device)
        self.whisper = (
            WhisperModel.from_pretrained(root / "whisper", **options).encoder.eval().to(device)
        )
        self.features = WhisperFeatureExtractor.from_pretrained(
            root / "whisper", local_files_only=True
        )
        angles = torch.arange(50)[:, None] * torch.exp(
            torch.arange(0, 384, 2) * (-math.log(10000) / 384)
        )
        self.position = (
            torch.stack((angles.sin(), angles.cos()), -1)
            .reshape(1, 50, 384)
            .to(device, self.dtype)
        )

    def encode_audio(self, pcm):
        import torch

        pieces = []
        for offset in range(0, len(pcm), 480000):
            chunk = pcm[offset : offset + 480000]
            feat = self.features(chunk, sampling_rate=16000, return_tensors="pt").input_features
            hidden = self.whisper(
                feat.to(self.device, self.dtype), output_hidden_states=True
            ).hidden_states
            count = (len(chunk) + 319) // 320
            pieces.append(torch.stack(hidden, dim=2)[:, :count].cpu())
        return torch.cat(pieces, dim=1)

    def images(self, crops, features, times, fps):
        import numpy as np
        import torch

        raw = (
            torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.device, self.dtype)
            / 127.5
            - 1
        )
        masked = raw.clone()
        masked[:, :, 128:] = -1
        masked_latent, full_latent = (
            self.vae.encode(torch.cat((masked, raw))).latent_dist.mode().chunk(2)
        )
        latent = torch.cat((masked_latent, full_latent), dim=1) * self.vae.config.scaling_factor
        pad = 2 * math.ceil(50 / float(fps))
        patches = features.new_zeros(len(times), 10, 5, 384)
        for i, seconds in enumerate(times):
            start = int(seconds * 50) - pad
            left, right = max(0, start), min(start + 10, features.shape[1])
            if right > left:
                patches[i, left - start : right - start] = features[0, left:right]
        audio = patches.flatten(1, 2).to(self.device, self.dtype) + self.position
        predicted = self.unet(
            latent, torch.tensor([0], device=self.device), encoder_hidden_states=audio
        ).sample
        image = (
            self.vae.decode(predicted / self.vae.config.scaling_factor).sample * 0.5 + 0.5
        ).clamp(0, 1)
        return (image.permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)


def deliver(
    source: Path, output: Path, root: Path, turns: tuple[SpeakerTurn, ...], *, device="cuda"
):
    """Use the clip's aligned audio and preserve its complete picture and AAC clock."""
    import cv2
    import numpy as np
    import torch

    if not turns or len(turns) > 1024 or output.exists() or device not in ("cpu", "cuda"):
        raise ValueError("Select bounded speaker turns and a new output")
    for i, t in enumerate(turns):
        if (
            not 0 <= t.start_ms < t.end_ms <= 3600000
            or (i and turns[i - 1].end_ms > t.start_ms)
            or (
                t.position is not None
                and (
                    len(t.position) != 2
                    or any(type(v) is not int or not 0 <= v <= 1000 for v in t.position)
                )
            )
        ):
            raise ValueError("Use ordered speaker turns on the video clock")
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(source)]
        )
    )
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    if not any(
        s["codec_type"] == "audio" and s["codec_name"] == "aac" for s in probe["streams"]
    ):
        raise ValueError("The recorded performance requires its aligned AAC soundtrack")
    width, height, count = int(video["width"]), int(video["height"]), int(video["nb_frames"])
    fps = Fraction(video["avg_frame_rate"])
    if not (1 <= fps <= 60 and 0 < count <= 3600 * fps and width * height <= 8500000):
        raise ValueError("Use constant-rate footage within the delivery envelope")
    cv2.setNumThreads(1)
    detector = cv2.FaceDetectorYN.create(
        str(root / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.75
    )
    scale = min(1, 800 / max(width, height))
    size = (max(32, round(width * scale)), max(32, round(height * scale)))
    detector.setInputSize(size)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        model = SpeechModel(root, device)
        duration = float(count / fps)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-t",
                str(duration),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        pcm = np.frombuffer(raw, np.float32)
        if not len(pcm):
            raise ValueError("The selected recording is empty")
        features = model.encode_audio(pcm)
        take = Path(scratch) / "visual.mp4"
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-threads",
            "2",
            str(take),
        ]
        cap = cv2.VideoCapture(str(source))
        written = 0
        matched = [0] * len(turns)
        turn = 0
        previous = None
        with subprocess.Popen(args, stdin=subprocess.PIPE) as pipe:
            try:
                while written < count:
                    frames, active, crops, clocks = [], [], [], []
                    for i in range(written, min(written + 4, count)):
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError("The source ended before its declared frame count")
                        frames.append(frame)
                        ms = float(i / fps) * 1000
                        while turn < len(turns) and ms >= turns[turn].end_ms:
                            turn += 1
                            previous = None
                        if turn == len(turns) or ms < turns[turn].start_ms:
                            continue
                        _, rows = detector.detect(cv2.resize(frame, size))
                        if rows is None:
                            previous = None
                            continue
                        rows = rows.copy()
                        rows[:, :14] /= scale
                        f = select_face(rows, turns[turn].position, previous, width, height)
                        if f is None:
                            previous = None
                            continue
                        x, y, w, h = map(float, f[:4])
                        previous = (x + w / 2, y + h / 2)
                        if min(w, h) < 30:
                            continue
                        nose_y = float(f[9])
                        bottom = min(height, round(y + h * 1.055))
                        top = max(0, round(2 * nose_y - (y + h)))
                        left, right = max(0, round(x)), min(width, round(x + w))
                        if right - left < 24 or bottom - top < 24:
                            continue
                        crop = frame[top:bottom, left:right, ::-1]
                        crops.append(
                            cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                        )
                        clocks.append(ms / 1000)
                        mouth = (
                            (float(f[10]) + float(f[12])) / 2 - left,
                            (float(f[11]) + float(f[13])) / 2 - top,
                        )
                        active.append((len(frames) - 1, left, top, right, bottom, mouth))
                        matched[turn] += 1
                    if crops:
                        for pixels, (idx, x, y, right, bottom, mouth) in zip(
                            model.images(crops, features, clocks, fps), active, strict=True
                        ):
                            w, h = right - x, bottom - y
                            face = cv2.resize(pixels[..., ::-1], (w, h))
                            mask = np.zeros((h, w), np.uint8)
                            center = (round(mouth[0]), round(mouth[1]))
                            cv2.ellipse(
                                mask,
                                center,
                                (round(w * 0.32), max(3, round(h * 0.19))),
                                0,
                                0,
                                360,
                                255,
                                -1,
                            )
                            mix = (
                                cv2.GaussianBlur(mask, (0, 0), max(1.0, w * 0.035))[..., None]
                                / 255
                            )
                            roi = frames[idx][y:bottom, x:right]
                            roi[:] = np.round(roi * (1 - mix) + face * mix).astype(np.uint8)
                    for frame in frames:
                        pipe.stdin.write(frame.tobytes())
                    written += len(frames)
            finally:
                cap.release()
                pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError("Speech picture encoding failed")
        if not any(matched):
            return {"applied": False, "frames": count, "speaking_frames": matched}
        final = Path(scratch) / "final.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(take),
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(final),
            ],
            check=True,
        )
        final.replace(output)
        return {"applied": True, "frames": written, "speaking_frames": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--turns", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    turns = tuple(SpeakerTurn(**v) for v in json.loads(args.turns.read_bytes()))
    print(json.dumps(deliver(args.source, args.output, args.models, turns, device=args.device)))


if __name__ == "__main__":
    main()
