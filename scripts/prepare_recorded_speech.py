"""Prepare FP16 speech inference assets from local copies of the upstream releases."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def prepare(musetalk: Path, vae: Path, whisper: Path, detector: Path, output: Path):
    import torch
    from safetensors.torch import load_file, save_file

    if output.exists():
        raise ValueError("Choose a new output directory")
    if detector.name != "face_detection_yunet_2023mar.onnx" or not detector.is_file():
        raise ValueError("Select the YuNet 2023mar ONNX model")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "models"
        for folder in ("unet", "vae", "whisper"):
            (stage / folder).mkdir(parents=True)
        unet = musetalk / "musetalkV15"
        shutil.copyfile(unet / "musetalk.json", stage / "unet/config.json")
        shutil.copyfile(vae / "config.json", stage / "vae/config.json")
        shutil.copyfile(whisper / "config.json", stage / "whisper/config.json")
        shutil.copyfile(
            whisper / "preprocessor_config.json", stage / "whisper/preprocessor_config.json"
        )
        shutil.copyfile(detector, stage / detector.name)
        files = [
            (unet / "unet.pth", stage / "unet/model.safetensors"),
            (
                vae / "diffusion_pytorch_model.safetensors",
                stage / "vae/diffusion_pytorch_model.safetensors",
            ),
            (whisper / "model.safetensors", stage / "whisper/model.safetensors"),
        ]
        for source, destination in files:
            state = (
                torch.load(source, map_location="cpu", weights_only=True, mmap=True)
                if source.suffix == ".pth"
                else load_file(str(source))
            )
            tensors = {
                name: (
                    value.to(torch.float16) if value.is_floating_point() else value
                ).contiguous()
                for name, value in state.items()
            }
            save_file(tensors, str(destination), metadata={"format": "pt"})
            del state, tensors
        stage.rename(output)
    return {"models": str(output), "face_detector": detector.name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("musetalk", "vae", "whisper", "detector", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
