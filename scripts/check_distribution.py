"""Verify the public source archive and the wheel rebuilt from it."""

import argparse
import subprocess
import tarfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def check(folder: Path):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    stem = f"vflash-{version}"
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src/vflash"], cwd=ROOT
    ).split(b"\0")
    package = [Path(item.decode()) for item in paths if item]
    examples = [Path("scripts/prepare_recorded_speech.py"), Path("scripts/remake_example.py")]
    with (
        tarfile.open(folder / f"{stem}.tar.gz") as source,
        ZipFile(folder / f"{stem}-py3-none-any.whl") as wheel,
    ):
        for path in package + examples:
            name = f"{stem}/{path.as_posix()}"
            expected = (ROOT / path).read_bytes()
            part = source.extractfile(name)
            if part is None or part.read() != expected:
                raise ValueError(f"Source content differs for {path}")
            if path in package and wheel.read(path.relative_to("src").as_posix()) != expected:
                raise ValueError(f"Wheel content differs for {path}")
    print(f"Verified {len(package)} package files and {len(examples)} examples for {stem}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    check(parser.parse_args().dist)
