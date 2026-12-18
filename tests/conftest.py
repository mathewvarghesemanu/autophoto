from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from autophoto.config import config_from_dict
from autophoto.engine import EngineError
from autophoto.journal import Journal
from autophoto.metadata import ExifTool
from autophoto.pipeline import Processor

EXIFTOOL = shutil.which("exiftool") or "/opt/homebrew/bin/exiftool"
RT_CLI = shutil.which("rawtherapee-cli") or "/Applications/RawTherapee.app/Contents/MacOS/rawtherapee-cli"
SAMPLE_ARW_DIR = Path(os.environ.get("AUTOPHOTO_TEST_ARW_DIR", "~/Desktop/DCIM/100MSDCF")).expanduser()

# Face models are downloaded once per checkout, not once per test.
MODELS_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "models"

needs_exiftool = pytest.mark.skipif(not Path(EXIFTOOL).exists(), reason="exiftool not installed")
needs_rt = pytest.mark.skipif(not Path(RT_CLI).exists(), reason="RawTherapee not installed")


def sharp_scene(size=(640, 480), seed: int = 0) -> np.ndarray:
    """In-focus synthetic scene: gradient, crisp shapes and lines, mild noise."""
    rng = np.random.default_rng(seed)
    w, h = size
    grad = np.linspace(40, 200, w, dtype=np.float32)[None, :, None].repeat(h, 0).repeat(3, 2)
    img = grad.copy()
    for _ in range(25):
        x0, y0 = int(rng.integers(0, w - 10)), int(rng.integers(0, h - 10))
        x1, y1 = min(w, x0 + int(rng.integers(8, w // 3))), min(h, y0 + int(rng.integers(8, h // 3)))
        img[y0:y1, x0:x1] = rng.integers(0, 255, 3)
    img[:, ::23] = 255
    img[::31, :] = 0
    return np.clip(img + rng.normal(0, 3, (h, w, 3)), 0, 255).astype(np.uint8)


def make_jpeg(path: Path, size=(640, 480), dto: str | None = "2026:01:02 03:04:05",
              subsec: str | None = None, orientation: int | None = None,
              gps: tuple[float, float] | None = None, seed: int = 0) -> Path:
    """Synthetic photo with real EXIF written by exiftool."""
    path.parent.mkdir(parents=True, exist_ok=True)
    final, path = path, path.with_name(path.name + ".tmp.jpg")  # exiftool writes by extension
    img = sharp_scene(size, seed)
    Image.fromarray(img).save(path, "JPEG", quality=90)
    args = ["-overwrite_original", "-q"]
    if dto:
        args.append(f"-DateTimeOriginal={dto}")
    if subsec:
        args.append(f"-SubSecTimeOriginal={subsec}")
    if orientation:
        args.append(f"-Orientation#={orientation}")
    if gps:
        lat, lon = gps
        args += [f"-GPSLatitude={abs(lat)}", f"-GPSLatitudeRef={'N' if lat >= 0 else 'S'}",
                 f"-GPSLongitude={abs(lon)}", f"-GPSLongitudeRef={'E' if lon >= 0 else 'W'}"]
    if len(args) > 2:
        subprocess.run([EXIFTOOL, *args, str(path)], check=True)
    path.rename(final)
    return final


class FakeEngine:
    """Engine stand-in: decodes the source with Pillow (works for JPEG content even
    under a RAW extension), applies EXIF orientation and writes an sRGB JPEG."""

    name = "fake"

    def __init__(self, delay: float = 0.0):
        self.calls: list[Path] = []
        self.delay = delay

    def version(self) -> str:
        return "FakeEngine 1"

    def develop(self, source, target, md, kind, jpeg_quality):
        self.calls.append(source)
        if self.delay:
            time.sleep(self.delay)
        try:
            with Image.open(source) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
                im.save(target, "JPEG", quality=jpeg_quality, icc_profile=icc)
        except Exception as e:
            raise EngineError(f"cannot decode {source}: {e}") from e


@pytest.fixture
def env(tmp_path):
    """A source dir, output root and a factory for configured processors."""
    src = tmp_path / "src"
    src.mkdir()
    out = tmp_path / "out"

    def make(engine=None, **overrides):
        raw = {"sources": [str(src)], "output_root": str(out), "state_dir": str(tmp_path / "state"),
               "quality": {"models_dir": str(MODELS_CACHE)},
               "enhancement": {"enabled": False, "models_dir": str(MODELS_CACHE)},
               "settle_seconds": 0, "workers": 2, "retry_backoff_seconds": 0, "max_attempts": 3,
               "exiftool": EXIFTOOL, "engine": {"rawtherapee_cli": RT_CLI}}
        raw.update(overrides)
        cfg = config_from_dict(raw)
        journal = Journal(cfg.db_path)
        proc = Processor(cfg, journal, ExifTool(cfg.exiftool), engine or FakeEngine())
        proc.startup()
        return proc

    class Env:
        pass

    e = Env()
    e.src, e.out, e.tmp, e.make = src, out, tmp_path, make
    e.edited = out / "Images Edited"
    e.rejected = out / "Images Rejected"
    return e


def outputs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())
