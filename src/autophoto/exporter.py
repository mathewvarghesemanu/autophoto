"""Output naming, atomic writes and validation."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from pathlib import Path

from PIL import Image

from .identity import SourcePhoto, identifier_for
from .metadata import ExifTool, Metadata
from .scanner import TMP_PREFIX, OutputIndex

log = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = 400_000_000  # allow very large sensors, still bounded


class ValidationError(RuntimeError):
    pass


def tmp_path_for(final: Path) -> Path:
    return final.parent / f"{TMP_PREFIX}{uuid.uuid4().hex}{final.suffix or '.jpg'}"


def fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def cleanup_temp_files(dirs: list[Path]) -> int:
    """Remove leftovers of interrupted exports. Call only while holding the instance lock."""
    n = 0
    for d in dirs:
        if not d.is_dir():
            continue
        stack = [d]
        while stack:
            cur = stack.pop()
            try:
                entries = list(os.scandir(cur))
            except OSError:
                continue
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif e.name.startswith(TMP_PREFIX):
                    try:
                        os.unlink(e.path)
                        n += 1
                    except OSError:
                        pass
    return n


class Namer:
    """Chooses output paths, never reusing a path owned by a different photograph."""

    def __init__(self, sources: list[Path], index: OutputIndex):
        self.multi_source = len(sources) > 1
        self.index = index
        self._lock = threading.Lock()
        self._reserved: dict[Path, str] = {}

    def relative_dir(self, photo: SourcePhoto) -> Path:
        rel = photo.rel_dir
        return Path(photo.root.name) / rel if self.multi_source else rel

    def reserve(self, photo: SourcePhoto, base_dir: Path, ext: str = ".jpg") -> Path:
        directory = base_dir / self.relative_dir(photo)
        with self._lock:
            n = 1
            while True:
                name = photo.stem + (f"-{n}" if n > 1 else "") + ext
                candidate = directory / name
                holder = self._reserved.get(candidate)
                owner = self.index.owner_of(candidate) if holder is None else holder
                if owner == photo.key or (owner is None and not candidate.exists()):
                    self._reserved[candidate] = photo.key
                    return candidate
                n += 1

    def release(self, path: Path) -> None:
        with self._lock:
            self._reserved.pop(path, None)


def expected_size(md: Metadata | None) -> tuple[int, int] | None:
    if not md or not md.width or not md.height:
        return None
    w, h = md.width, md.height
    if md.orientation in (5, 6, 7, 8):
        w, h = h, w
    return w, h


def validate_output(path: Path, exiftool: ExifTool, *, source_md: Metadata | None,
                    identifier: str, kind: str) -> tuple[int, int]:
    """Fully decode the JPEG and check geometry and metadata."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            if im.format != "JPEG":
                raise ValidationError(f"output is {im.format}, not JPEG")
            im.load()  # full decode: catches truncation
            size = im.size
            icc = im.info.get("icc_profile")
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(f"output does not decode: {e}") from e

    exp = expected_size(source_md)
    if exp:
        # RawTherapee trims a few border pixels from the sensor area; allow 3%.
        if abs(size[0] - exp[0]) > 0.03 * exp[0] or abs(size[1] - exp[1]) > 0.03 * exp[1]:
            raise ValidationError(f"output size {size} does not match source {exp}")
    if kind == "raw" and not icc:
        raise ValidationError("output has no embedded colour profile")

    md = exiftool.read_one(path)
    if md is None:
        raise ValidationError("output metadata unreadable")
    if md.identifier != identifier:
        raise ValidationError("identity record missing from output")
    if source_md and source_md.datetime_original and md.datetime_original != source_md.datetime_original:
        raise ValidationError("capture timestamp not preserved")
    if md.orientation not in (None, 1):
        raise ValidationError(f"unexpected orientation {md.orientation}")
    return size


def publish(tmp: Path, final: Path, replace: bool) -> None:
    """Atomically move a validated temp file into place.

    Without `replace`, os.link gives no-clobber semantics: an unrelated file that
    appeared at `final` meanwhile is never overwritten.
    """
    fsync_file(tmp)
    if replace:
        os.replace(tmp, final)
    else:
        os.link(tmp, final)  # FileExistsError if taken
        os.unlink(tmp)
    fsync_dir(final.parent)


def make_identifier(photo: SourcePhoto) -> str:
    return identifier_for(photo.key)

