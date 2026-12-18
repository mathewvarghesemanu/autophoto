"""Photograph identity: composite keys, hashing and RAW/JPEG pairing.

A photograph's key is, in order of preference:
  exif:<stem lowercased>|<DateTimeOriginal>|<SubSecTimeOriginal or empty>
  sha256:<hex digest of the source file>   (when DateTimeOriginal is missing)

File extensions are never part of the key, so ARW and JPEG versions of the same
capture share a key.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .metadata import IDENTIFIER_PREFIX, Metadata

COLLISION_SUFFIX = re.compile(r"-(\d+)$")


@dataclass(frozen=True)
class SourcePhoto:
    path: Path
    root: Path          # the configured source directory it was found under
    size: int
    mtime_ns: int
    kind: str           # "raw" | "jpeg"
    key: str
    datetime_original: str | None = None

    @property
    def rel_dir(self) -> Path:
        return self.path.parent.relative_to(self.root)

    @property
    def stem(self) -> str:
        return self.path.stem


def exif_key(stem: str, datetime_original: str, subsec: str | None) -> str:
    return f"exif:{stem.lower()}|{datetime_original}|{(subsec or '').strip()}"


def hash_key(digest: str) -> str:
    return f"sha256:{digest}"


def sha256_file(path: Path, bufsize: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def identifier_for(key: str) -> str:
    return IDENTIFIER_PREFIX + key


def key_from_output(md: Metadata, output_path: Path) -> str | None:
    """Recover a photograph key from an output file's metadata.

    Prefers the embedded identity record; falls back to recomputing the exif key
    from the preserved/original filename and capture timestamp, so outputs that
    were copied, renamed by hand or written by other tools are still recognised.
    """
    if md.identifier and md.identifier.startswith(IDENTIFIER_PREFIX):
        return md.identifier[len(IDENTIFIER_PREFIX):]
    if not md.datetime_original:
        return None
    if md.preserved_filename:
        stem = Path(md.preserved_filename).stem
    else:
        stem = COLLISION_SUFFIX.sub("", output_path.stem)
    return exif_key(stem, md.datetime_original, md.subsec)


def choose_sources(photos: list[SourcePhoto]) -> tuple[list[SourcePhoto], list[tuple[SourcePhoto, str]]]:
    """Collapse multiple files of the same photograph to one, preferring RAW.

    Returns (chosen, skipped_with_reason).
    """
    by_key: dict[str, list[SourcePhoto]] = {}
    for p in photos:
        by_key.setdefault(p.key, []).append(p)

    # A JPEG without EXIF can still be the sibling of a RAW with the same stem in
    # the same folder (e.g. EXIF stripped by a transfer tool).
    raw_stems = {(p.path.parent, p.stem.lower()) for p in photos if p.kind == "raw"}

    chosen: list[SourcePhoto] = []
    skipped: list[tuple[SourcePhoto, str]] = []
    for key, group in by_key.items():
        group.sort(key=lambda p: (p.kind != "raw", str(p.path)))
        best = group[0]
        if best.kind == "jpeg" and key.startswith("sha256:") and \
                (best.path.parent, best.stem.lower()) in raw_stems:
            skipped.extend((p, "jpeg-sibling-of-raw") for p in group)
            continue
        chosen.append(best)
        for other in group[1:]:
            reason = "raw-preferred" if other.kind == "jpeg" and best.kind == "raw" else "duplicate"
            skipped.append((other, reason))
    return chosen, skipped
