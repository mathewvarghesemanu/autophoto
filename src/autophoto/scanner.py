"""Source and output directory scanning."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import JPEG_EXTENSIONS, RAW_EXTENSIONS, VIDEO_EXTENSIONS, Config
from .identity import SourcePhoto, exif_key, hash_key, key_from_output, sha256_file
from .journal import Journal
from .metadata import IDENTIFIER_PREFIX, ExifTool

log = logging.getLogger(__name__)

TMP_PREFIX = ".autophoto-tmp-"


def is_ignored_name(name: str) -> bool:
    # Hidden files, AppleDouble "._" files, our own temp files, browser partials.
    return name.startswith(".") or name.endswith((".download", ".crdownload", ".part"))


def classify(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in RAW_EXTENSIONS:
        return "raw"
    if ext in JPEG_EXTENSIONS:
        return "jpeg"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return None


def walk_files(root: Path, exclude: list[Path]) -> list[os.DirEntry]:
    """Recursive walk that prunes excluded directories and hidden folders."""
    out: list[os.DirEntry] = []
    excluded = {os.path.normcase(str(p)) for p in exclude}
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if is_ignored_name(e.name):
                        continue
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if os.path.normcase(e.path) not in excluded:
                                stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            out.append(e)
                    except OSError:
                        continue
        except (FileNotFoundError, PermissionError, NotADirectoryError) as err:
            log.warning("cannot read directory %s: %s", d, err)
    return out


@dataclass
class ScanResult:
    photos: list[SourcePhoto] = field(default_factory=list)
    unsettled: list[Path] = field(default_factory=list)   # possibly still transferring
    unreadable: list[Path] = field(default_factory=list)  # hashing failed
    counts: Counter = field(default_factory=Counter)


class SourceScanner:
    def __init__(self, cfg: Config, journal: Journal, exiftool: ExifTool):
        self.cfg = cfg
        self.journal = journal
        self.exiftool = exiftool

    def _include_kind(self, kind: str | None) -> bool:
        if kind == "raw":
            return True
        return kind == "jpeg" and self.cfg.jpeg_sources != "ignore"

    def scan(self, only: list[Path] | None = None, now: float | None = None) -> ScanResult:
        """Scan all sources (or just `only` paths) and identify photographs.

        A file is considered completely transferred once it has not been written
        for `settle_seconds`; younger files are reported as unsettled and picked
        up by a later pass.
        """
        now = time.time() if now is None else now
        res = ScanResult()
        entries: list[tuple[Path, Path, os.stat_result, str]] = []

        if only is None:
            pairs = []
            for root in self.cfg.sources:
                if not root.is_dir():
                    log.warning("source directory not available: %s", root)
                    continue
                for e in walk_files(root, self.cfg.output_dirs):
                    pairs.append((root, Path(e.path), e))
        else:
            pairs = []
            for p in only:
                root = self.root_for(p)
                if root is None or is_ignored_name(p.name) or self.in_output(p):
                    continue
                pairs.append((root, p, None))

        for root, path, entry in pairs:
            kind = classify(path)
            res.counts[kind or "other"] += 1
            if not self._include_kind(kind):
                continue
            try:
                st = entry.stat(follow_symlinks=False) if entry else path.stat()
            except FileNotFoundError:
                continue
            # ctime also changes on every write and cannot be back-dated, so copy
            # tools that preserve the original mtime are still detected as busy.
            if st.st_size == 0 or now - max(st.st_mtime, st.st_ctime) < self.cfg.settle_seconds:
                res.unsettled.append(path)
                continue
            entries.append((root, path, st, kind))

        cache = self.journal.cached_sources()
        need_meta: list[tuple[Path, Path, os.stat_result, str]] = []
        for root, path, st, kind in entries:
            row = cache.get(str(path))
            if row and row["size"] == st.st_size and row["mtime_ns"] == st.st_mtime_ns and row["key"]:
                res.photos.append(SourcePhoto(path, root, st.st_size, st.st_mtime_ns, kind,
                                              row["key"], row["datetime_original"]))
            else:
                need_meta.append((root, path, st, kind))

        if need_meta:
            meta = self.exiftool.read([p for _, p, _, _ in need_meta])
            rows = []
            for root, path, st, kind in need_meta:
                md = meta.get(path)
                digest = None
                if md and md.datetime_original:
                    key = exif_key(path.stem, md.datetime_original, md.subsec)
                    dto = md.datetime_original
                else:
                    dto = None
                    try:
                        digest = sha256_file(path)
                    except OSError as e:
                        log.warning("cannot hash %s: %s", path, e)
                        res.unreadable.append(path)
                        continue
                    key = hash_key(digest)
                rows.append((str(path), st.st_size, st.st_mtime_ns, kind, key, dto, digest))
                res.photos.append(SourcePhoto(path, root, st.st_size, st.st_mtime_ns, kind, key, dto))
            self.journal.put_sources(rows)

        if only is None:  # prune cache entries for files that disappeared
            seen = {str(p) for _, p, _, _ in entries}
            gone = [p for p in cache if p not in seen and not Path(p).exists()]
            if gone:
                self.journal.forget_sources(gone)
        return res

    def root_for(self, path: Path) -> Path | None:
        for root in self.cfg.sources:
            if root == path or root in path.parents:
                return root
        return None

    def in_output(self, path: Path) -> bool:
        return any(d == path or d in path.parents for d in self.cfg.output_dirs)


def sidecar_for(path: Path) -> Path:
    """XMP sidecar written next to originals copied into Images Rejected."""
    return path.with_name(path.name + ".xmp")


class OutputIndex:
    """Index of photographs present in the output directories (key -> paths)."""

    def __init__(self, cfg: Config, journal: Journal, exiftool: ExifTool):
        self.cfg = cfg
        self.journal = journal
        self.exiftool = exiftool
        self.by_key: dict[str, list[Path]] = {}
        self.by_path: dict[Path, str | None] = {}

    def build(self) -> OutputIndex:
        cache = self.journal.cached_outputs()
        found: list[tuple[Path, os.stat_result]] = []
        for d in self.cfg.output_dirs:
            if not d.is_dir():
                continue
            for e in walk_files(d, []):
                ext = Path(e.name).suffix.lower()
                if ext in JPEG_EXTENSIONS or ext in RAW_EXTENSIONS:
                    found.append((Path(e.path), e.stat()))

        fresh, stale = [], []
        for path, st in found:
            row = cache.get(str(path))
            if row and row["size"] == st.st_size and row["mtime_ns"] == st.st_mtime_ns:
                fresh.append((path, row["key"]))
            else:
                stale.append((path, st))

        if stale:
            sidecars = [sidecar_for(p) for p, _ in stale if sidecar_for(p).exists()]
            meta = self.exiftool.read([p for p, _ in stale] + sidecars)
            rows = []
            for path, st in stale:
                key = None
                side = meta.get(sidecar_for(path))
                if side and side.identifier and side.identifier.startswith(IDENTIFIER_PREFIX):
                    key = side.identifier[len(IDENTIFIER_PREFIX):]
                md = meta.get(path)
                if key is None and md:
                    key = key_from_output(md, path)
                if key is None and path.suffix.lower() in RAW_EXTENSIONS | JPEG_EXTENSIONS \
                        and not (md and md.identifier):
                    # An original copied into an output folder without EXIF time:
                    # its bytes are the identity (same rule as for sources).
                    try:
                        key = hash_key(sha256_file(path))
                    except OSError:
                        key = None
                rows.append((str(path), st.st_size, st.st_mtime_ns, key))
                fresh.append((path, key))
            self.journal.put_outputs(rows)

        present = {str(p) for p, _ in found}
        gone = [p for p in cache if p not in present]
        if gone:
            self.journal.forget_outputs(gone)

        self.by_key.clear()
        self.by_path.clear()
        for path, key in fresh:
            self.by_path[path] = key
            if key:
                self.by_key.setdefault(key, []).append(path)
        return self

    def contains(self, key: str) -> bool:
        return any(p.exists() for p in self.by_key.get(key, []))

    def add(self, key: str, path: Path) -> None:
        st = path.stat()
        self.by_key.setdefault(key, [])
        if path not in self.by_key[key]:
            self.by_key[key].append(path)
        self.by_path[path] = key
        self.journal.put_outputs([(str(path), st.st_size, st.st_mtime_ns, key)])

    def owner_of(self, path: Path) -> str | None:
        """Key of the photo stored at an output path (None if free or unknown)."""
        if path in self.by_path:
            return self.by_path[path]
        if not path.exists():
            return None
        md = self.exiftool.read_one(path)
        return key_from_output(md, path) if md else None
