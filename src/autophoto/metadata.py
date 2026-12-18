"""ExifTool wrapper: batch metadata extraction and metadata transfer to outputs."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

READ_TAGS = [
    "-EXIF:DateTimeOriginal",
    "-XMP-exif:DateTimeOriginal",
    "-EXIF:SubSecTimeOriginal",
    "-XMP-exif:SubSecTimeOriginal",
    "-Orientation",
    "-ISO",
    "-Make",
    "-Model",
    "-LensModel",
    "-ImageWidth",
    "-ImageHeight",
    "-FileType",
    "-XMP-dc:Identifier",
    "-XMP-xmpMM:PreservedFileName",
    "-ExposureTime",
    "-FNumber",
    "-FocalLength",
    "-FocalLengthIn35mmFormat",
    "-ShutterCount",
    "-SerialNumber",
]

IDENTIFIER_PREFIX = "autophoto:v1:"


class ExifToolError(RuntimeError):
    pass


# -validate findings that mean the image data itself is incomplete or broken.
# (Benign findings such as "out of sequence" tags are common in camera RAWs.)
FATAL_VALIDATION = re.compile(
    r"past end of file|outside of the data area|truncated|corrupt|bad .*directory|"
    r"file format error|missing jpeg eoi|unknown file type|not a valid", re.IGNORECASE)


@dataclass(frozen=True)
class Metadata:
    path: Path
    datetime_original: str | None
    subsec: str | None
    orientation: int | None
    iso: int | None
    make: str | None
    model: str | None
    lens: str | None
    width: int | None
    height: int | None
    file_type: str | None
    identifier: str | None          # our identity record, present on outputs
    preserved_filename: str | None  # original source filename, present on outputs
    error: str | None = None
    exposure_time: float | None = None
    fnumber: float | None = None
    focal_length: float | None = None
    focal_length_35: float | None = None
    shutter_count: int | None = None
    serial: str | None = None

    @classmethod
    def from_exiftool(cls, d: dict) -> Metadata:
        def s(key: str) -> str | None:
            v = d.get(key)
            if v is None:
                return None
            if isinstance(v, list):  # dc:Identifier is a bag
                v = next((x for x in v if str(x).startswith(IDENTIFIER_PREFIX)), v[0] if v else None)
                if v is None:
                    return None
            v = str(v).strip()
            return v or None

        def f(key: str) -> float | None:
            v = d.get(key)
            try:
                return float(v) if v not in (None, "") else None
            except (TypeError, ValueError):
                return None

        def i(key: str) -> int | None:
            v = d.get(key)
            try:
                return int(float(v)) if v not in (None, "") else None
            except (TypeError, ValueError):
                return None

        dto = s("DateTimeOriginal")
        if dto and (dto.startswith("0000") or not dto[:4].isdigit()):
            dto = None
        return cls(
            path=Path(d["SourceFile"]),
            datetime_original=dto[:19] if dto else None,
            subsec=s("SubSecTimeOriginal"),
            orientation=i("Orientation"),
            iso=i("ISO"),
            make=s("Make"),
            model=s("Model"),
            lens=s("LensModel"),
            width=i("ImageWidth"),
            height=i("ImageHeight"),
            file_type=s("FileType"),
            identifier=s("Identifier"),
            preserved_filename=s("PreservedFileName"),
            error=s("Error"),
            exposure_time=f("ExposureTime"),
            fnumber=f("FNumber"),
            focal_length=f("FocalLength"),
            focal_length_35=f("FocalLengthIn35mmFormat"),
            shutter_count=i("ShutterCount"),
            serial=s("SerialNumber"),
        )


def clean_text(text: str, limit: int = 300) -> str:
    """Single-line, printable, bounded text for a tag value (model-generated text
    must not be able to smuggle extra exiftool arguments or control characters)."""
    t = "".join(ch if ch.isprintable() else " " for ch in str(text))
    return " ".join(t.split())[:limit]


class ExifTool:
    def __init__(self, binary: str = "exiftool", timeout: float = 300):
        self.binary = binary
        self.timeout = timeout

    def _run(self, args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                [self.binary, *args], input=stdin, capture_output=True, text=True,
                timeout=self.timeout, check=False,
            )
        except FileNotFoundError as e:
            raise ExifToolError(f"exiftool not found at {self.binary!r}") from e

    def version(self) -> str:
        return self._run(["-ver"]).stdout.strip()

    def read(self, paths: list[Path], chunk: int = 250) -> dict[Path, Metadata]:
        """Read metadata for many files; files exiftool cannot parse are omitted."""
        out: dict[Path, Metadata] = {}
        for start in range(0, len(paths), chunk):
            batch = paths[start:start + chunk]
            # -@ - reads file names from stdin, avoiding argv length/quoting issues.
            proc = self._run(
                ["-json", "-n", "-fast", "-charset", "filename=utf8", "-q", "-q",
                 *READ_TAGS, "-@", "-"],
                stdin="\n".join(str(p) for p in batch) + "\n",
            )
            if not proc.stdout.strip():
                continue
            try:
                records = json.loads(proc.stdout)
            except json.JSONDecodeError as e:
                raise ExifToolError(f"unparseable exiftool output: {proc.stderr[:500]}") from e
            for rec in records:
                md = Metadata.from_exiftool(rec)
                out[md.path] = md
        return out

    def read_tag(self, paths: list[Path], tag: str) -> dict[Path, str]:
        """One tag (e.g. 'XMP-xmp:CreatorTool') from many files; missing -> absent."""
        out: dict[Path, str] = {}
        for i in range(0, len(paths), 250):
            chunk = paths[i:i + 250]
            proc = self._run(["-j", "-q", f"-{tag}", *map(str, chunk)])
            try:
                rows = json.loads(proc.stdout or "[]")
            except ValueError:
                continue
            name = tag.split(":")[-1]
            for r in rows:
                if name in r:
                    out[Path(r["SourceFile"])] = str(r[name])
        return out

    def integrity_problem(self, path: Path) -> str | None:
        """Structural check (exiftool -validate). Returns a description if the file's
        image data is truncated or corrupt, e.g. an interrupted copy."""
        proc = self._run(["-q", "-validate", "-warning", "-error", "-a", "-s3",
                          "-charset", "filename=utf8", str(path)])
        findings = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
        fatal = [f for f in findings if FATAL_VALIDATION.search(f)]
        return "; ".join(fatal)[:500] if fatal else None

    def read_one(self, path: Path) -> Metadata | None:
        return self.read([path]).get(path)

    def transfer(self, source: Path, target: Path, *, preserve_gps: bool,
                 identifier: str, preserved_filename: str, creator_tool: str,
                 description: str | None = None, keywords: list[str] | None = None) -> None:
        """Copy capture metadata from source into target (a freshly rendered JPEG).

        Pixels are already rotated upright by the engine, so Orientation is reset to 1.
        Embedded previews/thumbnails and size tags are not copied from the RAW.
        """
        args = [
            "-overwrite_original", "-charset", "filename=utf8", "-q", "-q", "-m",
            "-TagsFromFile", str(source),
            "-EXIF:all", "-XMP:all", "-IPTC:all", "-MakerNotes:all",
            "--Orientation", "--ThumbnailImage", "--PreviewImage", "--JpgFromRaw",
            "--ExifImageWidth", "--ExifImageHeight", "--ImageWidth", "--ImageHeight",
            "--StripOffsets", "--StripByteCounts", "--RowsPerStrip", "--Compression",
            "--BitsPerSample", "--SamplesPerPixel", "--PhotometricInterpretation",
            "--PlanarConfiguration", "--ColorSpace", "--XMP-xmpMM:all",
            "--XMP-dc:Identifier",
            # File dates = capture time, so Finder/Photos sort naturally.
            "-FileModifyDate<DateTimeOriginal", "-FileCreateDate<DateTimeOriginal",
            # Second source "@" = the target itself: record the rendered pixel size.
            "-TagsFromFile", "@",
            "-ExifImageWidth<File:ImageWidth", "-ExifImageHeight<File:ImageHeight",
            "-Orientation#=1",
            "-EXIF:ColorSpace#=1",  # sRGB
            f"-XMP-dc:Identifier={identifier}",
            f"-XMP-xmpMM:PreservedFileName={preserved_filename}",
            f"-XMP-xmp:CreatorTool={creator_tool}",
        ]
        if description:
            args.append(f"-XMP-dc:Description={clean_text(description)}")
        for kw in keywords or []:
            args.append(f"-XMP-dc:Subject+={clean_text(kw, 64)}")
        if not preserve_gps:
            args += ["-GPS:all=", "-XMP-exif:GPS*=", "-XMP-iptcExt:LocationShown*="]
        args.append(str(target))
        proc = self._run(args)
        if proc.returncode != 0:
            raise ExifToolError(f"metadata transfer failed: {proc.stderr.strip()[:500]}")
