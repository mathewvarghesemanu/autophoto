"""Per-photograph quality assessment (measurements only, no decisions)."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..identity import sha256_file
from ..metadata import Metadata
from . import metrics as M
from .images import load

log = logging.getLogger(__name__)

ASSESSMENT_VERSION = 10


@dataclass
class Assessment:
    version: int = ASSESSMENT_VERSION
    ok: bool = True
    error: str | None = None
    image_source: str | None = None
    sha256: str | None = None
    phash: str | None = None
    # capture context
    datetime_original: str | None = None
    subsec: str | None = None
    exposure_time: float | None = None
    focal_length_35: float | None = None
    iso: int | None = None
    shutter_count: int | None = None
    camera: str | None = None
    # measurements
    detail_peak: float | None = None
    detail_median: float | None = None
    detail_coverage: float | None = None
    noise_sigma: float | None = None
    directional_ratio: float | None = None
    detail_peak_full: float | None = None  # best of the top tiles re-measured at full resolution
    raw_clipped: float | None = None
    raw_p999_ev: float | None = None      # stops below clipping of the brightest 0.1 %
    raw_p50_ev: float | None = None
    raw_p9999_ev: float | None = None     # brightest point sources (stars, lamps)
    rendered_mean: float | None = None
    rendered_p999: float | None = None
    rendered_clipped: float | None = None
    faces: list[dict] | None = None       # None = face analysis unavailable or failed
    face_error: str | None = None
    elapsed_ms: int | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Assessment:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def assess(path: Path, kind: str, md: Metadata | None, faces=None,
           exiftool: str = "exiftool") -> Assessment:
    """Measure a source photograph. Never raises: failures are recorded in the
    result (ok=False), and the policy keeps such photographs."""
    t0 = time.time()
    a = Assessment()
    if md:
        a.datetime_original, a.subsec, a.iso = md.datetime_original, md.subsec, md.iso
        a.exposure_time, a.focal_length_35 = md.exposure_time, md.focal_length_35 or (
            md.focal_length * 1.5 if md.focal_length else None)
        a.shutter_count = md.shutter_count
        a.camera = " ".join(x for x in (md.make, md.model, md.serial) if x) or None
    try:
        a.sha256 = sha256_file(path)
        img = load(path, kind, exiftool)
        a.image_source = img.source
        a.phash = f"{M.phash(img.rgb):016x}"

        gray = M.resize_long_edge(M.to_gray(img.rgb), M.DETAIL_EDGE)
        dm = M.detail_map(gray)
        measurable = dm.textured().size > 0
        # No measurable region (flat or noise-dominated) means "unknown", never "blurred".
        a.detail_peak = dm.peak() if measurable else None
        a.detail_median = dm.median() if measurable else None
        a.detail_coverage, a.noise_sigma = dm.coverage(), dm.sigma
        a.directional_ratio = M.directional_ratio(gray, dm)
        full = []
        for box in M.top_tile_boxes(dm, 3):
            crop = img.full_res_crop(box)
            if crop is not None and (v := M.subtile_peak(crop)) is not None:
                full.append(v)
        a.detail_peak_full = max(full) if full else None

        ex = M.exposure_stats(img.rgb)
        a.rendered_mean, a.rendered_p999, a.rendered_clipped = ex.mean, ex.p999, ex.clipped_white
        if img.raw_stats:
            a.raw_clipped = img.raw_stats.clipped_fraction
            a.raw_p999_ev = img.raw_stats.p999_ev_below_clip
            a.raw_p50_ev = img.raw_stats.p50_ev_below_clip
            a.raw_p9999_ev = img.raw_stats.p9999_ev_below_clip

        if faces is not None:
            try:
                # Faces are located on the analysis image itself; its gray must match.
                g_img = M.to_gray(img.rgb)
                found = faces.analyze(img, g_img, M.noise_sigma(g_img))
                a.faces = [f.to_dict() for f in found]
            except Exception as e:  # face model failure: decisions must not use faces
                log.warning("face analysis failed for %s: %s", path, e)
                a.face_error = str(e)
    except Exception as e:
        log.warning("assessment failed for %s: %s", path, e)
        a.ok, a.error = False, f"{type(e).__name__}: {e}"
    a.elapsed_ms = int((time.time() - t0) * 1000)
    return a
