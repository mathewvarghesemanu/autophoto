"""Quality-assessment test harness.

* `assess_paths`: measure arbitrary files/folders (no outputs are written).
* `evaluate`: compare decisions with manual labels and report false-rejection
  and false-acceptance rates per category and strictness.

Labels CSV (header required; paths relative to the CSV file):

    path,expected,category,note
    sharp/DSC0001.ARW,keep,sharp,
    blur/DSC0002.ARW,reject,blurred,camera shake
    bursts/DSC0100.ARW,keep,burst,best frame
    bursts/DSC0101.ARW,reject,burst,eyes closed

expected: keep | reject.  category: free text, e.g. sharp, blurred, bokeh_portrait,
night, long_exposure, high_iso, burst, duplicate, eyes_closed, exposure.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..config import JPEG_EXTENSIONS, RAW_EXTENSIONS, QualityConfig
from ..metadata import ExifTool
from .assess import Assessment, assess
from .policy import (
    Decision,
    GroupConfig,
    decide_groups,
    decide_individual,
    thresholds_for,
)

log = logging.getLogger(__name__)


def collect(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        p = p.expanduser()
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")
                          and f.suffix.lower() in RAW_EXTENSIONS | JPEG_EXTENSIONS)
        elif p.is_file():
            out.append(p)
    return out


def kind_of(p: Path) -> str:
    return "raw" if p.suffix.lower() in RAW_EXTENSIONS else "jpeg"


def assess_paths(paths: list[Path], q: QualityConfig, exiftool: str, workers: int = 4
                 ) -> dict[Path, Assessment]:
    files = collect(paths)
    et = ExifTool(exiftool)
    meta = et.read(files)
    faces = None
    if q.face_analysis:
        try:
            from .faces import FaceAnalyzer
            faces = FaceAnalyzer(q.models_dir, download=q.download_models)
        except Exception as e:
            log.warning("face analysis unavailable: %s", e)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda f: (f, assess(f, kind_of(f), meta.get(f), faces, exiftool)), files)
        return dict(results)


def decide_all(items: dict[Path, Assessment], strictness: str, q: QualityConfig,
               reject_near_duplicates: bool | None = None) -> dict[Path, Decision]:
    t = thresholds_for(strictness, q.thresholds)
    gc = GroupConfig(q.reject_exact_duplicates,
                     q.reject_near_duplicates if reject_near_duplicates is None else reject_near_duplicates,
                     q.keep_per_group, q.burst_gap_seconds, q.burst_phash_max,
                     q.near_duplicate_window_seconds, q.near_duplicate_phash_max)
    keyed = {str(p): a for p, a in items.items()}
    dec = {k: decide_individual(a, t) for k, a in keyed.items()}
    decide_groups(keyed, dec, t, gc, set(), {k: k for k in keyed})
    return {Path(k): d for k, d in dec.items()}


@dataclass
class Label:
    path: Path
    expected: str
    category: str
    note: str = ""


def read_labels(csv_path: Path) -> list[Label]:
    base = csv_path.parent
    out = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            exp = row["expected"].strip().lower()
            if exp not in ("keep", "reject"):
                raise ValueError(f"{csv_path}: expected must be keep/reject, got {exp!r}")
            p = Path(row["path"].strip())
            out.append(Label(p if p.is_absolute() else base / p, exp,
                             (row.get("category") or "uncategorised").strip(), (row.get("note") or "").strip()))
    return out


@dataclass
class Report:
    strictness: str
    total: int = 0
    expected_keep: int = 0
    expected_reject: int = 0
    false_rejections: list[tuple[Label, Decision]] = field(default_factory=list)
    false_acceptances: list[tuple[Label, Decision]] = field(default_factory=list)
    by_category: dict = field(default_factory=lambda: defaultdict(lambda: {"n": 0, "fr": 0, "fa": 0}))

    @property
    def false_rejection_rate(self) -> float | None:
        return len(self.false_rejections) / self.expected_keep if self.expected_keep else None

    @property
    def false_acceptance_rate(self) -> float | None:
        return len(self.false_acceptances) / self.expected_reject if self.expected_reject else None

    def render(self) -> str:
        def pct(x):
            return "n/a" if x is None else f"{x:.1%}"
        lines = [f"== {self.strictness}: {self.total} labelled photographs "
                 f"({self.expected_keep} keep, {self.expected_reject} reject)",
                 f"   false rejection rate:  {pct(self.false_rejection_rate)} "
                 f"({len(self.false_rejections)}/{self.expected_keep})",
                 f"   false acceptance rate: {pct(self.false_acceptance_rate)} "
                 f"({len(self.false_acceptances)}/{self.expected_reject})",
                 "   category              n   false-rej  false-acc"]
        for cat, c in sorted(self.by_category.items()):
            lines.append(f"   {cat:20s} {c['n']:3d}   {c['fr']:9d}  {c['fa']:9d}")
        for lab, d in self.false_rejections:
            lines.append(f"   FALSE REJECT  {lab.path.name} [{lab.category}] {d.summary()}")
        for lab, _ in self.false_acceptances:
            lines.append(f"   FALSE ACCEPT  {lab.path.name} [{lab.category}] {lab.note}")
        return "\n".join(lines)


def evaluate(labels: list[Label], items: dict[Path, Assessment], q: QualityConfig,
             strictness: str, reject_near_duplicates: bool | None = None) -> Report:
    dec = decide_all(items, strictness, q, reject_near_duplicates)
    rep = Report(strictness)
    for lab in labels:
        d = dec.get(lab.path)
        if d is None:
            log.warning("labelled file not assessed: %s", lab.path)
            continue
        rep.total += 1
        cat = rep.by_category[lab.category]
        cat["n"] += 1
        if lab.expected == "keep":
            rep.expected_keep += 1
            if not d.accept:
                rep.false_rejections.append((lab, d))
                cat["fr"] += 1
        else:
            rep.expected_reject += 1
            if d.accept:
                rep.false_acceptances.append((lab, d))
                cat["fa"] += 1
    return rep
