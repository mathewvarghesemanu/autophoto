"""Culling stage: runs before RAW development.

For every photograph about to be processed:
  1. assess (cached per source fingerprint + assessment version),
  2. decide individually (technical failures),
  3. decide in context (exact duplicates, bursts, near-duplicates), comparing
     with photographs processed earlier in the same time window,
  4. store the decision; the pipeline then develops or rejects.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import Config
from .identity import SourcePhoto
from .journal import Journal
from .metadata import ExifTool
from .quality.assess import ASSESSMENT_VERSION, Assessment, assess
from .quality.policy import (
    Decision,
    GroupConfig,
    capture_time,
    decide_groups,
    decide_individual,
    thresholds_for,
)

log = logging.getLogger(__name__)

FACE_RETRY_SECONDS = 600


class Stopped(Exception):
    """A stop request arrived during assessment."""


def fingerprint(p: SourcePhoto) -> str:
    return f"{p.size}:{p.mtime_ns}"


class Culler:
    def __init__(self, cfg: Config, journal: Journal, exiftool: ExifTool):
        self.cfg = cfg
        self.q = cfg.quality
        self.journal = journal
        self.exiftool = exiftool
        self.thresholds = thresholds_for(self.q.strictness, self.q.thresholds)
        self.groups = GroupConfig(
            reject_exact_duplicates=self.q.reject_exact_duplicates,
            reject_near_duplicates=self.q.reject_near_duplicates,
            keep_per_group=self.q.keep_per_group,
            burst_gap_seconds=self.q.burst_gap_seconds,
            burst_phash_max=self.q.burst_phash_max,
            near_duplicate_window_seconds=self.q.near_duplicate_window_seconds,
            near_duplicate_phash_max=self.q.near_duplicate_phash_max,
        )
        self._faces = None
        self._faces_failed_at = 0.0

    # -- models -----------------------------------------------------------------
    def faces(self):
        """Face analyzer, or None if disabled/unavailable (retried periodically)."""
        if not self.q.face_analysis:
            return None
        if self._faces is None and time.time() - self._faces_failed_at > FACE_RETRY_SECONDS:
            try:
                from .quality.faces import FaceAnalyzer
                self._faces = FaceAnalyzer(self.q.models_dir, download=self.q.download_models)
            except Exception as e:
                self._faces_failed_at = time.time()
                log.warning("face analysis unavailable (photos are kept rather than judged "
                            "on sharpness without it): %s", e)
        return self._faces

    # -- assessment ---------------------------------------------------------------
    def cached(self, photo: SourcePhoto) -> Assessment | None:
        row = self.journal.get_assessment(photo.key)
        if row and row["source_fp"] == fingerprint(photo) and row["version"] == ASSESSMENT_VERSION:
            a = Assessment.from_dict(json.loads(row["data"]))
            if a.faces is None and a.ok and self.faces() is not None and a.face_error is None \
                    and self.q.face_analysis:
                return None  # assessed while face models were unavailable: redo
            return a
        return None

    def assess_many(self, photos: list[SourcePhoto], stop: threading.Event | None = None,
                    progress=None) -> dict[str, Assessment]:
        """Raises Stopped if `stop` is set; finished assessments are kept in the journal."""
        out: dict[str, Assessment] = {}
        todo = []
        for p in photos:
            a = self.cached(p)
            if a is not None:
                out[p.key] = a
            else:
                todo.append(p)
        if not todo:
            return out
        t0 = time.time()
        if progress is not None:
            progress.phase("checking", len(todo))
        meta = self.exiftool.read([p.path for p in todo])
        faces = self.faces()

        def run(p: SourcePhoto) -> tuple[SourcePhoto, Assessment | None]:
            if stop is not None and stop.is_set():
                return p, None
            if progress is not None:
                progress.start(p.path)
            try:
                return p, assess(p.path, p.kind, meta.get(p.path), faces, self.cfg.exiftool)
            finally:
                if progress is not None:
                    progress.finish(p.path)

        with ThreadPoolExecutor(max_workers=self.q.workers, thread_name_prefix="assess") as pool:
            for p, a in pool.map(run, todo):
                if a is None:
                    continue
                out[p.key] = a
                self.journal.put_assessment(p.key, fingerprint(p), a.version, capture_time(a),
                                            a.sha256, json.dumps(a.to_dict()))
        if stop is not None and stop.is_set():
            log.info("stopped after assessing %d of %d photographs", len(out), len(photos))
            raise Stopped()
        log.info("assessed %d photographs in %.1fs", len(todo), time.time() - t0)
        return out

    # -- decisions ----------------------------------------------------------------
    def decide(self, photos: list[SourcePhoto], done_keys: set[str], order: dict[str, str],
               overrides: dict[str, str] | None = None, stop: threading.Event | None = None,
               progress=None) -> dict[str, Decision]:
        """overrides: key -> "keep" to bypass culling (reprocess --keep)."""
        overrides = overrides or {}
        mine = self.assess_many(photos, stop, progress)
        decisions = {k: decide_individual(a, self.thresholds) for k, a in mine.items()}

        # Context: previously assessed photographs near these capture times, and
        # anything with identical bytes.
        context: dict[str, Assessment] = dict(mine)
        times = [t for t in (capture_time(a) for a in mine.values()) if t is not None]
        window = max(self.groups.near_duplicate_window_seconds, self.groups.burst_gap_seconds)
        if times:
            for row in self.journal.assessments_between(min(times) - window, max(times) + window):
                context.setdefault(row["key"], Assessment.from_dict(json.loads(row["data"])))
        for a in mine.values():
            if a.sha256:
                for row in self.journal.assessments_with_sha(a.sha256):
                    context.setdefault(row["key"], Assessment.from_dict(json.loads(row["data"])))
        # Context photos that are neither pending here nor already output were
        # never processed (e.g. failed); do not let them suppress pending ones.
        context = {k: a for k, a in context.items() if k in mine or k in done_keys}

        decide_groups(context, decisions, self.thresholds, self.groups, done_keys, order)

        for k, d in decisions.items():
            if overrides.get(k) == "keep" and not d.accept:
                d.notes.append("culling overridden by reprocess --keep: " + d.summary())
                d.accept, d.reasons = True, []
            self.journal.put_decision(k, json.dumps(d.to_dict()))
        return decisions


def load_decision(journal: Journal, key: str) -> Decision | None:
    row = journal.get_assessment(key)
    if not row or not row["decision"]:
        return None
    d = json.loads(row["decision"])
    from .quality.policy import Reason
    return Decision(accept=d["accept"], reasons=[Reason(**r) for r in d["reasons"]],
                    protections=d["protections"], notes=d["notes"], group=d.get("group"))


def write_sidecar(path: Path, identifier: str, decision: Decision, source_name: str) -> None:
    """XMP sidecar <file>.xmp next to a rejected original: identity (so the index
    can be rebuilt), Lightroom-style reject flag (Rating -1) and the reasons."""
    from xml.sax.saxutils import escape
    reasons = "; ".join(f"{r.code}: {r.detail}" for r in decision.reasons) or "rejected"
    xml = f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmp:Rating="-1"
    xmp:Label="Rejected"
    xmp:CreatorTool="autophoto"
    xmpMM:PreservedFileName="{escape(source_name)}">
   <dc:identifier>{escape(identifier)}</dc:identifier>
   <dc:description><rdf:Alt>
    <rdf:li xml:lang="x-default">{escape("autophoto: " + reasons)}</rdf:li>
   </rdf:Alt></dc:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""
    tmp = path.with_name(f".autophoto-tmp-{path.name}")
    tmp.write_text(xml, encoding="utf-8")
    tmp.replace(path)
