"""Processing pipeline: plan, queue, develop, export, journal."""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import __version__
from .config import Config
from .culling import Culler, Stopped, load_decision, write_sidecar
from .engine import DevelopEngine, EngineError
from .enhance.core import BaselineRequested, EnhanceResult, NeuralEnhancer
from .exporter import (
    Namer,
    ValidationError,
    cleanup_temp_files,
    make_identifier,
    publish,
    tmp_path_for,
    validate_output,
)
from .extensions import Enhancer
from .identity import SourcePhoto, choose_sources, identifier_for, sha256_file
from .journal import Journal
from .metadata import ExifTool, ExifToolError
from .progress import Progress
from .scanner import OutputIndex, ScanResult, SourceScanner, sidecar_for

log = logging.getLogger(__name__)


class AlreadyRunning(RuntimeError):
    pass


class InstanceLock:
    """Prevents two processing instances (e.g. launchd agent + manual scan) racing."""

    def __init__(self, state_dir: Path):
        self.path = state_dir / "autophoto.lock"
        self._fd: int | None = None

    def __enter__(self) -> InstanceLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise AlreadyRunning(f"another autophoto instance holds {self.path}") from None
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._fd = fd
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None


def jpeg_problem(path: Path) -> str | None:
    try:
        with Image.open(path) as im:
            im.load()
    except Exception as e:
        return str(e)
    return None


def fingerprint(size: int, mtime_ns: int) -> str:
    return f"{size}:{mtime_ns}"


@dataclass
class Plan:
    to_process: list[SourcePhoto] = field(default_factory=list)
    already_done: list[SourcePhoto] = field(default_factory=list)
    failed: list[SourcePhoto] = field(default_factory=list)
    skipped: list[tuple[SourcePhoto, str]] = field(default_factory=list)
    scan: ScanResult | None = None


@dataclass
class CycleStats:
    processed: int = 0      # developed into Images Edited
    rejected: int = 0       # originals copied into Images Rejected
    failed: int = 0
    deferred: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    failed_keys: set[str] = field(default_factory=set)


class Processor:
    def __init__(self, cfg: Config, journal: Journal, exiftool: ExifTool, engine: DevelopEngine,
                 enhancers: list[Enhancer] | None = None, culler: Culler | None = None,
                 enhancer: NeuralEnhancer | None = None):
        self.cfg = cfg
        self.journal = journal
        self.progress = Progress(cfg.state_dir)
        self.exiftool = exiftool
        self.engine = engine
        self.enhancers = enhancers or []
        self.culler = culler if culler is not None else (
            Culler(cfg, journal, exiftool) if cfg.quality.enabled else None)
        self.keep_overrides: dict[str, str] = {}
        self.enhancer = enhancer if enhancer is not None else self._make_enhancer(cfg)
        self.profile_overrides: dict[str, str] = {}   # key -> profile (reprocess --profile)
        self.scanner = SourceScanner(cfg, journal, exiftool)
        self.index = OutputIndex(cfg, journal, exiftool)
        self.namer = Namer(cfg.sources, self.index)
        self.photos: dict[str, SourcePhoto] = {}
        self._creator = f"autophoto {__version__}"

    @staticmethod
    def _make_enhancer(cfg: Config) -> NeuralEnhancer | None:
        e = cfg.enhancement
        if not e.enabled:
            return None
        semantic = None
        if e.semantic.enabled:
            from .enhance.semantic import SemanticAnalyzer
            semantic = SemanticAnalyzer(e.semantic)
        return NeuralEnhancer(e, semantic)

    def baseline_label(self) -> str:
        return "rawtherapee"

    def current_pipeline(self) -> str:
        """Label new RAW outputs get (photos whose recorded label differs are 'outdated')."""
        if self.enhancer is None:
            return self.baseline_label()
        return self.enhancer.pipeline_label(self.cfg.enhancement.profile)

    def _develop(self, photo: SourcePhoto, src: Path, tmp: Path, md) -> tuple[str, EnhanceResult | None, str | None]:
        """Render `src` into `tmp`. Learned enhancement first (RAW only); on any
        failure or safeguard violation, the traditional development."""
        fallback = None
        if self.enhancer is not None and photo.kind == "raw" and hasattr(self.engine, "develop_neutral_tiff"):
            faces = None
            a = self.journal.get_assessment(photo.key)
            if a is not None and a["data"]:
                faces = [f for f in (json.loads(a["data"]).get("faces") or []) if f.get("width_frac", 0) >= 0.03]
            try:
                res = self.enhancer.develop(self.engine, src, md, tmp, self.cfg.jpeg_quality, faces=faces,
                                            profile=self.profile_overrides.get(photo.key))
                return res.pipeline, res, None
            except BaselineRequested as e:
                fallback = str(e)
                log.info("%s: %s", src.name, e)
            except Exception as e:  # enhancement must never fail a photograph
                fallback = str(e)
                log.warning("enhancement failed for %s, using traditional development: %s", src.name, e)
            tmp.unlink(missing_ok=True)
        self.engine.develop(src, tmp, md, photo.kind, self.cfg.jpeg_quality)
        return self.baseline_label(), None, fallback

    # -- lifecycle -------------------------------------------------------------
    def startup(self) -> None:
        """Crash recovery; requires the instance lock."""
        self.cfg.ensure_dirs()
        removed = cleanup_temp_files(self.cfg.output_dirs)
        recovered = self.journal.recover_interrupted()
        if removed or recovered:
            log.info("crash recovery: removed %d temp files, re-queued %d interrupted jobs",
                     removed, recovered)
        self.index.build()
        try:
            self._creator = f"autophoto {__version__} / {self.engine.version()}"
        except EngineError as e:
            log.error("%s", e)

    # -- planning --------------------------------------------------------------
    def plan(self, force_keys: set[str] | None = None) -> Plan:
        force_keys = force_keys or set()
        scan = self.scanner.scan()
        chosen, skipped = choose_sources(scan.photos)
        plan = Plan(skipped=skipped, scan=scan)
        self.photos = {p.key: p for p in chosen}
        for p in chosen:
            if p.key not in force_keys and self.index.contains(p.key):
                plan.already_done.append(p)
                continue
            job = self.journal.get_job(p.key)
            if (p.key not in force_keys and job and job.status == "failed"
                    and job.source_fp == fingerprint(p.size, p.mtime_ns)):
                plan.failed.append(p)
                continue
            plan.to_process.append(p)
        return plan

    def enqueue(self, plan: Plan, force_keys: set[str] | None = None) -> int:
        force_keys = force_keys or set()
        n = 0
        for p in plan.to_process:
            if self.journal.enqueue(p.key, p.path, fingerprint(p.size, p.mtime_ns),
                                    force=p.key in force_keys):
                n += 1
        return n

    # -- execution -------------------------------------------------------------
    def run_due(self, stop: threading.Event | None = None) -> CycleStats:
        stats = CycleStats()
        t0 = time.time()
        due = [j for j in self.journal.due_pending() if j.key in self.photos]
        if not due:
            return stats
        self.cull([j.key for j in due], stop)
        if stop is not None and stop.is_set():
            return stats
        log.info("processing %d photographs with %d workers", len(due), self.cfg.workers)
        self.progress.phase("developing", len(due))
        lock = threading.Lock()

        def work(key: str) -> None:
            if stop is not None and stop.is_set():
                return
            job = self.journal.claim(key)
            if job is None:
                return
            self.progress.start(self.photos[key].path)
            try:
                outcome, err = self.process(self.photos[key], force=job.force)
            except Exception as e:  # never let one photo take down the cycle
                log.exception("unexpected error processing %s", self.photos[key].path)
                self.journal.mark_failed_attempt(key, f"unexpected: {e!r}", self.cfg.max_attempts,
                                                 self.cfg.retry_backoff_seconds)
                outcome, err = "failed", repr(e)
            finally:
                self.progress.finish(self.photos[key].path)
            with lock:
                if outcome == "done":
                    stats.processed += 1
                elif outcome == "rejected":
                    stats.rejected += 1
                elif outcome == "deferred":
                    stats.deferred += 1
                else:
                    stats.failed += 1
                    stats.failed_keys.add(key)
                    stats.errors.append(f"{self.photos[key].path}: {err}")

        with ThreadPoolExecutor(max_workers=self.cfg.workers, thread_name_prefix="develop") as pool:
            list(pool.map(work, [j.key for j in due]))
        stats.seconds = time.time() - t0
        return stats

    def cull(self, keys: list[str], stop: threading.Event | None = None) -> dict:
        """Assess and decide before any expensive development. Failures here never
        reject: photographs without a decision are developed."""
        if self.culler is None or not keys:
            return {}
        photos = [self.photos[k] for k in keys if k in self.photos]
        forced = {k for k in keys if (j := self.journal.get_job(k)) is not None and j.force}
        done = {k for k in self.index.by_key if self.index.contains(k)} - forced
        order = {k: str(p.path) for k, p in self.photos.items()}
        try:
            return self.culler.decide(photos, done, order, self.keep_overrides, stop=stop, progress=self.progress)
        except Stopped:
            return {}
        except Exception:
            log.exception("culling failed; affected photographs will be kept")
            return {}

    def process(self, photo: SourcePhoto, force: bool = False) -> tuple[str, str | None]:
        """Develop (or, if culled, reject) one photograph. Returns (outcome, error)."""
        t0 = time.time()
        src = photo.path
        try:
            st = src.stat()
        except FileNotFoundError:
            self.journal.mark_failed_attempt(photo.key, "source disappeared",
                                             self.cfg.max_attempts, self.cfg.retry_backoff_seconds)
            return "failed", "source disappeared"
        if fingerprint(st.st_size, st.st_mtime_ns) != fingerprint(photo.size, photo.mtime_ns) or \
                time.time() - max(st.st_mtime, st.st_ctime) < self.cfg.settle_seconds:
            self.journal.mark_pending_again(photo.key, "source still changing", self.cfg.settle_seconds)
            return "deferred", None

        if not force and self.index.contains(photo.key):  # appeared meanwhile
            self.journal.mark_done(photo.key, self.index.by_key[photo.key][0], 0.0)
            return "done", None

        free_mb = shutil.disk_usage(self.cfg.edited_dir).free / 2**20
        if free_mb < self.cfg.min_free_space_mb:
            msg = f"low disk space on output volume ({free_mb:.0f} MB free)"
            log.error("%s; deferring %s", msg, src)
            self.journal.mark_pending_again(photo.key, msg, 300)
            return "deferred", msg

        identifier = make_identifier(photo)
        staging_dir = self.cfg.edited_dir
        tmp = tmp_path_for(staging_dir / "x.jpg")
        final: Path | None = None
        try:
            problem = self.exiftool.integrity_problem(src)
            if problem is None and photo.kind == "jpeg":
                problem = jpeg_problem(src)
            if problem:
                raise ValidationError(f"source file incomplete or corrupt: {problem}")
            decision = load_decision(self.journal, photo.key) if self.culler else None
            if decision is not None and not decision.accept:
                tmp.unlink(missing_ok=True)
                return self._reject(photo, decision, force, t0)
            md = self.exiftool.read_one(src)
            label, enh, fallback = self._develop(photo, src, tmp, md)
            sem = (enh.semantic if enh else None) or {}
            self.exiftool.transfer(src, tmp, preserve_gps=self.cfg.preserve_gps,
                                   identifier=identifier, preserved_filename=src.name,
                                   creator_tool=f"{self._creator} / {label}",
                                   description=sem.get("caption"),
                                   keywords=[sem[k] for k in ("scene", "lighting") if sem.get(k)])
            for enh in self.enhancers:
                enh.enhance(photo, tmp, md)
            dest_base = self.cfg.edited_dir
            validate_output(tmp, self.exiftool, source_md=md, identifier=identifier, kind=photo.kind)

            final = self.namer.reserve(photo, dest_base)
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._same_device(tmp, final.parent)
            replace = final.exists() and self.index.owner_of(final) == photo.key
            publish(tmp, final, replace=replace)
            self.index.add(photo.key, final)
            if force:
                self._remove_other_outputs(photo.key, keep=final)
            dt = time.time() - t0
            self.journal.mark_done(photo.key, final, dt, pipeline=label)
            if self.enhancer is not None and photo.kind == "raw":
                self.journal.put_enhancement(photo.key, label, fallback, enh.to_dict() if enh else {})
            log.info("developed %s -> %s (%.1fs, %s)", src, final, dt, label)
            return "done", None
        except (EngineError, ValidationError, ExifToolError, OSError) as e:
            if isinstance(e, OSError) and e.errno == errno.ENOSPC or "disk space" in str(e):
                self.journal.mark_pending_again(photo.key, f"disk full: {e}", 300)
                log.error("disk full while processing %s; deferring", src)
                return "deferred", str(e)
            status = self.journal.mark_failed_attempt(photo.key, str(e), self.cfg.max_attempts,
                                                      self.cfg.retry_backoff_seconds)
            log.warning("failed %s (%s): %s", src, "giving up" if status == "failed" else "will retry", e)
            return "failed", str(e)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if final is not None:
                self.namer.release(final)

    def _reject(self, photo: SourcePhoto, decision, force: bool, t0: float) -> tuple[str, str | None]:
        """Copy the untouched original into Images Rejected, verify it byte-for-byte,
        publish atomically, then write the XMP sidecar. Only then mark it done."""
        src = photo.path
        final = self.namer.reserve(photo, self.cfg.rejected_dir, ext=src.suffix)
        tmp = tmp_path_for(final)
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tmp)
            shutil.copystat(src, tmp)
            if sha256_file(tmp) != sha256_file(src):
                raise ValidationError("copy of original does not match source")
            replace = final.exists() and self.index.owner_of(final) == photo.key
            publish(tmp, final, replace=replace)
            write_sidecar(sidecar_for(final), identifier_for(photo.key), decision, src.name)
            self.index.add(photo.key, final)
            if force:
                self._remove_other_outputs(photo.key, keep=final)
            dt = time.time() - t0
            self.journal.mark_done(photo.key, final, dt, outcome="rejected")
            log.info("rejected %s -> %s: %s", src, final, decision.summary())
            return "rejected", None
        finally:
            tmp.unlink(missing_ok=True)
            self.namer.release(final)

    def _same_device(self, tmp: Path, target_dir: Path) -> Path:
        """Ensure tmp lives on target_dir's filesystem so publish is atomic."""
        if os.stat(tmp).st_dev == os.stat(target_dir).st_dev:
            return tmp
        moved = tmp_path_for(target_dir / "x.jpg")
        shutil.copyfile(tmp, moved)
        tmp.unlink()
        return moved

    def _remove_other_outputs(self, key: str, keep: Path) -> None:
        for p in list(self.index.by_key.get(key, [])):
            if p != keep and p.exists():
                log.info("reprocess: removing superseded output %s", p)
                p.unlink()
                sidecar_for(p).unlink(missing_ok=True)
                self.index.by_key[key].remove(p)
                self.index.by_path.pop(p, None)
                self.journal.forget_outputs([str(p)])

    # -- convenience -------------------------------------------------------------
    def cycle(self, force_keys: set[str] | None = None, stop: threading.Event | None = None
              ) -> tuple[Plan, CycleStats]:
        self.progress.phase("scanning")
        try:
            plan = self.plan(force_keys)
            self.enqueue(plan, force_keys)
            stats = self.run_due(stop)
        finally:
            self.progress.idle()
        return plan, stats

    def drain(self, force_keys: set[str] | None = None, stop: threading.Event | None = None,
              wait_unsettled: bool = True, max_wait: float | None = None) -> tuple[Plan, CycleStats]:
        """One-shot run: process everything, waiting out transfers and retry backoff
        (bounded by max_wait) so `scan` finishes with nothing runnable left."""
        total = CycleStats()
        deadline = time.time() + (max_wait if max_wait is not None else 3600)
        first = True
        while True:
            plan, stats = self.cycle(force_keys if first else None, stop)
            first = False
            total.processed += stats.processed
            total.rejected += stats.rejected
            total.failed += stats.failed
            total.deferred += stats.deferred
            total.seconds += stats.seconds
            total.errors += stats.errors
            total.failed_keys |= stats.failed_keys
            if stop is not None and stop.is_set():
                break
            waiting = []
            if wait_unsettled and plan.scan and plan.scan.unsettled:
                waiting.append(time.time() + self.cfg.settle_seconds)
            nxt = self.journal.next_due_time()
            if nxt is not None and any(k in self.photos for k in
                                       (j.key for j in self.journal.jobs("pending"))):
                waiting.append(nxt)
            if not waiting or min(waiting) > deadline:
                break
            sleep_for = max(0.5, min(waiting) - time.time())
            log.info("waiting %.0fs for transfers to settle / retries to come due", sleep_for)
            if stop is not None:
                if stop.wait(sleep_for):
                    break
            else:
                time.sleep(sleep_for)
        return plan, total

    def summary(self, plan: Plan) -> Counter:
        c = Counter()
        c["to_process"] = len(plan.to_process)
        c["already_done"] = len(plan.already_done)
        c["failed_permanently"] = len(plan.failed)
        c["skipped"] = len(plan.skipped)
        if plan.scan:
            c["unsettled"] = len(plan.scan.unsettled)
            c["videos_ignored"] = plan.scan.counts.get("video", 0)
        return c
