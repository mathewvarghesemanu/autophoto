"""Folder monitoring with periodic reconciliation.

File-system events only *trigger* work; every pass is a full, cache-backed
reconciliation scan, so missed or coalesced events (common with FSEvents,
network volumes and SD cards) can never lose a photograph.
"""

from __future__ import annotations

import logging
import threading
import time

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .pipeline import Processor

log = logging.getLogger(__name__)


class _Trigger(FileSystemEventHandler):
    def __init__(self, wake: threading.Event, processor: Processor):
        self.wake = wake
        self.processor = processor
        self.last_event = 0.0

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory and event.event_type == "modified":
            return
        path = str(getattr(event, "dest_path", "") or event.src_path)
        if any(path.startswith(str(d)) for d in self.processor.cfg.output_dirs):
            return
        self.last_event = time.time()
        self.wake.set()


def watch(processor: Processor, stop: threading.Event, debounce: float = 3.0) -> None:
    cfg = processor.cfg
    wake = threading.Event()
    handler = _Trigger(wake, processor)
    observer = Observer()
    watched = []
    for src in cfg.sources:
        if src.is_dir():
            observer.schedule(handler, str(src), recursive=True)
            watched.append(src)
        else:
            log.warning("source not available, relying on reconciliation: %s", src)
    observer.start()
    log.info("watching %s", ", ".join(map(str, watched)) or "(nothing yet)")
    # A stop request must interrupt the idle wait below.
    threading.Thread(target=lambda: (stop.wait(), wake.set()), daemon=True,
                     name="stop-relay").start()

    next_reconcile = 0.0  # reconcile immediately at startup
    next_wake: float | None = None
    try:
        while not stop.is_set():
            now = time.time()
            due = [next_reconcile] + ([next_wake] if next_wake else [])
            timeout = max(0.0, min(due) - now)
            woke = wake.wait(timeout=min(timeout, 60))
            if stop.is_set():
                break
            if woke:
                wake.clear()
                # Debounce bursts (card imports produce thousands of events).
                while time.time() - handler.last_event < debounce and not stop.is_set():
                    time.sleep(0.5)
            elif time.time() < min(due):
                continue  # 60s heartbeat, nothing due

            reconcile = time.time() >= next_reconcile
            if reconcile:
                processor.index.build()  # notice outputs deleted/moved by hand
                next_reconcile = time.time() + cfg.reconcile_interval_seconds
                # Newly mounted volumes: start watching them.
                for src in cfg.sources:
                    if src not in watched and src.is_dir():
                        observer.schedule(handler, str(src), recursive=True)
                        watched.append(src)
                        log.info("now watching %s", src)
            try:
                plan, stats = processor.cycle(stop=stop)
            except Exception:  # keep the daemon alive; launchd restarts on crash anyway
                log.exception("processing cycle failed")
                next_wake = time.time() + 60
                continue
            if stats.processed or stats.failed or reconcile:
                log.info("cycle: %s; processed=%d failed=%d (%.1fs)",
                         dict(processor.summary(plan)), stats.processed, stats.failed, stats.seconds)

            # Schedule the next pass: unsettled transfers and retry backoff.
            candidates = []
            if plan.scan and plan.scan.unsettled:
                candidates.append(time.time() + cfg.settle_seconds)
            nxt = processor.journal.next_due_time()
            if nxt is not None and any(j.key in processor.photos
                                       for j in processor.journal.jobs("pending")):
                candidates.append(max(nxt, time.time() + 1))
            next_wake = min(candidates) if candidates else None
    finally:
        observer.stop()
        observer.join(timeout=10)
