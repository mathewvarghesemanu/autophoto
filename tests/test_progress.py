"""Stop requests interrupt culling promptly; progress is reported for the app."""

from __future__ import annotations

import json
import threading

import autophoto.culling as culling
from autophoto import progress

from .conftest import make_jpeg, needs_exiftool


@needs_exiftool
def test_stop_during_assessment_processes_nothing_and_keeps_work(env, monkeypatch):
    for i in range(8):
        make_jpeg(env.src / f"DSC{i:04d}.ARW", seed=i)
    proc = env.make(quality={"workers": 1, "models_dir": str(env.tmp / "m")})
    stop = threading.Event()
    real = culling.assess
    calls = []

    def assess_then_stop(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            stop.set()                    # e.g. "Watch automatically" switched off
        return real(*a, **k)
    monkeypatch.setattr(culling, "assess", assess_then_stop)
    plan, stats = proc.cycle(stop=stop)
    assert len(plan.to_process) == 8
    assert len(calls) == 2                      # the other 6 were skipped, not assessed
    assert stats.processed == stats.rejected == 0
    assert not list(env.edited.rglob("*.jpg"))
    stop.clear()
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 8 and len(calls) == 8    # the 2 finished assessments were kept


@needs_exiftool
def test_progress_reports_phases_and_current_file(env):
    make_jpeg(env.src / "DSC0001.ARW")
    proc = env.make()
    seen = []
    real_write = proc.progress._write

    def spy():
        real_write()
        seen.append(json.loads(proc.progress.path.read_text()))
    proc.progress._write = spy
    proc.drain(wait_unsettled=False, max_wait=0)
    phases = [s["phase"] for s in seen]
    assert phases[0] == "scanning" and "checking" in phases and "developing" in phases and phases[-1] == "idle"
    dev = [s for s in seen if s["phase"] == "developing" and s["current"]]
    assert dev and dev[0]["current"][0].endswith("DSC0001.ARW") and dev[0]["total"] == 1
    assert progress.read(proc.cfg.state_dir)["phase"] == "idle"      # this process is alive


def test_progress_from_dead_process_is_ignored(tmp_path):
    (tmp_path / progress.FILE).write_text(json.dumps({"phase": "developing", "pid": 999_999_9}))
    assert progress.read(tmp_path) is None
