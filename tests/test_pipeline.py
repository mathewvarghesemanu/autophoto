"""Pipeline behaviour tests (real ExifTool, fake development engine)."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import time

import pytest
from PIL import Image

from autophoto.config import ConfigError, config_from_dict
from autophoto.engine import EngineError
from autophoto.metadata import ExifTool
from autophoto.scanner import TMP_PREFIX

from .conftest import EXIFTOOL, FakeEngine, make_jpeg, needs_exiftool, outputs

pytestmark = needs_exiftool


def run(proc, **kw):
    plan, stats = proc.drain(wait_unsettled=False, max_wait=0, **kw)
    return plan, stats


def read(path):
    return ExifTool(EXIFTOOL).read_one(path)


# -- basic flow, repeated execution, idempotence --------------------------------

def test_processes_and_preserves_structure(env):
    make_jpeg(env.src / "2026" / "trip" / "DSC0001.JPG")
    proc = env.make()
    _, stats = run(proc)
    assert stats.processed == 1
    out = env.edited / "2026" / "trip" / "DSC0001.jpg"
    assert out.exists()
    md = read(out)
    assert md.datetime_original == "2026:01:02 03:04:05"
    assert md.preserved_filename == "DSC0001.JPG"
    assert md.identifier == "autophoto:v1:exif:dsc0001|2026:01:02 03:04:05|"
    assert env.rejected.is_dir()  # created, unused in phase 1


def test_repeated_execution_is_idempotent(env):
    for i in range(3):
        make_jpeg(env.src / f"IMG_{i}.jpg", dto=f"2026:01:02 03:04:0{i}", seed=i)
    proc = env.make()
    assert run(proc)[1].processed == 3
    before = {p: p.stat().st_mtime_ns for p in outputs(env.out)}
    engine = FakeEngine()
    for _ in range(2):  # fresh processes, same state dir
        proc2 = env.make(engine=engine)
        assert run(proc2)[1].processed == 0
    assert engine.calls == []
    assert {p: p.stat().st_mtime_ns for p in outputs(env.out)} == before


def test_originals_never_modified(env):
    src = make_jpeg(env.src / "keep.jpg")
    data, st = src.read_bytes(), src.stat()
    run(env.make())
    assert src.read_bytes() == data
    assert src.stat().st_mtime_ns == st.st_mtime_ns


def test_dry_run_changes_nothing(env, capsys):
    from autophoto.cli import _dry_run
    make_jpeg(env.src / "a.jpg")
    proc = env.make()
    assert _dry_run(proc) == 0
    assert "would develop" in capsys.readouterr().out
    assert outputs(env.edited) == []


# -- identity -------------------------------------------------------------------

def test_raw_preferred_over_jpeg(env):
    # Same stem + same capture time -> same photograph; the RAW wins.
    make_jpeg(env.src / "DSC0100.jpg", seed=1)
    make_jpeg(env.src / "DSC0100.ARW", seed=2)  # JPEG bytes under a RAW name
    engine = FakeEngine()
    plan, stats = run(env.make(engine=engine))
    assert stats.processed == 1
    assert [p.name for p in engine.calls] == ["DSC0100.ARW"]
    assert [why for _, why in plan.skipped] == ["raw-preferred"]
    assert [p.name for p in outputs(env.edited)] == ["DSC0100.jpg"]


def test_matching_ignores_extension_case(env):
    make_jpeg(env.src / "dsc0101.JPEG")
    make_jpeg(env.src / "DSC0101.arw")
    engine = FakeEngine()
    run(env.make(engine=engine))
    assert [p.name for p in engine.calls] == ["DSC0101.arw"]


def test_jpeg_without_exif_next_to_raw_is_sibling(env):
    make_jpeg(env.src / "DSC0102.ARW")
    make_jpeg(env.src / "DSC0102.JPG", dto=None)
    engine = FakeEngine()
    plan, _ = run(env.make(engine=engine))
    assert [p.name for p in engine.calls] == ["DSC0102.ARW"]
    assert any(why == "jpeg-sibling-of-raw" for _, why in plan.skipped)


def test_subsec_distinguishes_burst_frames(env):
    # Same stem can't share a folder, so use two folders + multiple sources... the
    # simplest realistic case: different subseconds give different keys.
    a = make_jpeg(env.src / "a" / "B.jpg", subsec="10")
    b = make_jpeg(env.src / "b" / "B.jpg", subsec="20")
    proc = env.make()
    run(proc)
    keys = {read(p).identifier for p in outputs(env.edited)}
    assert len(keys) == 2 and all(k.endswith(("|10", "|20")) for k in keys)
    assert a.exists() and b.exists()


def test_missing_exif_uses_hash_and_persists(env):
    p = make_jpeg(env.src / "scan.jpg", dto=None)
    proc = env.make()
    run(proc)
    out = env.edited / "scan.jpg"
    ident = read(out).identifier
    assert ident.startswith("autophoto:v1:sha256:")
    con = sqlite3.connect(proc.cfg.db_path)
    (digest,) = con.execute("SELECT sha256 FROM source_files WHERE path=?", (str(p),)).fetchone()
    assert ident.endswith(digest)
    # Identical bytes copied elsewhere = same photograph = skipped.
    shutil.copy(p, env.src / "copy-of-scan.jpg")
    assert run(env.make())[1].processed == 0


# -- collisions -----------------------------------------------------------------

def test_collision_with_unrelated_existing_output(env):
    make_jpeg(env.src / "DSC0200.jpg", dto="2026:05:05 05:05:05")
    # An unrelated file (different capture) already sits at the target name.
    env.edited.mkdir(parents=True)
    unrelated = make_jpeg(env.edited / "DSC0200.jpg", dto="2020:01:01 00:00:00", seed=9)
    original_bytes = unrelated.read_bytes()
    run(env.make())
    assert unrelated.read_bytes() == original_bytes
    assert (env.edited / "DSC0200-2.jpg").exists()


def test_collision_after_counter_wrap(env):
    # Camera counter wrapped: same filename, different photograph, same folder later.
    p = make_jpeg(env.src / "DSC0001.jpg", dto="2025:01:01 10:00:00", seed=1)
    run(env.make())
    p.unlink()
    make_jpeg(env.src / "DSC0001.jpg", dto="2026:06:01 10:00:00", seed=2)
    run(env.make())
    names = sorted(x.name for x in outputs(env.edited))
    assert names == ["DSC0001-2.jpg", "DSC0001.jpg"]
    dtos = {read(x).datetime_original for x in outputs(env.edited)}
    assert dtos == {"2025:01:01 10:00:00", "2026:06:01 10:00:00"}


def test_multiple_sources_do_not_collide(env):
    other = env.tmp / "card2"
    make_jpeg(env.src / "DSC1.jpg", dto="2026:01:01 01:01:01")
    make_jpeg(other / "DSC1.jpg", dto="2026:02:02 02:02:02")
    proc = env.make(sources=[str(env.src), str(other)])
    assert run(proc)[1].processed == 2
    assert {p.relative_to(env.edited).as_posix() for p in outputs(env.edited)} == {
        "src/DSC1.jpg", "card2/DSC1.jpg"}


# -- existing outputs -------------------------------------------------------------

def test_skips_photo_present_in_rejected(env):
    make_jpeg(env.src / "DSC0300.jpg")
    proc = env.make()
    run(proc)
    out = env.edited / "DSC0300.jpg"
    env.rejected.mkdir(exist_ok=True)
    out.rename(env.rejected / "DSC0300.jpg")  # user (or phase 2) rejected it
    assert run(env.make())[1].processed == 0
    assert not out.exists()


def test_recognises_foreign_output_by_name_and_timestamp(env):
    # An output from another tool: no identity record, but same stem + capture time.
    make_jpeg(env.src / "DSC0400.ARW")
    env.edited.mkdir(parents=True)
    make_jpeg(env.edited / "DSC0400.jpg")
    engine = FakeEngine()
    assert run(env.make(engine=engine))[1].processed == 0
    assert engine.calls == []


def test_deleted_output_is_regenerated(env):
    make_jpeg(env.src / "DSC0500.jpg")
    run(env.make())
    (env.edited / "DSC0500.jpg").unlink()
    assert run(env.make())[1].processed == 1


def test_rebuild_index_from_outputs(env):
    make_jpeg(env.src / "x" / "A.jpg")
    make_jpeg(env.src / "B.jpg", dto=None)
    proc = env.make()
    run(proc)
    proc.journal.close()
    for f in proc.cfg.state_dir.glob("journal.sqlite3*"):
        f.unlink()
    engine = FakeEngine()
    proc2 = env.make(engine=engine)
    assert len(proc2.index.by_key) == 2
    assert run(proc2)[1].processed == 0
    assert engine.calls == []


# -- exclusions ---------------------------------------------------------------------

def test_videos_and_junk_ignored(env):
    for name in ["clip.MP4", "clip.mov", "M4ROOT/CLIP/C0001.MP4", "._DSC1.ARW", ".hidden.jpg",
                 "notes.txt", "DSC2.ARW.download"]:
        f = env.src / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 100)
    make_jpeg(env.src / "real.jpg")
    engine = FakeEngine()
    plan, stats = run(env.make(engine=engine))
    assert [p.name for p in engine.calls] == ["real.jpg"]
    assert plan.scan.counts["video"] == 3


def test_output_inside_source_is_excluded(env, tmp_path):
    make_jpeg(env.src / "a.jpg")
    proc = env.make(output_root=str(env.src / "processed"))
    run(proc)
    assert run(env.make(output_root=str(env.src / "processed")))[1].processed == 0
    assert len(outputs(env.src / "processed")) == 1


def test_source_inside_output_rejected():
    with pytest.raises(ConfigError):
        config_from_dict({"sources": ["/tmp/o/Images Edited/x"], "output_root": "/tmp/o"})


# -- partial transfers, corruption, retries --------------------------------------------

def test_partial_transfer_waits_for_settle(env):
    p = make_jpeg(env.src / "busy.jpg")
    proc = env.make(settle_seconds=1.0)
    plan, stats = run(proc)
    assert stats.processed == 0 and plan.scan.unsettled == [p]
    time.sleep(1.1)
    assert run(env.make(settle_seconds=1.0))[1].processed == 1


def test_growing_file_is_not_processed(env):
    p = make_jpeg(env.src / "grow.jpg", size=(800, 600))
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])  # transfer in progress
    proc = env.make(settle_seconds=0.6)
    assert run(proc)[1].processed == 0
    time.sleep(0.3)
    p.write_bytes(data)  # transfer completes; writes reset the settle clock
    assert run(env.make(settle_seconds=0.6))[1].processed == 0
    time.sleep(0.7)
    assert run(env.make(settle_seconds=0.6))[1].processed == 1


def test_truncated_then_fixed_transfer(env):
    good = make_jpeg(env.src / "t.jpg", size=(800, 600)).read_bytes()
    (env.src / "t.jpg").write_bytes(good[:3000])  # aborted copy that stopped growing
    proc = env.make()
    _, stats = run(proc)
    assert stats.processed == 0
    run(proc)
    run(proc)  # exhaust attempts
    assert proc.journal.counts().get("failed") == 1
    assert outputs(env.edited) == []
    (env.src / "t.jpg").write_bytes(good)  # user re-copies the file
    assert run(env.make())[1].processed == 1


def test_corrupted_raw_fails_cleanly(env):
    (env.src / "bad.ARW").write_bytes(b"garbage" * 1000)
    make_jpeg(env.src / "fine.jpg")
    proc = env.make(max_attempts=2)
    for _ in range(3):
        run(proc)
    assert proc.journal.counts() == {"done": 1, "failed": 1}
    failed = proc.journal.jobs("failed")[0]
    assert failed.attempts == 2 and "cannot decode" in failed.last_error
    assert [p.name for p in outputs(env.edited)] == ["fine.jpg"]
    assert not list(env.out.rglob(TMP_PREFIX + "*"))


def test_transient_engine_failure_is_retried(env):
    class Flaky(FakeEngine):
        n = 0

        def develop(self, *a, **k):
            Flaky.n += 1
            if Flaky.n == 1:
                raise EngineError("transient")
            return super().develop(*a, **k)

    make_jpeg(env.src / "f.jpg")
    proc = env.make(engine=Flaky())
    run(proc)
    run(proc)
    assert proc.journal.counts() == {"done": 1}


def test_invalid_output_is_never_published(env):
    class Broken(FakeEngine):
        def develop(self, source, target, *a, **k):
            target.write_bytes(b"\xff\xd8\xff not really a jpeg")

    make_jpeg(env.src / "v.jpg")
    proc = env.make(engine=Broken(), max_attempts=1)
    run(proc)
    assert outputs(env.edited) == []
    assert proc.journal.jobs("failed")


# -- crash recovery ----------------------------------------------------------------------

def test_recovers_interrupted_job_and_temp_files(env):
    make_jpeg(env.src / "c.jpg")
    proc = env.make()
    plan = proc.plan()
    proc.enqueue(plan)
    job = proc.journal.claim(plan.to_process[0].key)  # crash right after claiming
    assert job.status == "processing"
    env.edited.mkdir(parents=True, exist_ok=True)
    leftover = env.edited / f"{TMP_PREFIX}dead.jpg"
    leftover.write_bytes(b"partial")
    proc.journal.close()

    proc2 = env.make()  # startup() performs recovery
    assert not leftover.exists()
    assert run(proc2)[1].processed == 1
    assert proc2.journal.counts() == {"done": 1}


def test_kill_during_processing_then_resume(env):
    """SIGKILL a real `autophoto scan` process mid-run, then finish with a new one."""
    import os
    import signal
    import sys
    for i in range(8):
        make_jpeg(env.src / f"K{i}.jpg", size=(2400, 1600), dto=f"2026:01:01 00:00:0{i}", seed=i)
    cfg_file = env.tmp / "cfg.yaml"
    cfg_file.write_text(f"sources: ['{env.src}']\noutput_root: '{env.out}'\n"
                        f"state_dir: '{env.tmp / 'state'}'\nsettle_seconds: 0\nworkers: 1\n"
                        f"exiftool: '{EXIFTOOL}'\n")
    script = (
        "import sys, time; sys.path.insert(0, {!r})\n"
        "from conftest import FakeEngine\n"
        "import autophoto.cli as c\n"
        "c.RawTherapeeEngine = lambda cfg: FakeEngine(delay=0.4)\n"
        "c.check_tools = lambda cfg: []\n"
        "sys.exit(c.main(['-c', {!r}, 'scan', '--no-wait']))\n"
    ).format(str(__import__('pathlib').Path(__file__).parent), str(cfg_file))
    p = subprocess.Popen([sys.executable, "-c", script], stderr=subprocess.DEVNULL)
    deadline = time.time() + 20
    while time.time() < deadline and len(list(env.edited.glob("K*.jpg"))) < 2:
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    done_before = len(list(env.edited.glob("K*.jpg")))
    assert 0 < done_before < 8
    for f in env.edited.glob("K*.jpg"):  # everything published is complete
        Image.open(f).load()

    proc = env.make()
    _, stats = run(proc)
    assert stats.processed == 8 - done_before
    assert len(list(env.edited.glob("K*.jpg"))) == 8
    assert not list(env.out.rglob(TMP_PREFIX + "*"))
    assert proc.journal.counts() == {"done": 8}


def test_instance_lock(env):
    from autophoto.pipeline import AlreadyRunning, InstanceLock
    proc = env.make()
    with InstanceLock(proc.cfg.state_dir), pytest.raises(AlreadyRunning):
        with InstanceLock(proc.cfg.state_dir):
            pass


# -- metadata -----------------------------------------------------------------------------

def test_orientation_applied_and_reset(env):
    make_jpeg(env.src / "portrait.jpg", size=(600, 400), orientation=6)
    run(env.make())
    out = env.edited / "portrait.jpg"
    with Image.open(out) as im:
        assert im.size == (400, 600)
    assert read(out).orientation == 1


@pytest.mark.parametrize("preserve", [True, False])
def test_gps_preservation_configurable(env, preserve):
    make_jpeg(env.src / "geo.jpg", gps=(37.77, -122.42))
    run(env.make(preserve_gps=preserve))
    out = subprocess.run([EXIFTOOL, "-n", "-s3", "-GPSLatitude", str(env.edited / "geo.jpg")],
                         capture_output=True, text=True).stdout.strip()
    assert (out == "37.77") if preserve else (out == "")


def test_reprocess_replaces_in_place(env):
    make_jpeg(env.src / "r.jpg")
    proc = env.make()
    run(proc)
    out = env.edited / "r.jpg"
    ino = out.stat().st_ino
    key = next(iter(proc.photos))
    engine = FakeEngine()
    proc2 = env.make(engine=engine)
    _, stats = proc2.drain(force_keys={key}, wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and len(engine.calls) == 1
    assert outputs(env.edited) == [out] and out.stat().st_ino != ino


def test_launchd_plist(tmp_path):
    from autophoto.launchd import build_plist
    pl = build_plist(tmp_path / "c.yaml", tmp_path)
    assert pl["ProgramArguments"][-1] == "watch"
    assert pl["KeepAlive"] == {"SuccessfulExit": False}


def test_watcher_picks_up_new_files_and_stops_promptly(env):
    import threading

    from autophoto.watcher import watch
    proc = env.make(settle_seconds=0.5, reconcile_interval_seconds=3600)
    stop = threading.Event()
    t = threading.Thread(target=watch, args=(proc, stop), kwargs={"debounce": 0.2})
    t.start()
    try:
        time.sleep(1.0)
        make_jpeg(env.src / "new" / "W1.jpg")
        (env.src / "new" / "movie.MOV").write_bytes(b"\0" * 10)
        deadline = time.time() + 20
        while time.time() < deadline and not (env.edited / "new" / "W1.jpg").exists():
            time.sleep(0.1)
        assert (env.edited / "new" / "W1.jpg").exists()
    finally:
        t0 = time.time()
        stop.set()
        t.join(timeout=15)
    assert not t.is_alive() and time.time() - t0 < 5


def test_low_disk_space_defers_without_burning_attempts(env):
    make_jpeg(env.src / "d.jpg")
    proc = env.make(min_free_space_mb=10**9)
    _, stats = run(proc)
    assert stats.processed == 0 and stats.deferred == 1
    job = proc.journal.jobs("pending")[0]
    assert job.attempts == 0 and "disk space" in job.last_error
    assert outputs(env.edited) == []
