"""JSON bridge for the macOS app (`autophoto app get|set|status|tools`).

The app never parses YAML or the journal itself: it calls these commands and
reads one JSON object from stdout. `set` merges into the YAML config, keeps
every key the app does not manage, validates the result with the same loader
the daemon uses, and writes atomically.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .config import ConfigError, config_from_dict, find_exiftool, find_rawtherapee

STRICTNESS = ["conservative", "balanced", "aggressive"]


def _read_raw(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        return {}


def _profiles(raw: dict) -> list[str]:
    from .enhance.profiles import resolve_profiles
    try:
        return sorted(resolve_profiles((raw.get("enhancement") or {}).get("profiles") or {}))
    except Exception:  # noqa: BLE001 - an invalid file still has to be shown
        return ["baseline", "deep", "natural", "subtle"]


def settings(path: Path) -> dict:
    raw = _read_raw(path)
    q = raw.get("quality") or {}
    e = raw.get("enhancement") or {}
    s = e.get("semantic") or {}
    out = raw.get("output_root")
    error = None
    missing = missing_folders(raw)
    if raw and not missing:
        try:
            config_from_dict(raw)
        except ConfigError as ex:
            error = str(ex)
    return {
        "config_path": str(path),
        "exists": path.exists(),
        "error": error,
        "sources": [str(Path(p).expanduser()) for p in raw.get("sources") or []],
        "edited_dir": str(Path(raw.get("edited_dir") or (out and Path(out) / "Images Edited") or "").expanduser())
        if (raw.get("edited_dir") or out) else None,
        "rejected_dir": str(Path(raw.get("rejected_dir") or (out and Path(out) / "Images Rejected") or "")
                            .expanduser()) if (raw.get("rejected_dir") or out) else None,
        "culling_enabled": bool(q.get("enabled", True)),
        "strictness": q.get("strictness", "conservative"),
        "enhancement_enabled": bool(e.get("enabled", True)),
        "profile": e.get("profile", "natural"),
        "profiles": _profiles(raw),
        "semantic_enabled": bool(s.get("enabled", False)),
        "missing": missing,
    }


def apply(raw: dict, changes: dict) -> dict:
    raw = dict(raw)
    if "sources" in changes:
        raw["sources"] = [str(Path(p).expanduser()) for p in changes["sources"]]
    for key in ("edited_dir", "rejected_dir"):
        if key in changes:
            raw[key] = str(Path(changes[key]).expanduser())
    if "edited_dir" in changes or "rejected_dir" in changes:
        # Explicit folders replace output_root; keep the other folder where it was.
        root = raw.pop("output_root", None)
        if root:
            raw.setdefault("edited_dir", str(Path(root) / "Images Edited"))
            raw.setdefault("rejected_dir", str(Path(root) / "Images Rejected"))
    q = dict(raw.get("quality") or {})
    if "culling_enabled" in changes:
        q["enabled"] = bool(changes["culling_enabled"])
    if "strictness" in changes:
        if changes["strictness"] not in STRICTNESS:
            raise ConfigError(f"strictness must be one of {', '.join(STRICTNESS)}")
        q["strictness"] = changes["strictness"]
    if q:
        raw["quality"] = q
    e = dict(raw.get("enhancement") or {})
    if "enhancement_enabled" in changes:
        e["enabled"] = bool(changes["enhancement_enabled"])
    if "profile" in changes:
        e["profile"] = changes["profile"]
    if "semantic_enabled" in changes:
        e["semantic"] = {**(e.get("semantic") or {}), "enabled": bool(changes["semantic_enabled"])}
    if e:
        raw["enhancement"] = e
    return raw


def missing_folders(raw: dict) -> list[str]:
    """Folders still to choose; the app sets them one at a time."""
    out = raw.get("output_root")
    missing = []
    if not raw.get("sources"):
        missing.append("camera folder")
    if not (raw.get("edited_dir") or out):
        missing.append("edited folder")
    if not (raw.get("rejected_dir") or out):
        missing.append("rejected folder")
    return missing


def validate(raw: dict) -> None:
    if missing_folders(raw):
        _validate_partial(raw)
        return
    cfg = config_from_dict(raw)
    if cfg.edited_dir == cfg.rejected_dir:
        raise ConfigError("the edited and rejected folders must be different")
    for src in cfg.sources:
        if src == cfg.edited_dir or src == cfg.rejected_dir:
            raise ConfigError(f"{src} cannot be both the camera folder and an output folder")


def _validate_partial(raw: dict) -> None:
    """Checks that make sense before all three folders are chosen."""
    def p(v):
        return Path(v).expanduser().resolve() if v else None
    sources = [p(x) for x in raw.get("sources") or []]
    edited, rejected = p(raw.get("edited_dir")), p(raw.get("rejected_dir"))
    if edited and edited == rejected:
        raise ConfigError("the edited and rejected folders must be different")
    for src in sources:
        for out in (edited, rejected):
            if out and (out == src or out in src.parents):
                raise ConfigError(f"source {src} is inside output directory {out}")
    q = raw.get("quality") or {}
    if q.get("strictness", "conservative") not in STRICTNESS:
        raise ConfigError(f"strictness must be one of {', '.join(STRICTNESS)}")
    profile = (raw.get("enhancement") or {}).get("profile", "natural")
    if profile not in _profiles(raw):
        raise ConfigError(f"unknown enhancement profile {profile!r}")


def save(path: Path, changes: dict) -> dict:
    raw = apply(_read_raw(path), changes)
    validate(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config-", suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write("# Written by autophoto (app). Keys the app does not manage are kept.\n")
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    os.replace(tmp, path)
    restarted = _restart_agent_if_loaded()
    return {**settings(path), "agent_restarted": restarted}


def _agent_loaded() -> bool:
    from .launchd import LABEL
    r = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    return r.returncode == 0


def _restart_agent_if_loaded() -> bool:
    """The watcher reads its config once; restart it so new folders take effect."""
    from .launchd import LABEL
    if not _agent_loaded():
        return False
    subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    return True


def tools(path: Path) -> dict:
    """Whether the external programs actually run. Works before any folder is chosen."""
    from .config import EngineConfig
    from .engine import EngineError, RawTherapeeEngine
    from .metadata import ExifTool, ExifToolError
    raw = _read_raw(path)
    rt = find_rawtherapee((raw.get("engine") or {}).get("rawtherapee_cli"))
    et = find_exiftool(raw.get("exiftool"))
    out = {"rawtherapee": None, "rawtherapee_error": None, "rawtherapee_path": rt,
           "exiftool": None, "exiftool_error": None, "exiftool_path": et}
    try:
        version = RawTherapeeEngine(EngineConfig(rawtherapee_cli=rt)).version()
        if "unknown" in version:   # blocked by macOS, crashed, or not RawTherapee
            out["rawtherapee_error"] = f"{rt} did not start"
        else:
            out["rawtherapee"] = version
    except (EngineError, OSError, subprocess.SubprocessError) as e:
        out["rawtherapee_error"] = str(e)
    try:
        out["exiftool"] = ExifTool(et).version() or None
    except (ExifToolError, OSError, subprocess.SubprocessError) as e:
        out["exiftool_error"] = str(e)
    return out


def status(path: Path, limit: int = 60) -> dict:
    from .launchd import missing_interpreter, plist_path
    from .pipeline import AlreadyRunning, InstanceLock
    base = {"configured": False, "agent_installed": plist_path().exists(), "agent_loaded": _agent_loaded(),
            "running": False, "pid": None, "recent": [], "counts": {}, "problems": [], "progress": None}
    try:
        cfg = config_from_dict(_read_raw(path))
    except ConfigError as e:
        raw = _read_raw(path)
        return {**base, "problems": [] if missing_folders(raw) else [str(e)]}
    base["configured"] = True
    from .progress import read as read_progress
    base["progress"] = read_progress(cfg.state_dir)
    base["progress_path"] = str(cfg.state_dir / "progress.json")
    base["log_path"] = str(cfg.state_dir / "logs" / "launchd.err.log")
    lock = cfg.state_dir / "autophoto.lock"
    if lock.exists():
        try:
            with InstanceLock(cfg.state_dir):
                pass
        except AlreadyRunning:
            base["running"] = True
            base["pid"] = lock.read_text().strip() or None
    base["problems"] = [f"camera folder not found: {s}" for s in cfg.sources if not s.is_dir()]
    if missing_interpreter():
        base["problems"].append("automatic watching points to an app that was moved or deleted: "
                                "turn Watch on again")
    if not cfg.db_path.exists():
        return base
    con = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        counts = {r[0]: r[1] for r in con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")}
        rows = con.execute(
            "SELECT j.key, j.source_path, j.output_path, j.status, j.last_error, j.updated_at, j.duration_s, "
            "a.decision, e.pipeline, e.fallback FROM jobs j "
            "LEFT JOIN assessments a ON a.key = j.key LEFT JOIN enhancements e ON e.key = j.key "
            "ORDER BY j.updated_at DESC LIMIT ?", (limit,)).fetchall()
        done = [p for (p,) in con.execute(
            "SELECT output_path FROM jobs WHERE status='done' AND output_path IS NOT NULL")]
    except sqlite3.OperationalError as e:   # journal from an older version, before first startup
        return {**base, "problems": base["problems"] + [f"journal not ready: {e}"]}
    finally:
        con.close()
    rejected = sum(1 for p in done if Path(p).is_relative_to(cfg.rejected_dir))
    edited = len(done) - rejected
    recent = []
    for r in rows:
        out = Path(r["output_path"]) if r["output_path"] else None
        if r["status"] != "done" or out is None:
            outcome = r["status"]
        elif out.is_relative_to(cfg.rejected_dir):
            outcome = "rejected"
        else:
            outcome = "edited"
        reasons = []
        if outcome == "rejected" and r["decision"]:
            reasons = [x.get("detail") or x.get("code") for x in json.loads(r["decision"]).get("reasons", [])]
        recent.append({"source": r["source_path"], "output": str(out) if out else None, "outcome": outcome,
                       "updated_at": r["updated_at"], "seconds": r["duration_s"], "error": r["last_error"],
                       "pipeline": r["pipeline"], "fallback": r["fallback"], "reasons": reasons})
    base["counts"] = {"edited": edited, "rejected": rejected, "pending": counts.get("pending", 0),
                      "processing": counts.get("processing", 0), "failed": counts.get("failed", 0)}
    base["recent"] = recent
    return base


def main(path: Path, argv: list[str]) -> int:
    action = argv[0] if argv else "get"
    try:
        if action == "get":
            out = settings(path)
        elif action == "set":
            out = save(path, json.loads(argv[1] if len(argv) > 1 else sys.stdin.read()))
        elif action == "status":
            out = status(path)
        elif action == "tools":
            out = tools(path)
        else:
            print(json.dumps({"error": f"unknown action {action!r}"}))
            return 2
    except (ConfigError, ValueError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps(out))
    return 0
