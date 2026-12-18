"""macOS launchd user agent integration."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from .config import bundled_exiftool

LABEL = "local.autophoto.watch"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def missing_interpreter() -> str | None:
    """The installed agent's Python, if it no longer exists (the app was moved or deleted)."""
    try:
        program = plistlib.loads(plist_path().read_bytes())["ProgramArguments"][0]
    except (OSError, ValueError, KeyError, IndexError, plistlib.InvalidFileException):
        return None
    return None if Path(program).exists() else program


def build_plist(config_path: Path, log_dir: Path) -> dict:
    # Writing .pyc files into AutoPhoto.app would break its code signature.
    bundle_env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"} if bundled_exiftool() else {}
    return {
        "Label": LABEL,
        # The venv's interpreter: no shell, no uv needed at runtime.
        "ProgramArguments": [sys.executable, "-m", "autophoto", "--config", str(config_path), "watch"],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # restart after crashes, not after clean stop
        "ThrottleInterval": 30,
        # "Background" (plus LowPriorityIO) let macOS throttle development about 10x
        # (65 s instead of ~6 s per photo, measured): Standard with a mild nice instead.
        "ProcessType": "Standard",
        "Nice": 5,
        "ExitTimeOut": 120,  # let in-flight developments finish on SIGTERM
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "LANG": "en_US.UTF-8",
            **bundle_env,
        },
        "StandardOutPath": str(log_dir / "launchd.out.log"),
        "StandardErrorPath": str(log_dir / "launchd.err.log"),
        "WorkingDirectory": str(log_dir),
    }


def install(config_path: Path, log_dir: Path, load: bool) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        plistlib.dump(build_plist(config_path.resolve(), log_dir), f)
    if load:
        domain = f"gui/{os.getuid()}"
        subprocess.run(["launchctl", "bootout", domain, str(path)], capture_output=True)
        subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    return path


def uninstall() -> bool:
    path = plist_path()
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)], capture_output=True)
    if path.exists():
        path.unlink()
        return True
    return False
