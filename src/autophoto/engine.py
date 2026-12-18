"""Development engines.

Phase 1 ships one engine, RawTherapee CLI. Processing parameters are generated
as partial .pp3 profiles layered on top of RawTherapee's neutral defaults, so
results do not depend on the user's RawTherapee GUI preferences.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .config import EngineConfig
from .metadata import Metadata

log = logging.getLogger(__name__)


class EngineError(RuntimeError):
    pass


class DevelopEngine(Protocol):
    name: str

    def version(self) -> str: ...

    def develop(self, source: Path, target: Path, md: Metadata | None, kind: str,
                jpeg_quality: int) -> None:
        """Render `source` (kind 'raw' or 'jpeg') to an upright sRGB JPEG at `target`."""


# --------------------------------------------------------------------------
# Profile generation
# --------------------------------------------------------------------------

def _section(name: str, **kv) -> str:
    lines = [f"[{name}]"]
    for k, v in kv.items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        lines.append(f"{k}={v}")
    return "\n".join(lines) + "\n"


HEADER = _section("Version", AppVersion="5.13", Version=351)

OUTPUT_SRGB = _section(
    "Color Management",
    OutputProfile="RTv4_sRGB", OutputProfileIntent="Relative", OutputBPC=True,
)


def noise_tier(iso: int | None) -> str:
    if iso is None or iso <= 400:
        return "low"
    if iso <= 1600:
        return "medium"
    if iso <= 6400:
        return "high"
    return "very_high"


def raw_profile(cfg: EngineConfig, iso: int | None) -> str:
    """Automatic development profile for a RAW file."""
    parts = [HEADER]

    # White balance: as-shot camera WB is usually the most natural; "auto" uses
    # RawTherapee's temperature-correlation auto WB.
    wb = "Camera" if cfg.white_balance == "camera" else "autitcgreen"
    parts.append(_section("White Balance", Enabled=True, Setting=wb))

    # Exposure + tone mapping.
    if cfg.exposure == "match_camera":
        # Auto-matched tone curve: fits a curve so the RAW matches the brightness
        # and contrast of the camera's embedded JPEG rendering.
        parts.append(_section("Exposure", Auto=False, HistogramMatching=True))
    elif cfg.exposure == "auto_levels":
        parts.append(_section("Exposure", Auto=True, Clip=0.02, HistogramMatching=False))

    # Highlight reconstruction of clipped channels.
    parts.append(_section("HLRecovery", Enabled=True, Method="Coloropp"))

    if cfg.shadows_highlights:
        parts.append(_section("Shadows & Highlights", Enabled=True, Highlights=15,
                              HighlightTonalWidth=70, Shadows=15, ShadowTonalWidth=30,
                              Radius=40, Lab=False))

    # Colour: auto-matched camera profile (picks the bundled DCP for the camera
    # model when available) with its look table and hue/sat map.
    parts.append(_section(
        "Color Management", InputProfile="(cameraICC)", ToneCurve=False,
        ApplyLookTable=True, ApplyBaselineExposureOffset=True, ApplyHueSatMap=True,
        DCPIlluminant=0, WorkingProfile="Rec2020",
        OutputProfile="RTv4_sRGB", OutputProfileIntent="Relative", OutputBPC=True,
    ))

    # Lens: lensfun auto-detection (distortion + vignetting); lateral CA is
    # removed on raw data, which is more accurate than profile CA.
    if cfg.lens_correction:
        parts.append(_section("LensProfile", LcMode="lfauto", UseDistortion=True,
                              UseVignette=True, UseCA=False))
        raw_ca = True
    else:
        raw_ca = False
    parts.append(_section("RAW", CA=raw_ca, CAAvoidColourshift=True, CAAutoIterations=2))

    tier = noise_tier(iso)
    demosaic = "lmmse" if tier == "very_high" else "amaze"
    parts.append(_section("RAW Bayer", Method=demosaic))

    if cfg.noise_reduction == "auto" and tier != "low":
        luma, detail, median = {"medium": (10, 60, False), "high": (25, 60, False),
                                "very_high": (45, 50, True)}[tier]
        parts.append(_section(
            "Directional Pyramid Denoising", Enabled=True, Enhance=False, Median=median,
            Luma=luma, Ldetail=detail, Chroma=0, Method="Lab", LMethod="SLI",
            CMethod="AUT", C2Method="AUTO", SMethod="shal", MedMethod="55",
            RGBMethod="soft", MethodMed="Lpab" if median else "none", AutoGain=True,
            Gamma=1.7, Passes=1, LCurve="0;", CCCurve="0;",
        ))

    if cfg.sharpening:
        # Capture sharpening with automatic radius and contrast threshold.
        parts.append(_section("PostDemosaicSharpening", Enabled=True, AutoContrast=True,
                              AutoRadius=True, DeconvIterCheck=True, DeconvIterations=20))

    parts.append(_section("Resize", Enabled=False))
    return "\n".join(parts)


def neutral_profile(cfg: EngineConfig, iso: int | None) -> str:
    """Scene-faithful render used as input to learned enhancement.

    Identical to `raw_profile` for sensor-level work (white balance, demosaic,
    lens/CA correction, ISO-scaled noise reduction, capture sharpening), but with
    no tone matching and no shadows/highlights, so the learned model is the only
    tone/colour stage (no repeated tone mapping) and NR/sharpening happen once."""
    return raw_profile(replace(cfg, exposure="none", shadows_highlights=False), iso)


def jpeg_profile() -> str:
    """Out-of-camera JPEGs are already developed: only convert to sRGB."""
    return HEADER + "\n" + OUTPUT_SRGB


# --------------------------------------------------------------------------
# RawTherapee engine
# --------------------------------------------------------------------------

class RawTherapeeEngine:
    name = "rawtherapee"

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self._version: str | None = None

    def version(self) -> str:
        if self._version is None:
            try:
                proc = subprocess.run([self.cfg.rawtherapee_cli, "-v"], capture_output=True,
                                      text=True, timeout=60)
            except FileNotFoundError as e:
                raise EngineError(f"rawtherapee-cli not found at {self.cfg.rawtherapee_cli!r}") from e
            text = (proc.stdout or proc.stderr).strip()
            m = re.search(r"version\s+([\w.\-]+)", text)
            self._version = f"RawTherapee {m.group(1)}" if m else "RawTherapee (unknown version)"
        return self._version

    def command(self, source: Path, target: Path, profiles: list[Path], jpeg_quality: int,
                tiff16: bool = False) -> list[str]:
        fmt = ["-t", "-b16"] if tiff16 else [f"-j{jpeg_quality}", "-js3"]
        cmd = [self.cfg.rawtherapee_cli, "-q", "-o", str(target), *fmt, "-Y"]
        for p in profiles:
            cmd += ["-p", str(p)]
        cmd += ["-c", str(source)]
        return cmd

    def develop(self, source: Path, target: Path, md: Metadata | None, kind: str,
                jpeg_quality: int) -> None:
        iso = md.iso if md else None
        text = raw_profile(self.cfg, iso) if kind == "raw" else jpeg_profile()
        self._run(source, target, text, kind, jpeg_quality, tiff16=False)

    def develop_neutral_tiff(self, source: Path, target: Path, md: Metadata | None) -> None:
        """16-bit sRGB TIFF of a RAW for learned enhancement (see neutral_profile)."""
        self._run(source, target, neutral_profile(self.cfg, md.iso if md else None), "raw", 95, tiff16=True)

    def _run(self, source: Path, target: Path, text: str, kind: str, jpeg_quality: int,
             tiff16: bool) -> None:
        with tempfile.TemporaryDirectory(prefix="autophoto-pp3-") as tmp:
            prof = Path(tmp) / "auto.pp3"
            prof.write_text(text)
            profiles = [prof, *(self.cfg.extra_profiles if kind == "raw" else [])]
            cmd = self.command(source, target, profiles, jpeg_quality, tiff16=tiff16)
            log.debug("running %s", cmd)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, start_new_session=True)
            try:
                output, _ = proc.communicate(timeout=self.cfg.timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                raise EngineError(f"RawTherapee timed out after {self.cfg.timeout_seconds}s") from None
        tail = " | ".join(line for line in output.strip().splitlines()[-5:] if line)
        if proc.returncode != 0:
            raise EngineError(f"RawTherapee exited {proc.returncode}: {tail}")
        if not target.exists() or target.stat().st_size == 0:
            raise EngineError(f"RawTherapee produced no output: {tail}")
