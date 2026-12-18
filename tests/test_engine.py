"""RawTherapee engine: profile generation and real end-to-end development."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from PIL import Image

from autophoto.config import EngineConfig
from autophoto.engine import RawTherapeeEngine, noise_tier, raw_profile

from .conftest import (
    EXIFTOOL,
    SAMPLE_ARW_DIR,
    make_jpeg,
    needs_exiftool,
    needs_rt,
    outputs,
)


def sample_arws():
    return sorted(SAMPLE_ARW_DIR.glob("*.ARW")) if SAMPLE_ARW_DIR.is_dir() else []


def exif(path, *tags):
    out = subprocess.run([EXIFTOOL, "-n", "-s", "-s", "-s", *[f"-{t}" for t in tags], str(path)],
                         capture_output=True, text=True).stdout
    return out.strip().splitlines()


needs_arw = pytest.mark.skipif(not sample_arws(), reason="no sample ARW files available")


# -- profile generation (no tools needed) -----------------------------------------

@pytest.mark.parametrize("iso,tier", [(None, "low"), (100, "low"), (800, "medium"),
                                      (6400, "high"), (16000, "very_high")])
def test_noise_tiers(iso, tier):
    assert noise_tier(iso) == tier


def test_profile_contents():
    low = raw_profile(EngineConfig(), 100)
    high = raw_profile(EngineConfig(), 16000)
    for section in ["[White Balance]", "[HLRecovery]", "[LensProfile]", "[PostDemosaicSharpening]",
                    "[Shadows & Highlights]", "HistogramMatching=true", "OutputProfile=RTv4_sRGB",
                    "LcMode=lfauto", "Setting=Camera"]:
        assert section in low
    assert "[Directional Pyramid Denoising]" not in low
    assert "[Directional Pyramid Denoising]" in high and "Method=lmmse" in high
    auto = raw_profile(EngineConfig(white_balance="auto", exposure="auto_levels",
                                    lens_correction=False, noise_reduction="off"), 16000)
    assert "Setting=autitcgreen" in auto and "Auto=true" in auto
    assert "LensProfile" not in auto and "Directional Pyramid" not in auto


# -- real RawTherapee ------------------------------------------------------------

pytestmark = [needs_exiftool, needs_rt]


def rt_env(env, **kw):
    return env.make(engine=RawTherapeeEngine(EngineConfig(rawtherapee_cli=shutil.which("rawtherapee-cli")
                                                         or "/Applications/RawTherapee.app/Contents/MacOS/rawtherapee-cli")),
                    **kw)


def test_rt_develops_jpeg_source(env):
    make_jpeg(env.src / "j.jpg", size=(1200, 800), orientation=6)
    proc = rt_env(env)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1, stats.errors
    out = env.edited / "j.jpg"
    with Image.open(out) as im:
        assert im.size == (800, 1200)
    assert exif(out, "Orientation", "DateTimeOriginal") == ["1", "2026:01:02 03:04:05"]


@needs_arw
def test_rt_develops_real_arw(env):
    src = sample_arws()[0]
    shutil.copy2(src, env.src / src.name)
    proc = rt_env(env)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1, stats.errors
    out = env.edited / (src.stem + ".jpg")
    with Image.open(out) as im:
        im.load()
        w, h = im.size
        assert im.mode == "RGB" and im.format == "JPEG"
        assert im.info.get("icc_profile")
    assert "sRGB" in exif(out, "ProfileDescription")[0]
    assert max(w, h) > 5900  # full resolution (A6400: 6016x4016 after border trim)
    src_tags = exif(src, "DateTimeOriginal", "Model", "LensModel", "ISO", "FNumber")
    assert exif(out, "DateTimeOriginal", "Model", "LensModel", "ISO", "FNumber") == src_tags
    q = subprocess.run([EXIFTOOL, "-s3", "-JPEGQualityEstimate", str(out)],
                       capture_output=True, text=True).stdout.strip()
    assert q == "95"
    assert exif(out, "ColorSpace") == ["1"]


@needs_arw
def test_rt_portrait_arw_is_upright(env):
    portrait = next((p for p in sample_arws() if exif(p, "Orientation") in (["6"], ["8"])), None)
    if portrait is None:
        pytest.skip("no portrait sample")
    shutil.copy2(portrait, env.src / portrait.name)
    rt_env(env).drain(wait_unsettled=False, max_wait=0)
    out = env.edited / (portrait.stem + ".jpg")
    with Image.open(out) as im:
        assert im.size[1] > im.size[0]
    assert exif(out, "Orientation") == ["1"]


@needs_arw
def test_rt_truncated_arw_rejected(env):
    # RawTherapee happily renders a half-copied ARW (exit 0, half-black image);
    # the integrity gate must stop it.
    data = sample_arws()[0].read_bytes()
    (env.src / "half.ARW").write_bytes(data[: len(data) // 2])
    proc = rt_env(env, max_attempts=1)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 0 and stats.failed == 1
    assert "incomplete or corrupt" in proc.journal.jobs("failed")[0].last_error
    assert outputs(env.edited) == []


@needs_arw
def test_rt_raw_plus_jpeg_pair(env):
    # Camera RAW+JPEG mode: the JPEG twin (here: the embedded preview carrying the
    # same EXIF) must be skipped in favour of the RAW.
    src = sample_arws()[0]
    shutil.copy2(src, env.src / src.name)
    twin = env.src / (src.stem + ".JPG")
    twin.write_bytes(subprocess.run([EXIFTOOL, "-b", "-PreviewImage", str(src)],
                                    capture_output=True).stdout)
    subprocess.run([EXIFTOOL, "-q", "-overwrite_original", "-TagsFromFile", str(src),
                    "-DateTimeOriginal", str(twin)], check=True)
    proc = rt_env(env)
    plan, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1
    assert [p.path.name for p, _ in plan.skipped] == [twin.name]
    assert [p.name for p in outputs(env.edited)] == [src.stem + ".jpg"]
