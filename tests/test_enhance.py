"""Phase 3: learned enhancement, safeguards, fallbacks, profiles, semantic selection."""

from __future__ import annotations

import io
import json
import pickle
import shutil
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from autophoto.config import ConfigError, SemanticConfig, config_from_dict
from autophoto.engine import EngineError
from autophoto.enhance.profiles import Profile, ProfileError, resolve_profiles
from autophoto.enhance.safeguards import Safeguards, check, image_stats, shrink
from autophoto.metadata import clean_text
from autophoto.scanner import TMP_PREFIX

from .conftest import EXIFTOOL, MODELS_CACHE, SAMPLE_ARW_DIR, FakeEngine, make_jpeg, needs_exiftool, sharp_scene

torch = pytest.importorskip("torch")

MODEL_FILES = [MODELS_CACHE / "lut3d_fivek_srgb_LUTs.pth", MODELS_CACHE / "lut3d_fivek_srgb_classifier.pth"]


def models_ready() -> bool:
    from autophoto.enhance.models import MODELS, ensure_files
    try:
        ensure_files(MODELS["lut3d_fivek_srgb"], MODELS_CACHE, download=True)
        return True
    except Exception:
        return False


needs_models = pytest.mark.skipif(not models_ready(), reason="3D-LUT weights not available")


class FakeNeutralEngine(FakeEngine):
    """Also renders the 16-bit 'neutral' TIFF the enhancer consumes."""

    def __init__(self, fail_neutral: bool = False, **kw):
        super().__init__(**kw)
        self.neutral_calls: list[Path] = []
        self.fail_neutral = fail_neutral

    def develop_neutral_tiff(self, source, target, md):
        self.neutral_calls.append(source)
        if self.fail_neutral:
            raise EngineError("neutral render exploded")
        with Image.open(source) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), np.uint16) * 257
        cv2.imwrite(str(target), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def enh_cfg(**kw):
    return {"enabled": True, "models_dir": str(MODELS_CACHE), "download_models": False, "device": "cpu", **kw}


# -- model ----------------------------------------------------------------------

def test_lut_layout_identity():
    from autophoto.enhance.lut3d import DIM, apply_lut
    g = np.linspace(0, 1, DIM, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    img = np.random.default_rng(0).random((40, 50, 3), dtype=np.float32)
    assert np.abs(apply_lut(np.stack([r, gg, b]), img) - img).max() < 1e-5
    swapped = apply_lut(np.stack([b, gg, r]), img)   # wrong axis order must not be identity
    assert np.abs(swapped - img).max() > 0.1


def test_restricted_unpickler_refuses_code():
    from autophoto.enhance.safeload import _Unpickler

    class Evil:
        def __reduce__(self):
            return (subprocess.call, (["true"],))
    with pytest.raises(pickle.UnpicklingError):
        _Unpickler(io.BytesIO(pickle.dumps(Evil()))).load()


@needs_models
def test_pinned_weights_load_and_predict():
    from autophoto.enhance.lut3d import AdaptiveLUT
    m = AdaptiveLUT(*MODEL_FILES)
    lut, w = m.predict(np.full((480, 720, 3), 0.4, np.float32))
    assert lut.shape == (3, 33, 33, 33) and w.shape == (3,) and np.isfinite(lut).all()


@needs_models
def test_predict_from_worker_thread():
    """Grad mode is thread-local: a model loaded in one thread must work in others."""
    from autophoto.enhance.lut3d import AdaptiveLUT, apply_lut
    m = AdaptiveLUT(*MODEL_FILES)
    errors = []

    def work():
        try:
            lut, _ = m.predict(np.full((480, 720, 3), 0.4, np.float32))
            apply_lut(lut, np.full((64, 64, 3), 0.5, np.float32))
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert errors == []


# -- profiles / blending -------------------------------------------------------------

def test_profiles_resolve_and_validate():
    p = resolve_profiles({"mine": {"strength": 0.3, "shadow_protect": 1}, "natural": {"strength": 0.8}})
    assert p["mine"].strength == 0.3 and p["natural"].shadow_protect == 1.0 and p["natural"].strength == 0.8
    assert p["baseline"].baseline
    with pytest.raises(ProfileError):
        resolve_profiles({"x": {"curve": [0, 1]}})          # no arbitrary parameters
    with pytest.raises(ProfileError):
        resolve_profiles({"x": {"strength": 2}})


def test_config_validation(tmp_path):
    base = {"sources": [str(tmp_path)], "output_root": str(tmp_path / "o"), "state_dir": str(tmp_path / "s")}
    cfg = config_from_dict(base)
    assert cfg.enhancement.enabled and cfg.enhancement.profile == "natural" and not cfg.enhancement.semantic.enabled
    for bad in ({"profile": "vivid"}, {"model": "gpt"}, {"device": "cuda"}, {"bogus": 1},
                {"safeguards": {"nope": 1}}, {"semantic": {"endpoint": "x"}}):
        with pytest.raises(ConfigError):
            config_from_dict({**base, "enhancement": bad})


def test_blend_strength_and_shadow_protection():
    from autophoto.enhance.core import blend
    inp = np.linspace(0, 1, 300, dtype=np.float32).reshape(10, 10, 3)
    out = np.clip(inp ** 2, 0, 1)
    assert np.allclose(blend(inp, out.copy(), Profile("z", 0.0)), inp)
    half = blend(inp, out.copy(), Profile("h", 0.5))
    assert np.allclose(half, (inp + out) / 2, atol=1e-6)
    prot = blend(inp, out.copy(), Profile("n", 1.0, shadow_protect=1.0))
    dark = inp.mean(axis=2) < 0.03
    assert np.allclose(prot[dark], inp[dark], atol=1e-6)      # darkest tones untouched
    bright = inp.mean(axis=2) > 0.3
    assert np.allclose(prot[bright], out[bright], atol=1e-6)


# -- safeguards -----------------------------------------------------------------

@pytest.fixture(scope="module")
def scene():
    return shrink(sharp_scene((1500, 1000), seed=7).astype(np.float32) / 255)


def test_plain_tone_curve_passes(scene):
    sg = Safeguards()
    out = np.clip(scene, 0, 1) ** 0.8                         # brighter, global, pointwise
    assert check(image_stats(scene), image_stats(out), sg) == []


def test_crushed_shadows_and_clipping_detected(scene):
    sg = Safeguards()
    crushed = np.clip((scene - 0.3) * 1.5, 0, 1)
    v = check(image_stats(scene), image_stats(crushed), sg)
    assert any("shadows crushed" in x for x in v)
    blown = np.clip(scene * 2.0, 0, 1)
    assert any("highlights clipped" in x for x in check(image_stats(scene), image_stats(blown), sg))


def test_oversaturation_detected(scene):
    gray = scene.mean(axis=2, keepdims=True)
    vivid = np.clip(gray + 3.0 * (scene - gray), 0, 1)
    assert any("saturat" in x for x in check(image_stats(scene), image_stats(vivid), Safeguards()))


def test_sharpening_noise_and_halo_detected(scene):
    sg = Safeguards()
    soft = cv2.GaussianBlur(scene, (0, 0), 1.5)
    sharpened = np.clip(soft + 3.0 * (soft - cv2.GaussianBlur(soft, (0, 0), 2)), 0, 1)
    assert any("over-sharpened" in x for x in check(image_stats(soft), image_stats(sharpened), sg))
    smoothed = cv2.GaussianBlur(scene, (0, 0), 3)
    assert any("over-smoothed" in x for x in check(image_stats(scene), image_stats(smoothed), sg))
    noisy = np.clip(soft + np.random.default_rng(0).normal(0, 0.05, soft.shape), 0, 1).astype(np.float32)
    assert any("noise" in x for x in check(image_stats(soft), image_stats(noisy), sg))


def test_skin_hue_shift_detected(scene):
    img = scene.copy()
    img[300:700, 600:900] = (0.78, 0.55, 0.42)                # skin-like patch
    faces = [{"box": [0.35, 0.25, 0.65, 0.75]}]
    green = img.copy()
    green[300:700, 600:900] = (0.55, 0.70, 0.42)
    si, so = image_stats(img, faces), image_stats(green, faces)
    assert 15 <= si["skin"]["hue"] <= 75
    assert any("skin" in x for x in check(si, so, Safeguards()))


# -- pipeline integration ---------------------------------------------------------

def creator_tool(path) -> str:
    return subprocess.run([EXIFTOOL, "-s3", "-XMP-xmp:CreatorTool", str(path)], capture_output=True,
                          text=True).stdout.strip()


def job(proc, key):
    con = sqlite3.connect(proc.cfg.db_path)
    con.row_factory = sqlite3.Row
    j = con.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
    e = con.execute("SELECT * FROM enhancements WHERE key=?", (key,)).fetchone()
    return j, e


@needs_exiftool
@needs_models
def test_raw_is_enhanced_and_recorded(env):
    make_jpeg(env.src / "DSC1000.ARW", size=(1200, 800))
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg())
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1
    assert engine.neutral_calls and engine.calls == []          # traditional development not needed
    out = env.edited / "DSC1000.jpg"
    label = "rawtherapee+lut3d_fivek_srgb@1:natural"
    assert creator_tool(out).endswith(label)
    key = next(iter(proc.photos))
    j, e = job(proc, key)
    assert j["pipeline"] == label and e["fallback"] is None
    data = json.loads(e["data"])
    assert data["profile"] == "natural" and len(data["lut_weights"]) == 3
    with Image.open(out) as im:
        assert im.size == (1200, 800) and im.info.get("icc_profile")
    assert not list(env.out.rglob(TMP_PREFIX + "*"))


@needs_exiftool
@needs_models
def test_enhancement_failure_falls_back_to_baseline(env):
    make_jpeg(env.src / "DSC1001.ARW", size=(1200, 800))
    engine = FakeNeutralEngine(fail_neutral=True)
    proc = env.make(engine=engine, enhancement=enh_cfg())
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and stats.failed == 0            # never fails the photograph
    assert [p.name for p in engine.calls] == ["DSC1001.ARW"]
    j, e = job(proc, next(iter(proc.photos)))
    assert j["pipeline"] == "rawtherapee" and "neutral render exploded" in e["fallback"]
    assert creator_tool(env.edited / "DSC1001.jpg").endswith("/ rawtherapee")


@needs_exiftool
@needs_models
def test_safeguard_violation_falls_back(env, monkeypatch):
    import autophoto.enhance.core as core
    make_jpeg(env.src / "DSC1002.ARW", size=(1200, 800))
    monkeypatch.setattr(core, "check", lambda *a: ["shadows crushed (+50 % of pixels)"])
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg())
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and len(engine.calls) == 1
    _, e = job(proc, next(iter(proc.photos)))
    assert "safeguard: shadows crushed" in e["fallback"]


@needs_exiftool
def test_missing_model_falls_back(env):
    make_jpeg(env.src / "DSC1003.ARW", size=(800, 600))
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg(models_dir=str(env.tmp / "empty")))
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and len(engine.calls) == 1 and engine.neutral_calls == []
    _, e = job(proc, next(iter(proc.photos)))
    assert "unavailable" in e["fallback"]


@needs_exiftool
@needs_models
def test_camera_jpeg_is_not_enhanced(env):
    make_jpeg(env.src / "phone.jpg", size=(800, 600))
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg())
    proc.drain(wait_unsettled=False, max_wait=0)
    assert engine.neutral_calls == [] and len(engine.calls) == 1


@needs_exiftool
@needs_models
def test_enhancement_disabled_is_phase2_behaviour(env):
    make_jpeg(env.src / "DSC1004.ARW", size=(800, 600))
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg(enabled=False))
    proc.drain(wait_unsettled=False, max_wait=0)
    assert proc.enhancer is None and engine.neutral_calls == [] and len(engine.calls) == 1


@needs_exiftool
@needs_models
def test_new_model_or_profile_does_not_reprocess_automatically(env):
    from autophoto.cli import outdated_keys, recorded_pipeline
    from autophoto.identity import choose_sources
    make_jpeg(env.src / "DSC1005.ARW", size=(800, 600))
    proc = env.make(engine=FakeNeutralEngine(), enhancement=enh_cfg(enabled=False))
    proc.drain(wait_unsettled=False, max_wait=0)                 # developed by the baseline
    engine = FakeNeutralEngine()
    proc2 = env.make(engine=engine, enhancement=enh_cfg())
    _, stats = proc2.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 0 and engine.neutral_calls == []   # nothing happens by itself
    chosen, _ = choose_sources(proc2.scanner.scan().photos)
    keys = outdated_keys(proc2, proc2.journal, chosen)
    assert keys == set(proc2.photos)
    _, stats = proc2.drain(force_keys=keys, wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and engine.neutral_calls
    assert outdated_keys(proc2, proc2.journal, chosen) == set()
    assert recorded_pipeline("autophoto 0.1.0 / RawTherapee 5.13") == "rawtherapee"
    assert recorded_pipeline("autophoto 0.3 / RawTherapee 5.13 / rawtherapee+x@1:deep") == "rawtherapee+x@1:deep"


@needs_exiftool
@needs_models
def test_profile_override_baseline(env):
    make_jpeg(env.src / "DSC1006.ARW", size=(800, 600))
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg())
    proc.drain(wait_unsettled=False, max_wait=0)
    key = next(iter(proc.photos))
    proc.profile_overrides = {key: "baseline"}
    proc.drain(force_keys={key}, wait_unsettled=False, max_wait=0)
    j, e = job(proc, key)
    assert j["pipeline"] == "rawtherapee" and "traditional development" in e["fallback"]
    assert len(list(env.edited.glob("*.jpg"))) == 1              # replaced in place


# -- semantic -------------------------------------------------------------------

class FakeOllama(BaseHTTPRequestHandler):
    reply: dict = {}
    requests: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        data = json.dumps({"message": {"content": json.dumps(FakeOllama.reply)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def ollama():
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeOllama.requests = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


ANSWER = {"scene": "night_sky", "lighting": "night", "primary_subject": "stars", "intentional_bokeh": False,
          "intentional_dark_mood": True, "preserve_skin_tones": False, "recommended_profile": "subtle",
          "caption": "Stars over trees\n-o /tmp/evil"}


def test_semantic_constrained_and_validated(ollama):
    from autophoto.enhance.semantic import SemanticAnalyzer
    sa = SemanticAnalyzer(SemanticConfig(enabled=True, ollama_url=ollama))
    FakeOllama.reply = ANSWER
    img = np.full((300, 400, 3), 0.2, np.float32)
    ctx = sa.analyze(img, None, ["baseline", "natural", "subtle"])
    assert ctx["recommended_profile"] == "subtle"
    req = FakeOllama.requests[-1]
    assert req["format"]["properties"]["recommended_profile"]["enum"] == ["baseline", "natural", "subtle"]
    assert req["options"]["temperature"] == 0 and req["messages"][0]["images"]
    FakeOllama.reply = {**ANSWER, "recommended_profile": "tone_curve_0.7"}
    assert sa.analyze(img, None, ["natural"]) is None            # off-list answer ignored
    assert clean_text(ANSWER["caption"]) == "Stars over trees -o /tmp/evil"   # stays one tag value


def test_semantic_unreachable_returns_none_quickly():
    import time

    from autophoto.enhance.semantic import SemanticAnalyzer
    sa = SemanticAnalyzer(SemanticConfig(enabled=True, ollama_url="http://127.0.0.1:9", timeout_seconds=5))
    t = time.time()
    assert sa.analyze(np.zeros((50, 50, 3), np.float32), None, ["natural"]) is None
    assert time.time() - t < 5
    assert sa.analyze(np.zeros((50, 50, 3), np.float32), None, ["natural"]) is None   # backed off


@needs_exiftool
@needs_models
def test_semantic_profile_and_caption_in_output(env, ollama):
    make_jpeg(env.src / "DSC1007.ARW", size=(800, 600))
    FakeOllama.reply = ANSWER
    proc = env.make(engine=FakeNeutralEngine(),
                    enhancement=enh_cfg(semantic={"enabled": True, "ollama_url": ollama}))
    proc.drain(wait_unsettled=False, max_wait=0)
    out = env.edited / "DSC1007.jpg"
    assert creator_tool(out).endswith(":natural")        # default: captions only, look unchanged
    meta = json.loads(subprocess.run([EXIFTOOL, "-j", "-XMP-dc:Description", "-XMP-dc:Subject", str(out)],
                                     capture_output=True, text=True).stdout)[0]
    assert meta["Description"] == "Stars over trees -o /tmp/evil"
    assert set(meta["Subject"]) == {"night_sky", "night"}
    assert not Path("/tmp/evil").exists()


def test_default_semantic_model_is_inkling():
    assert SemanticConfig().model.startswith("inkling-2-mini") and not SemanticConfig().select_profile


@needs_exiftool
@needs_models
def test_semantic_baseline_choice_uses_traditional(env, ollama):
    make_jpeg(env.src / "DSC1008.ARW", size=(800, 600))
    FakeOllama.reply = {**ANSWER, "recommended_profile": "baseline"}
    engine = FakeNeutralEngine()
    proc = env.make(engine=engine, enhancement=enh_cfg(semantic={"enabled": True, "ollama_url": ollama,
                                                                 "select_profile": True}))
    proc.drain(wait_unsettled=False, max_wait=0)
    assert len(engine.calls) == 1
    j, _ = job(proc, next(iter(proc.photos)))
    assert j["pipeline"] == "rawtherapee"


# -- real RawTherapee ------------------------------------------------------------

REAL = SAMPLE_ARW_DIR / "_DSC8250.ARW"


@needs_exiftool
@needs_models
@pytest.mark.skipif(not REAL.exists() or not shutil.which("exiftool"), reason="sample ARW not available")
def test_real_arw_enhanced(env):
    from autophoto.engine import RawTherapeeEngine
    shutil.copy2(REAL, env.src / REAL.name)
    proc = env.make(enhancement=enh_cfg(device="auto"))
    proc.engine = RawTherapeeEngine(proc.cfg.engine)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1
    out = env.edited / "_DSC8250.jpg"
    assert creator_tool(out).endswith("rawtherapee+lut3d_fivek_srgb@1:natural")
    with Image.open(out) as im:
        assert im.size[0] * im.size[1] > 23e6 and im.info.get("icc_profile")
    q = subprocess.run([EXIFTOOL, "-s3", "-JPEGQualityEstimate", "-DateTimeOriginal", "-Model", str(out)],
                       capture_output=True, text=True).stdout.split("\n")
    assert q[0] == "95" and q[1] and "6400" in q[2]
