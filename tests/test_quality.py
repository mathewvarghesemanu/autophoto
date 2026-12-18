"""Phase 2: quality metrics, rejection policy, groups and culling integration."""

from __future__ import annotations

import json
import shutil
import sqlite3

import cv2
import numpy as np
import pytest
from PIL import Image

from autophoto.quality import metrics as M
from autophoto.quality.assess import Assessment
from autophoto.quality.policy import (
    GroupConfig,
    decide_groups,
    decide_individual,
    thresholds_for,
)
from autophoto.scanner import TMP_PREFIX

from .conftest import (
    EXIFTOOL,
    FakeEngine,
    make_jpeg,
    needs_exiftool,
    outputs,
    sharp_scene,
)


def gray(rgb):
    return M.resize_long_edge(M.to_gray(rgb), M.DETAIL_EDGE)


def motion(rgb, length=31, angle=30):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, rot, (length, length))
    return cv2.filter2D(rgb, -1, k / k.sum())


@pytest.fixture(scope="module")
def scene():
    return sharp_scene((3000, 2000), seed=3)


# -- metrics ---------------------------------------------------------------------

def test_detail_drops_with_defocus(scene):
    sharp = M.detail_map(gray(scene)).peak()
    blurred = M.detail_map(gray(cv2.GaussianBlur(scene, (0, 0), 4))).peak()
    assert sharp > 20 * blurred


def test_noise_biases_towards_keeping(scene):
    """Noise can inflate measured detail (so blur may be missed and the photo
    kept) but must never make a sharp photo look blurred."""
    rng = np.random.default_rng(0)
    sharp = M.detail_map(gray(scene)).peak()
    noisy_sharp = np.clip(scene + rng.normal(0, 10, scene.shape), 0, 255).astype(np.uint8)
    assert M.detail_map(gray(noisy_sharp)).peak() > 0.5 * sharp
    flat = np.clip(np.full(scene.shape, 90.0) + rng.normal(0, 12, scene.shape), 0, 255).astype(np.uint8)
    assert M.detail_map(gray(flat)).peak() < 0.2 * sharp


def test_peak_survives_bokeh(scene):
    # Sharp subject in the centre, strongly blurred background.
    h, w = scene.shape[:2]
    mask = np.zeros((h, w, 1), np.float32)
    mask[h // 3:2 * h // 3, w // 3:2 * w // 3] = 1
    bokeh = (scene * mask + cv2.GaussianBlur(scene, (0, 0), 8) * (1 - mask)).astype(np.uint8)
    assert M.detail_map(gray(bokeh)).peak() > 0.5 * M.detail_map(gray(scene)).peak()


def test_directional_ratio_detects_motion():
    rng = np.random.default_rng(5)
    scene = np.full((2000, 3000, 3), 120, np.uint8)
    for _ in range(400):  # edges at all orientations, like natural scenes
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.ellipse(scene, (int(rng.integers(0, 3000)), int(rng.integers(0, 2000))),
                    (int(rng.integers(10, 120)), int(rng.integers(10, 120))), float(rng.uniform(0, 180)),
                    0, 360, c, -1, cv2.LINE_AA)
    g_sharp, g_motion = gray(scene), gray(motion(scene))
    r_sharp = M.directional_ratio(g_sharp, M.detail_map(g_sharp))
    r_motion = M.directional_ratio(g_motion, M.detail_map(g_motion))
    assert r_motion < r_sharp


def test_phash_similarity(scene):
    a = M.phash(scene)
    assert M.hamming(a, M.phash(scene)) == 0
    shifted = np.roll(scene, 15, axis=1)
    assert M.hamming(a, M.phash(shifted)) <= 10
    other = sharp_scene((3000, 2000), seed=99)
    assert M.hamming(a, M.phash(other)) > 16


# -- policy (synthetic assessments) -----------------------------------------------

def base(**kw) -> Assessment:
    a = Assessment(ok=True, image_source="raw-half", sha256="x", phash="0" * 16,
                   datetime_original="2026:12:12 20:00:00", exposure_time=1 / 160,
                   focal_length_35=45, detail_peak=0.05, detail_peak_full=0.05,
                   directional_ratio=0.9, raw_clipped=0.0, raw_p9999_ev=1.0, faces=[])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def face(width=0.15, eye=0.03, blink=0.1, frontal=0.95):
    return {"box": [0.4, 0.3, 0.4 + width, 0.5], "score": 0.9, "width_frac": width,
            "frontal": frontal, "blink_left": blink, "blink_right": blink,
            "detail": 0.01, "eye_detail_full": eye}


T = {s: thresholds_for(s) for s in ("conservative", "balanced", "aggressive")}


@pytest.mark.parametrize("s", list(T))
def test_sharp_photo_kept(s):
    assert decide_individual(base(), T[s]).accept


@pytest.mark.parametrize("s", list(T))
def test_hopelessly_blurred_rejected(s):
    d = decide_individual(base(detail_peak=0.0003, detail_peak_full=0.0008), T[s])
    assert not d.accept and d.reasons[0].code == "out_of_focus"


def test_failed_assessment_is_kept():
    assert decide_individual(Assessment(ok=False, error="boom"), T["aggressive"]).accept


def test_missing_face_analysis_vetoes_sharpness_rules():
    d = decide_individual(base(detail_peak=0.0003, detail_peak_full=0.0008, faces=None), T["aggressive"])
    assert d.accept and "face analysis unavailable" in d.protections


def test_missing_full_res_check_vetoes_sharpness_rules():
    d = decide_individual(base(detail_peak=0.0003, detail_peak_full=None), T["aggressive"])
    assert d.accept


def test_long_exposure_protected():
    blurred = dict(detail_peak=0.0003, detail_peak_full=0.0008)
    assert decide_individual(base(exposure_time=1.0, **blurred), T["conservative"]).accept
    assert decide_individual(base(exposure_time=1.0, **blurred), T["balanced"]).accept


def test_sharp_face_protects_soft_frame():
    # Portrait with smooth, blurred surroundings: frame detail low, eyes sharp.
    d = decide_individual(base(detail_peak=0.0008, detail_peak_full=0.001, faces=[face(eye=0.03)]),
                          T["aggressive"])
    assert d.accept and any("sharp face" in p for p in d.protections)


def test_camera_shake_needs_slow_shutter():
    shaky = dict(detail_peak=0.0025, detail_peak_full=0.003, directional_ratio=0.1)
    assert not decide_individual(base(exposure_time=1 / 15, **shaky), T["balanced"]).accept
    # Same image at 1/500 s: not plausibly shake -> kept.
    assert decide_individual(base(exposure_time=1 / 500, **shaky), T["balanced"]).accept


def test_missed_focus_only_balanced_and_up():
    a = base(detail_peak=0.05, faces=[face(width=0.2, eye=0.0008)])
    assert decide_individual(a, T["conservative"]).accept
    d = decide_individual(a, T["balanced"])
    assert not d.accept and d.reasons[0].code == "missed_focus"


def test_eyes_closed_only_aggressive():
    a = base(faces=[face(blink=0.7)])
    d = decide_individual(a, T["conservative"])
    assert d.accept and any("eyes closed" in n for n in d.notes)
    assert decide_individual(a, T["balanced"]).accept
    assert decide_individual(a, T["aggressive"]).reasons[0].code == "eyes_closed"
    # A profile face's blink score is unreliable and ignored.
    assert decide_individual(base(faces=[face(blink=0.9, frontal=0.1)]), T["aggressive"]).accept


def test_black_frame_vs_star_field():
    assert decide_individual(base(raw_p9999_ev=11.5), T["conservative"]).reasons[0].code == "black_frame"
    # Night sky: brightest points (stars) 6 stops under clipping -> intentional, kept.
    assert decide_individual(base(raw_p9999_ev=6.1, detail_peak=0.12), T["aggressive"]).accept


def test_dark_frame_judged_no_stricter_than_conservative():
    soft = dict(detail_peak=0.0015, detail_peak_full=0.0035)
    assert not decide_individual(base(**soft), T["aggressive"]).accept
    d = decide_individual(base(rendered_p999=0.25, **soft), T["aggressive"])
    assert d.accept and any("dark frame" in n for n in d.notes)


def test_noisy_eye_is_unknown_not_soft():
    rng = np.random.default_rng(2)
    eye = sharp_scene((160, 90), seed=4).mean(axis=2) / 255
    assert M.subtile_peak(eye.astype(np.float32), min_snr=0.25) is not None
    noisy = np.clip(cv2.GaussianBlur(eye, (0, 0), 3) + rng.normal(0, 0.08, eye.shape), 0, 1)
    assert M.subtile_peak(noisy.astype(np.float32), min_snr=0.25) is None


def test_blown_out():
    assert not decide_individual(base(raw_clipped=0.9), T["conservative"]).accept
    assert decide_individual(base(raw_clipped=0.5), T["conservative"]).accept  # high-key style


def test_threshold_overrides_from_config():
    t = thresholds_for("conservative", {"conservative": {"blur_peak_max": 0.1, "blur_full_max": 0.1}})
    assert not decide_individual(base(), t).accept
    with pytest.raises(ValueError):
        thresholds_for("conservative", {"conservative": {"nope": 1}})


# -- groups -------------------------------------------------------------------------

def burst(n=3, scores=(0.05, 0.01, 0.002), gap=1):
    items = {}
    for i in range(n):
        items[f"k{i}"] = base(sha256=f"s{i}", datetime_original=f"2026:12:12 20:00:0{i * gap}",
                              detail_peak=scores[i], detail_peak_full=scores[i], phash=f"{i:016x}",
                              camera="SONY ILCE-6400")
    return items


def run_groups(items, t, **gc):
    dec = {k: decide_individual(a, t) for k, a in items.items()}
    decide_groups(items, dec, t, GroupConfig(**gc), set(), {k: k for k in items})
    return dec


def test_burst_ranked_but_not_rejected_by_default():
    dec = run_groups(burst(), T["conservative"])
    assert all(d.accept for d in dec.values())
    assert [dec[k].group["rank"] for k in ("k0", "k1", "k2")] == [1, 2, 3]
    assert dec["k1"].group["kind"] == "burst"


def test_burst_rejection_when_enabled_keeps_best():
    dec = run_groups(burst(), T["conservative"], reject_near_duplicates=True)
    assert dec["k0"].accept and not dec["k1"].accept and not dec["k2"].accept
    assert dec["k2"].reasons[0].code == "burst_not_best"


def test_burst_margin_keeps_near_equal_frames():
    dec = run_groups(burst(scores=(0.05, 0.045, 0.04)), T["conservative"], reject_near_duplicates=True)
    assert all(d.accept for d in dec.values())


def test_burst_prefers_open_eyes():
    items = burst(scores=(0.03, 0.03, 0.03))
    items["k0"].faces = [face(blink=0.8)]
    items["k1"].faces = [face(blink=0.05)]
    items["k2"].faces = [face(blink=0.8)]
    dec = run_groups(items, T["conservative"], reject_near_duplicates=True)
    assert dec["k1"].accept and dec["k1"].group["rank"] == 1


def test_similar_but_unrelated_scenes_not_grouped():
    items = burst(gap=1, scores=(0.05, 0.03, 0.01))
    items["k2"].datetime_original = "2026:12:12 23:00:00"  # hours later, same look
    dec = run_groups(items, T["aggressive"], reject_near_duplicates=True)
    assert dec["k2"].group is None and dec["k2"].accept


def test_exact_duplicate_rejected():
    items = burst(scores=(0.05, 0.05, 0.05))
    items["k1"].sha256 = items["k0"].sha256
    dec = run_groups(items, T["conservative"])
    assert dec["k0"].accept and not dec["k1"].accept
    assert dec["k1"].reasons[0].code == "exact_duplicate"


# -- pipeline integration -------------------------------------------------------------



def blurred_jpeg(path, **kw):
    make_jpeg(path, size=(1500, 1000), **kw)
    with Image.open(path) as im:
        exif = im.info.get("exif")
        arr = cv2.GaussianBlur(np.asarray(im), (0, 0), 12)
    Image.fromarray(arr).save(path, "JPEG", quality=92, exif=exif)
    return path


@needs_exiftool
def test_rejected_original_copied_with_sidecar(env):
    src = blurred_jpeg(env.src / "day" / "BLUR1.JPG")
    make_jpeg(env.src / "day" / "SHARP1.JPG", size=(1500, 1000), dto="2026:01:02 03:05:00")
    engine = FakeEngine()
    proc = env.make(engine=engine)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.rejected == 1 and stats.processed == 1
    rej = env.rejected / "day" / "BLUR1.JPG"
    assert rej.read_bytes() == src.read_bytes()          # original format, untouched bytes
    side = rej.with_name("BLUR1.JPG.xmp").read_text()
    assert "autophoto:v1:exif:blur1|" in side and 'xmp:Rating="-1"' in side and "out_of_focus" in side
    assert [p.name for p in engine.calls] == ["SHARP1.JPG"]  # rejected photo never developed
    assert not (env.edited / "day" / "BLUR1.jpg").exists()
    con = sqlite3.connect(proc.cfg.db_path)
    (outcome,) = con.execute("SELECT outcome FROM jobs WHERE output_path=?", (str(rej),)).fetchone()
    assert outcome == "rejected"
    (dec,) = con.execute("SELECT decision FROM assessments WHERE key LIKE 'exif:blur1|%'").fetchone()
    assert json.loads(dec)["reasons"][0]["code"] == "out_of_focus"
    assert not list(env.out.rglob(TMP_PREFIX + "*"))


@needs_exiftool
def test_rejected_photo_not_reprocessed_and_index_rebuilds(env):
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make()
    proc.drain(wait_unsettled=False, max_wait=0)
    proc.journal.close()
    for f in proc.cfg.state_dir.glob("journal.sqlite3*"):
        f.unlink()
    engine = FakeEngine()
    proc2 = env.make(engine=engine)
    _, stats = proc2.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == stats.rejected == 0 and engine.calls == []
    # Even without the sidecar, the original's own EXIF identifies it.
    (env.rejected / "B.JPG.xmp").unlink()
    proc2.journal.close()
    for f in proc.cfg.state_dir.glob("journal.sqlite3*"):
        f.unlink()
    _, stats = env.make(engine=engine).drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == stats.rejected == 0


@needs_exiftool
def test_exact_duplicate_under_other_name(env):
    a = make_jpeg(env.src / "A.JPG", size=(1500, 1000))
    shutil.copy2(a, env.src / "A copy.JPG")  # same bytes, different stem -> different key
    proc = env.make()
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and stats.rejected == 1
    side = next(env.rejected.glob("*.xmp")).read_text()
    assert "exact_duplicate" in side


@needs_exiftool
def test_face_model_failure_keeps_photos(env, monkeypatch):
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make()
    monkeypatch.setattr(proc.culler, "faces", lambda: None)
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.rejected == 0 and stats.processed == 1


@needs_exiftool
def test_assessment_crash_keeps_photo(env, monkeypatch):
    from autophoto import culling
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make()
    monkeypatch.setattr(culling, "assess", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and stats.rejected == 0


@needs_exiftool
def test_reprocess_keep_overrides_rejection(env):
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make()
    proc.drain(wait_unsettled=False, max_wait=0)
    key = next(iter(proc.photos))
    proc2 = env.make()
    proc2.keep_overrides = {key: "keep"}
    _, stats = proc2.drain(force_keys={key}, wait_unsettled=False, max_wait=0)
    assert stats.processed == 1
    assert (env.edited / "B.jpg").exists()
    assert not (env.rejected / "B.JPG").exists() and not (env.rejected / "B.JPG.xmp").exists()


@needs_exiftool
def test_corrupt_copy_is_not_marked_processed(env, monkeypatch):
    from autophoto import pipeline
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make(max_attempts=1)
    real = pipeline.sha256_file
    monkeypatch.setattr(pipeline, "sha256_file", lambda p: "bad" if TMP_PREFIX in p.name else real(p))
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.rejected == 0 and proc.journal.counts() == {"failed": 1}
    assert outputs(env.rejected) == []


@needs_exiftool
def test_culling_disabled(env):
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make(quality={"enabled": False})
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.processed == 1 and proc.culler is None


@needs_exiftool
def test_strictness_from_config(env):
    make_jpeg(env.src / "S.JPG", size=(1500, 1000))
    proc = env.make(quality={"thresholds": {"conservative": {"blur_peak_max": 1.0, "blur_full_max": 1.0}},
                             "models_dir": str(env.tmp / "m"), "face_analysis": False})
    # face_analysis off -> sharpness rules are vetoed even with absurd thresholds.
    _, stats = proc.drain(wait_unsettled=False, max_wait=0)
    assert stats.rejected == 0


@needs_exiftool
def test_dry_run_reports_rejections(env, capsys):
    from autophoto.cli import _dry_run
    blurred_jpeg(env.src / "B.JPG")
    proc = env.make()
    _dry_run(proc)
    out = capsys.readouterr().out
    assert "would REJECT" in out and "out_of_focus" in out
    assert outputs(env.out) == []


@needs_exiftool
def test_harness_evaluate(env):
    from autophoto.config import QualityConfig
    from autophoto.quality.harness import assess_paths, evaluate, read_labels

    from .conftest import MODELS_CACHE
    good = make_jpeg(env.src / "good.jpg", size=(1500, 1000))
    bad = blurred_jpeg(env.src / "bad.jpg", dto="2026:01:02 04:00:00")
    labels = env.tmp / "labels.csv"
    labels.write_text(f"path,expected,category,note\n{good},keep,sharp,\n{bad},reject,blurred,\n"
                      f"{good},reject,mislabelled,deliberately wrong\n")
    q = QualityConfig(models_dir=MODELS_CACHE)
    labs = read_labels(labels)
    rep = evaluate(labs, assess_paths([good, bad], q, EXIFTOOL), q, "conservative")
    assert rep.total == 3 and rep.expected_keep == 1 and rep.expected_reject == 2
    assert rep.false_rejection_rate == 0.0 and rep.false_acceptance_rate == 0.5
    assert "FALSE ACCEPT" in rep.render()
