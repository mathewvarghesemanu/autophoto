"""Learned enhancement stage: neutral RAW render -> image-adaptive 3D LUT -> JPEG.

Flow per photograph (RAW only):
  1. RawTherapee renders a 16-bit sRGB TIFF with all sensor-level processing
     (WB, demosaic, lens/CA, ISO-scaled NR, capture sharpening) but no tone
     matching or shadows/highlights (`engine.neutral_profile`).
  2. Optional semantic analysis picks one of the validated profiles.
  3. The 3D-LUT CNN predicts an image-adaptive LUT from a 480 px thumbnail; the
     LUT is applied pointwise to the full-resolution render.
  4. Safeguards compare output with the neutral render; any violation, or any
     error at all, raises EnhanceError and the caller falls back to the
     traditional development. Enhancement can never reject a photograph.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from ..config import EnhancementConfig
from ..metadata import Metadata
from ..scanner import TMP_PREFIX
from .models import MODELS, ModelUnavailable, ensure_files
from .profiles import Profile, resolve_profiles
from .safeguards import Safeguards, check, image_stats, shrink

log = logging.getLogger(__name__)

RETRY_LOAD_SECONDS = 600
_SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


class EnhanceError(RuntimeError):
    """Enhancement did not produce an acceptable result; use the baseline."""

    def __init__(self, msg: str, detail: dict | None = None):
        super().__init__(msg)
        self.detail = detail or {}


class BaselineRequested(EnhanceError):
    """The selected profile asks for the traditional development (not a failure)."""


@dataclass
class EnhanceResult:
    pipeline: str
    profile: str
    lut_weights: list[float]
    stats_in: dict
    stats_out: dict
    semantic: dict | None = None
    timings: dict = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)   # only when safeguards are not enforced

    def to_dict(self) -> dict:
        return {"pipeline": self.pipeline, "profile": self.profile, "lut_weights": self.lut_weights,
                "stats_in": self.stats_in, "stats_out": self.stats_out, "semantic": self.semantic,
                "timings": self.timings}


def read_tiff16(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 3:
        raise EnhanceError(f"neutral render unreadable: {path.name}")
    scale = 65535.0 if raw.dtype == np.uint16 else 255.0
    rgb = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / np.float32(scale)


def thumbnail(rgb: np.ndarray, short_side: int = 480) -> np.ndarray:
    """The 3D-LUT classifier was trained on FiveK 480p images."""
    h, w = rgb.shape[:2]
    s = short_side / min(h, w)
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def blend(inp: np.ndarray, out: np.ndarray, profile: Profile, rows: int = 512) -> np.ndarray:
    """In place on `out`: out = inp + w * (out - inp), w from the profile's masks."""
    plain = profile.shadow_protect == 0 and profile.skin_protect == 0
    if plain and profile.strength == 1.0:
        return out
    for y in range(0, inp.shape[0], rows):
        i, o = inp[y:y + rows], out[y:y + rows]
        w = np.full(i.shape[:2], profile.strength, np.float32)
        if profile.shadow_protect:
            luma = i @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            w *= 1 - profile.shadow_protect * (1 - _smoothstep(0.03, 0.20, luma))
        if profile.skin_protect:
            ycc = cv2.cvtColor(i, cv2.COLOR_RGB2YCrCb)  # float input: Cr/Cb centred on 0.5
            cr, cb = ycc[..., 1], ycc[..., 2]
            skin = _smoothstep(0.52, 0.56, cr) * (1 - _smoothstep(0.69, 0.72, cr)) * \
                _smoothstep(0.31, 0.34, cb) * (1 - _smoothstep(0.51, 0.54, cb))
            w *= 1 - profile.skin_protect * skin
        np.subtract(o, i, out=o)
        o *= w[..., None]
        o += i
    return out


def write_jpeg(rgb: np.ndarray, path: Path, quality: int) -> None:
    u8 = np.empty(rgb.shape, np.uint8)
    for y in range(0, rgb.shape[0], 512):
        np.clip(rgb[y:y + 512] * 255 + 0.5, 0, 255, out=rgb[y:y + 512])
        u8[y:y + 512] = rgb[y:y + 512]
    Image.fromarray(u8, "RGB").save(path, "JPEG", quality=quality, subsampling=0, optimize=True,
                                    icc_profile=_SRGB_ICC)


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except ImportError:
        return "cpu"


class NeuralEnhancer:
    def __init__(self, ecfg: EnhancementConfig, semantic=None):
        self.e = ecfg
        self.device = "cpu"
        self.spec = MODELS[ecfg.model]
        self.profiles = resolve_profiles(ecfg.profiles)
        self.sg = Safeguards.from_overrides(ecfg.safeguards)
        self.semantic = semantic
        self._model = None
        self._failed_at: float | None = None
        self._load_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(ecfg.max_concurrent)
        self.sg_enforce = True      # False only for safeguard calibration (evaluation)

    def pipeline_label(self, profile: str) -> str:
        return f"rawtherapee+{self.spec.key}@{self.spec.version}:{profile}"

    def model(self):
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self._failed_at and time.time() - self._failed_at < RETRY_LOAD_SECONDS:
                raise EnhanceError("enhancement model unavailable (retrying later)")
            try:
                try:
                    from .lut3d import AdaptiveLUT
                except ImportError as e:
                    raise EnhanceError("PyTorch not installed (uv sync --extra neural)") from e
                luts, clf = ensure_files(self.spec, Path(self.e.models_dir), self.e.download_models)
                self.device = resolve_device(self.e.device)
                self._model = AdaptiveLUT(luts, clf, paired=self.spec.paired, device=self.device)
                log.info("loaded enhancement model %s (%s)", self.spec.key, self.device)
                return self._model
            except (ModelUnavailable, OSError, RuntimeError, KeyError) as e:
                self._failed_at = time.time()
                log.warning("enhancement model unavailable, using traditional development: %s", e)
                raise EnhanceError(f"enhancement model unavailable: {e}") from e

    def choose_profile(self, preview: np.ndarray, md: Metadata | None) -> tuple[Profile, dict | None]:
        default = self.profiles[self.e.profile]
        if self.semantic is None:
            return default, None
        ctx = self.semantic.analyze(preview, md, sorted(self.profiles))
        if ctx is None:
            return default, None
        if not self.semantic.cfg.select_profile:   # captions/keywords only
            return default, ctx
        name = ctx.get("recommended_profile")
        return self.profiles.get(name, default), ctx

    def develop(self, engine, source: Path, md: Metadata | None, target: Path, jpeg_quality: int,
                faces: list[dict] | None = None, profile: str | None = None) -> EnhanceResult:
        t = {}
        t0 = time.time()
        model = self.model()
        tiff = target.parent / f"{TMP_PREFIX}{uuid.uuid4().hex}.tif"
        try:
            engine.develop_neutral_tiff(source, tiff, md)
            img = read_tiff16(tiff)
        except EnhanceError:
            raise
        except Exception as e:
            raise EnhanceError(f"neutral render failed: {e}") from e
        finally:
            tiff.unlink(missing_ok=True)
        t["render_s"] = time.time() - t0

        small_in = shrink(img)
        t1 = time.time()
        if profile is not None:
            prof, ctx = self.profiles[profile], None
        else:
            prof, ctx = self.choose_profile(small_in, md)
        t["semantic_s"] = time.time() - t1
        if prof.baseline:
            raise BaselineRequested(f"profile {prof.name!r} selects the traditional development",
                                    {"semantic": ctx, "profile": prof.name})
        t2 = time.time()
        with self._slots:
            lut, weights = model.predict(thumbnail(small_in))
            t["predict_s"] = time.time() - t2
            t3 = time.time()
            from .lut3d import apply_lut
            out = apply_lut(lut, img, device=self.device)
            blend(img, out, prof)
            t["apply_s"] = time.time() - t3
        stats_in = image_stats(small_in, faces)
        stats_out = image_stats(shrink(out), faces)
        violations = check(stats_in, stats_out, self.sg)
        if violations and self.sg_enforce:
            raise EnhanceError("safeguard: " + "; ".join(violations),
                               {"violations": violations, "profile": prof.name, "semantic": ctx,
                                "stats_in": stats_in, "stats_out": stats_out})
        t4 = time.time()
        del img
        write_jpeg(out, target, jpeg_quality)
        t["encode_s"] = time.time() - t4
        t["total_s"] = time.time() - t0
        return EnhanceResult(self.pipeline_label(prof.name), prof.name, [float(x) for x in weights],
                             stats_in, stats_out, ctx, t, violations)
