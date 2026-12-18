"""Face analysis: where the subject is, whether it is in focus, whether eyes are open.

* Detection: OpenCV YuNet (MIT licence, 230 KB ONNX, from opencv_zoo). Finds small
  and off-angle faces in group shots better than MediaPipe's short-range detector.
* Eyes: MediaPipe Face Landmarker (Apache-2.0, 3.6 MB) run on each face crop; its
  ARKit-style blendshapes give eyeBlinkLeft/eyeBlinkRight in [0, 1].
Both run on the CPU through XNNPACK/OpenCV DNN and are fast on Apple Silicon
(~60 ms detection per frame, ~10 ms landmarks per face on M1 Max).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .metrics import region_detail, subtile_peak

# MediaPipe/LiteRT (glog) and OpenCV DNN log to stderr natively; keep only errors
# so the daemon log stays readable.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

log = logging.getLogger(__name__)

MODELS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
              "face_detection_yunet_2023mar.onnx",
              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "landmarker": ("face_landmarker.task",
                   "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/1/face_landmarker.task",
                   "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}

DETECT_SCORE = 0.75
MIN_FACE_PX = 40          # at the ~3000 px analysis image
EYE_MIN_SNR = 0.25   # eye detail below 1/4 of the subtracted noise is 'unknown'


class FaceModelUnavailable(RuntimeError):
    pass


def ensure_models(models_dir: Path, download: bool = True) -> dict[str, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (fname, url, sha) in MODELS.items():
        path = models_dir / fname
        if not path.exists():
            if not download:
                raise FaceModelUnavailable(f"model {fname} missing in {models_dir}")
            log.info("downloading %s", url)
            tmp = path.with_suffix(".part")
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                    f.write(r.read())
            except OSError as e:
                tmp.unlink(missing_ok=True)
                raise FaceModelUnavailable(f"cannot download {fname}: {e}") from e
            tmp.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            raise FaceModelUnavailable(f"{fname} checksum mismatch ({digest[:12]}...)")
        out[name] = path
    return out


@dataclass
class Face:
    box: tuple[float, float, float, float]   # relative x0, y0, x1, y1
    score: float
    width_frac: float                        # face width / image width
    frontal: float                           # 1 = frontal, 0 = profile
    blink_left: float | None
    blink_right: float | None
    detail: float                            # face region, analysis resolution
    eye_detail_full: float | None            # eye region at full sensor resolution

    @property
    def eyes_closed(self) -> float | None:
        if self.blink_left is None or self.blink_right is None:
            return None
        return min(self.blink_left, self.blink_right)

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


class FaceAnalyzer:
    """Thread-safe facade: each thread lazily builds its own model instances."""

    def __init__(self, models_dir: Path, download: bool = True):
        self.paths = ensure_models(models_dir, download)
        self._local = threading.local()

    def _models(self):
        loc = self._local
        if not hasattr(loc, "det"):
            from mediapipe.tasks.python import BaseOptions, vision
            loc.det = cv2.FaceDetectorYN.create(str(self.paths["yunet"]), "", (320, 320),
                                                DETECT_SCORE, 0.3, 5000)
            loc.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.paths["landmarker"])),
                output_face_blendshapes=True, num_faces=1,
                running_mode=vision.RunningMode.IMAGE))
        return loc.det, loc.lm

    def analyze(self, image, gray: np.ndarray, sigma: float) -> list[Face]:
        """`image` is an images.AnalysisImage; `gray` its luminance at the same size."""
        import mediapipe as mp
        det, lm = self._models()
        rgb = image.rgb
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det.setInputSize((w, h))
        _, found = det.detect(bgr)
        faces: list[Face] = []
        for f in (found if found is not None else []):
            x, y, fw, fh = (float(v) for v in f[:4])
            if fw < MIN_FACE_PX or fh < MIN_FACE_PX:
                continue
            reye, leye, nose = f[4:6], f[6:8], f[8:10]
            eye_mid = (reye + leye) / 2
            eye_dist = max(float(np.linalg.norm(leye - reye)), 1.0)
            frontal = float(max(0.0, 1.0 - abs(nose[0] - eye_mid[0]) / (0.5 * eye_dist)))

            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + fw)), min(h, int(y + fh))
            detail = region_detail(gray[y0:y1, x0:x1], sigma)[0]

            m = int(0.35 * max(fw, fh))
            crop = np.ascontiguousarray(rgb[max(0, y0 - m):min(h, y1 + m), max(0, x0 - m):min(w, x1 + m)])
            bl = br = None
            try:
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                if res.face_blendshapes:
                    bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                    bl, br = float(bs["eyeBlinkLeft"]), float(bs["eyeBlinkRight"])
            except Exception as e:  # a landmark failure must not discard the face
                log.debug("landmarker failed: %s", e)

            # Eye band (eyes, lashes, brows) at full sensor resolution.
            eye_full = None
            box = (x0 + 0.05 * (x1 - x0), y0 + 0.20 * (y1 - y0), x1 - 0.05 * (x1 - x0), y0 + 0.55 * (y1 - y0))
            crop_full = image.full_res_crop((box[0] / w, box[1] / h, box[2] / w, box[3] / h))
            if crop_full is not None and min(crop_full.shape) >= 16:
                eye_full = subtile_peak(crop_full, min_snr=EYE_MIN_SNR)
            faces.append(Face((x0 / w, y0 / h, x1 / w, y1 / h), float(f[14]), fw / w, frontal,
                              bl, br, detail, eye_full))
        faces.sort(key=lambda fc: fc.width_frac, reverse=True)
        return faces
