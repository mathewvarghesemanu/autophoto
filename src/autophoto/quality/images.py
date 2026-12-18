"""Loading analysis images cheaply.

RAW: LibRaw half-size decode (no interpolation, ~0.2 s for 24 MP) gives a full-frame
3000 px image plus the linear raw mosaic for exposure statistics. Full-resolution
crops are demosaiced from the mosaic on demand. If LibRaw cannot read a file, the
embedded camera preview is used instead.
JPEG: decoded with Pillow, orientation applied.
"""

from __future__ import annotations

import io
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

ANALYSIS_WIDTH = 1536  # long edge used for global analysis


class ImageLoadError(RuntimeError):
    pass


@dataclass
class RawStats:
    clipped_fraction: float      # fraction of photosites at/near saturation
    p50_ev_below_clip: float     # median signal, stops below white level
    p999_ev_below_clip: float    # near-brightest signal, stops below white level
    p9999_ev_below_clip: float   # brightest 0.01 % after 4x4 max-pooling (keeps stars)


@dataclass
class AnalysisImage:
    rgb: np.ndarray               # uint8 HxWx3, upright, long edge ~3000 (RAW) or source size
    source: str                   # "raw-half" | "preview" | "jpeg"
    raw_stats: RawStats | None = None
    _mosaic: tuple | None = None   # (bayer array, pattern, black, white)
    _flip: int = 0
    _jpeg_path: Path | None = None
    _jpeg_full: np.ndarray | None = None

    def gray(self, long_edge: int = ANALYSIS_WIDTH) -> np.ndarray:
        """Float32 luminance in [0, 1], resized so the long edge is `long_edge`."""
        g = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        h, w = g.shape
        s = long_edge / max(h, w)
        if s < 1:
            g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return g.astype(np.float32) / 255.0

    def _jpeg_crop(self, box: tuple[float, float, float, float]) -> np.ndarray | None:
        if self._jpeg_full is None:
            with Image.open(self._jpeg_path) as im:
                im = ImageOps.exif_transpose(im).convert("L")
                self._jpeg_full = np.asarray(im, dtype=np.float32) / 255.0
        h, w = self._jpeg_full.shape
        x0, y0, x1, y1 = box
        crop = self._jpeg_full[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))]
        return crop if min(crop.shape) >= 16 else None

    def full_res_crop(self, box: tuple[float, float, float, float]) -> np.ndarray | None:
        """Grey crop at full sensor resolution for a box given in relative (0..1)
        coordinates of the upright image. None when no RAW mosaic is available."""
        if self._jpeg_path is not None:
            return self._jpeg_crop(box)
        if self._mosaic is None:
            return None
        mosaic, pattern, black, white = self._mosaic
        h, w = mosaic.shape
        x0, y0, x1, y1 = _unflip_box(box, self._flip)
        X0, X1 = int(x0 * w) & ~1, int(np.ceil(x1 * w)) & ~1
        Y0, Y1 = int(y0 * h) & ~1, int(np.ceil(y1 * h)) & ~1
        if X1 - X0 < 16 or Y1 - Y0 < 16:
            return None
        crop = np.clip((mosaic[Y0:Y1, X0:X1].astype(np.float32) - black) / max(white - black, 1), 0, 1)
        code = _bayer_code(pattern)
        if code is None:
            gray = crop
        else:
            u16 = (crop * 65535).astype(np.uint16)
            gray = cv2.cvtColor(cv2.cvtColor(u16, code), cv2.COLOR_RGB2GRAY).astype(np.float32) / 65535
        gray = np.sqrt(gray)  # rough perceptual gamma so contrast is comparable
        return _apply_flip(gray, self._flip)


def _bayer_code(pattern) -> int | None:
    try:
        p = "".join("RGBG"[int(v)] for v in np.asarray(pattern).flatten()[:4])
    except Exception:
        return None
    # OpenCV names Bayer patterns by the 2nd row/col pair; map LibRaw's top-left pattern.
    return {"RGGB": cv2.COLOR_BayerBG2RGB, "BGGR": cv2.COLOR_BayerRG2RGB,
            "GRBG": cv2.COLOR_BayerGB2RGB, "GBRG": cv2.COLOR_BayerGR2RGB}.get(p)


def _unflip_box(box, flip):
    x0, y0, x1, y1 = box
    if flip == 6:   # image rotated 90 CW for display
        return y0, 1 - x1, y1, 1 - x0
    if flip == 5:   # rotated 90 CCW
        return 1 - y1, x0, 1 - y0, x1
    if flip == 3:
        return 1 - x1, 1 - y1, 1 - x0, 1 - y0
    return box


def _apply_flip(a: np.ndarray, flip: int) -> np.ndarray:
    if flip == 6:
        return np.ascontiguousarray(np.rot90(a, -1))
    if flip == 5:
        return np.ascontiguousarray(np.rot90(a, 1))
    if flip == 3:
        return np.ascontiguousarray(a[::-1, ::-1])
    return a


def _raw_stats(r) -> RawStats:
    mosaic = r.raw_image_visible
    black = float(np.mean(r.black_level_per_channel))
    white = float(r.white_level)
    sub = mosaic[::4, ::4].astype(np.float32)  # 1.5 M samples is plenty
    sig = np.clip(sub - black, 1, None)
    rng = max(white - black, 1)
    clipped = float(np.mean(sub >= black + 0.98 * rng))
    p50, p999 = np.percentile(sig, [50, 99.9])
    h, w = (mosaic.shape[0] // 4) * 4, (mosaic.shape[1] // 4) * 4
    pooled = mosaic[:h, :w].reshape(h // 4, 4, w // 4, 4).max(axis=(1, 3)).astype(np.float32)
    p9999 = max(float(np.percentile(pooled, 99.99)) - black, 1.0)
    return RawStats(clipped, float(np.log2(rng / p50)), float(np.log2(rng / p999)),
                    float(np.log2(rng / p9999)))


def load_raw(path: Path, exiftool: str = "exiftool") -> AnalysisImage:
    try:
        import rawpy
        with rawpy.imread(str(path)) as r:
            stats = _raw_stats(r)
            flip = r.sizes.flip
            mosaic = (r.raw_image_visible.copy(), np.array(r.raw_pattern),
                      float(np.mean(r.black_level_per_channel)), float(r.white_level))
            rgb = r.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        return AnalysisImage(rgb, "raw-half", stats, mosaic, flip)
    except Exception as e:
        log.info("LibRaw could not decode %s (%s); using embedded preview", path, e)
    data = subprocess.run([exiftool, "-b", "-PreviewImage", str(path)], capture_output=True,
                          timeout=60).stdout
    if not data:
        raise ImageLoadError(f"no decodable image data in {path}")
    return AnalysisImage(_decode_jpeg_bytes(data), "preview")


def load_jpeg(path: Path) -> AnalysisImage:
    with Image.open(path) as im:
        im.draft("RGB", (3072, 3072))  # fast DCT-domain downscale
        im = ImageOps.exif_transpose(im).convert("RGB")
        return AnalysisImage(np.asarray(im), "jpeg", _jpeg_path=path)


def _decode_jpeg_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def load(path: Path, kind: str, exiftool: str = "exiftool") -> AnalysisImage:
    return load_raw(path, exiftool) if kind == "raw" else load_jpeg(path)
