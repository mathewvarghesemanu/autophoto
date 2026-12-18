"""Deterministic image-quality measurements (OpenCV / NumPy).

Sharpness ("detail") is a noise-corrected, contrast-normalised Laplacian energy
measured per tile at ~3000 px (RAW half-size, i.e. 2x below full resolution):

    detail(tile) = max(var(Laplacian) - 20 * sigma_noise^2, 0) / contrast^2

* The Laplacian kernel has squared-coefficient sum 20, so white noise of
  variance sigma^2 contributes 20*sigma^2: subtracting it stops high-ISO grain
  from looking like detail (sigma from Immerkaer's estimator).
* Dividing by contrast^2 makes dim night scenes comparable with bright ones.
* The frame's *peak* detail (mean of the 3 best tiles) describes its sharpest
  region, so a sharp subject in front of a blurred background is still sharp.

Calibration on 131 real A6400 frames (see README) showed this separates
defocus at native resolution far better than global Laplacian variance,
Tenengrad, edge steepness or the Crete-Roffet blur effect computed on
downscaled previews.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DETAIL_EDGE = 3000         # analysis long edge for sharpness
TILE = 128                 # px at DETAIL_EDGE
MIN_TILE_CONTRAST = 0.12   # flatter tiles carry no focus information
LAPLACIAN_NOISE_GAIN = 20.0
# Measured on real high-ISO frames: over-subtracting noise (or excluding
# noise-dominated tiles) erased genuine detail and caused false rejections,
# whereas residual noise can only inflate detail, i.e. bias towards keeping.
NOISE_SAFETY = 1.0
MIN_CONTRAST_SIGMAS = 0.0


def resize_long_edge(gray: np.ndarray, edge: int) -> np.ndarray:
    h, w = gray.shape[:2]
    s = edge / max(h, w)
    if abs(s - 1) < 0.02:
        return gray
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer's fast noise estimate (1996) for a [0,1] image."""
    if min(gray.shape) < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = gray.shape
    conv = cv2.filter2D(gray, -1, k)
    return float(np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def mad_sigma(gray: np.ndarray) -> float:
    """Robust local noise estimate: Donoho's median absolute deviation of the
    finest diagonal (Haar HH) wavelet band. Edges barely affect the median, and
    measuring per region follows signal-dependent (shadow) noise."""
    h, w = (gray.shape[0] // 2) * 2, (gray.shape[1] // 2) * 2
    if h < 2 or w < 2:
        return 0.0
    a, b = gray[:h:2, :w:2], gray[:h:2, 1:w:2]
    c, d = gray[1:h:2, :w:2], gray[1:h:2, 1:w:2]
    return float(np.median(np.abs(a - b - c + d)) / 2 / 0.6745)


def region_detail(gray: np.ndarray, sigma: float | None = None) -> tuple[float, float, bool]:
    """(detail, contrast, measurable) of one region. Noise is the larger of the
    given global estimate and the region's own robust estimate; a region is only
    measurable if its contrast clearly exceeds that noise."""
    lo, hi = np.percentile(gray, [1, 99])
    c = float(hi - lo)
    if c < 1e-3 or min(gray.shape) < 8:
        return 0.0, c, False
    sigma = max(sigma or 0.0, mad_sigma(gray))
    lap = cv2.Laplacian(gray, cv2.CV_32F)[2:-2, 2:-2]
    noise = NOISE_SAFETY * LAPLACIAN_NOISE_GAIN * sigma ** 2
    return float(max(lap.var() - noise, 0.0) / c ** 2), c, c >= MIN_CONTRAST_SIGMAS * sigma


def subtile_peak(gray: np.ndarray, tile: int = 64, k: int = 2, min_contrast: float = 0.05,
                 min_snr: float = 0.0) -> float | None:
    """Peak detail over overlapping small tiles of a full-resolution crop.
    Small tiles let a sharp eye or eyelashes register even when most of the
    crop is smooth skin (whole-crop variance would average them away).

    With min_snr > 0, a result whose detail is below min_snr times the noise it
    had to subtract is noise-dominated and reported as unmeasurable (None):
    heavy noise must make a judgement uncertain, not make the subject look soft."""
    sigma = noise_sigma(gray)
    h, w = gray.shape
    if min(h, w) < tile:
        d, c, ok = region_detail(gray, sigma)
        if not ok or (min_snr > 0 and d < min_snr * LAPLACIAN_NOISE_GAIN * sigma ** 2 / max(c, 1e-6) ** 2):
            return None
        return d
    vals = []
    step = tile // 2
    for y in range(0, h - tile + 1, step):
        for x in range(0, w - tile + 1, step):
            t = gray[y:y + tile, x:x + tile]
            d, c, ok = region_detail(t, sigma)
            if ok and c >= min_contrast:
                # Crop-wide noise only: a per-tile estimate counts eyelashes as noise.
                noise = LAPLACIAN_NOISE_GAIN * sigma ** 2 / max(c, 1e-6) ** 2
                vals.append((d, noise))
    vals.sort(key=lambda v: v[0], reverse=True)
    top = vals[:k]
    if not top:
        return None
    detail = float(np.mean([v[0] for v in top]))
    if min_snr > 0 and detail < min_snr * float(np.mean([v[1] for v in top])):
        return None
    return detail


@dataclass
class DetailMap:
    tiles: np.ndarray      # detail per tile, nan where too flat
    rows: int
    cols: int
    sigma: float

    def textured(self) -> np.ndarray:
        return self.tiles[np.isfinite(self.tiles)]

    def peak(self, k: int = 3) -> float:
        t = np.sort(self.textured())[::-1]
        return float(t[:k].mean()) if t.size else 0.0

    def median(self) -> float:
        t = self.textured()
        return float(np.median(t)) if t.size else 0.0

    def coverage(self) -> float:
        return float(np.isfinite(self.tiles).mean())

    def peak_excluding(self, box: tuple[float, float, float, float], k: int = 3) -> float:
        """Peak detail outside a relative box (used for missed-focus checks)."""
        x0, y0, x1, y1 = box
        vals = []
        for r in range(self.rows):
            for c in range(self.cols):
                cx, cy = (c + 0.5) / self.cols, (r + 0.5) / self.rows
                if not (x0 <= cx <= x1 and y0 <= cy <= y1) and np.isfinite(self.tiles[r, c]):
                    vals.append(self.tiles[r, c])
        vals.sort(reverse=True)
        return float(np.mean(vals[:k])) if vals else 0.0


def detail_map(gray: np.ndarray, tile: int = TILE) -> DetailMap:
    sigma = noise_sigma(gray)
    h, w = gray.shape
    rows, cols = max(1, h // tile), max(1, w // tile)
    th, tw = h // rows, w // cols
    tiles = np.full((rows, cols), np.nan, np.float32)
    for r in range(rows):
        for c in range(cols):
            d, con, ok = region_detail(gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw], sigma)
            if ok and con >= MIN_TILE_CONTRAST:
                tiles[r, c] = d
    return DetailMap(tiles, rows, cols, sigma)


def top_tile_boxes(dm: DetailMap, k: int = 3) -> list[tuple[float, float, float, float]]:
    """Relative boxes of the k most detailed tiles."""
    order = np.argsort(np.nan_to_num(dm.tiles, nan=-1).ravel())[::-1][:k]
    boxes = []
    for idx in order:
        r, c = divmod(int(idx), dm.cols)
        if np.isfinite(dm.tiles[r, c]):
            boxes.append((c / dm.cols, r / dm.rows, (c + 1) / dm.cols, (r + 1) / dm.rows))
    return boxes


def directional_ratio(gray: np.ndarray, dm: DetailMap, k: int = 6) -> float:
    """Linear-motion evidence. For the best-detailed tiles, compare high-frequency
    energy along 4 orientations; motion blur removes it along one direction only.
    Returns weakest/strongest (1 = isotropic, low = directional smear)."""
    h, w = gray.shape
    th, tw = h // dm.rows, w // dm.cols
    order = np.argsort(np.nan_to_num(dm.tiles, nan=-1).ravel())[::-1][:k]
    kernels = [np.array([[0, 0, 0], [-1, 2, -1], [0, 0, 0]], np.float32),
               np.array([[0, -1, 0], [0, 2, 0], [0, -1, 0]], np.float32),
               np.array([[-1, 0, 0], [0, 2, 0], [0, 0, -1]], np.float32),
               np.array([[0, 0, -1], [0, 2, 0], [-1, 0, 0]], np.float32)]
    energy = np.zeros(4)
    used = 0
    for idx in order:
        r, c = divmod(int(idx), dm.cols)
        if not np.isfinite(dm.tiles[r, c]):
            continue
        t = gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
        noise = 6.0 * dm.sigma ** 2  # squared-coefficient sum of each kernel
        for i, kern in enumerate(kernels):
            energy[i] += max(cv2.filter2D(t, cv2.CV_32F, kern)[2:-2, 2:-2].var() - noise, 0)
        used += 1
    if not used or energy.max() <= 0:
        return 1.0
    return float(energy.min() / energy.max())


@dataclass
class ExposureStats:
    mean: float
    p999: float            # near-brightest rendered level (0..1)
    clipped_white: float   # fraction of pixels with all channels >= 250
    crushed_black: float   # fraction of pixels with all channels <= 4


def exposure_stats(rgb: np.ndarray) -> ExposureStats:
    small = np.ascontiguousarray(rgb[::4, ::4])
    gray = to_gray(small)
    return ExposureStats(float(gray.mean()), float(np.percentile(gray, 99.9)),
                         float(np.mean(np.all(small >= 250, axis=2))),
                         float(np.mean(np.all(small <= 4, axis=2))))


def phash(rgb: np.ndarray) -> int:
    """64-bit DCT perceptual hash (Zauner 2010)."""
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    bits = d > np.median(d[1:])  # median excludes the DC term
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()
