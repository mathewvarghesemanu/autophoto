"""Output quality safeguards and the image statistics they (and the evaluation) use.

Statistics are computed on a ~1500 px version of the image (sRGB, float [0,1]).
Checks compare the enhanced output with the neutral render it was made from, so a
scene that is legitimately dark or bright is judged by what the enhancement
*changed*, not by how it looks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

STATS_EDGE = 1500


@dataclass(frozen=True)
class Safeguards:
    # Oversaturation
    max_chroma_p99: float = 95.0          # Lab C* of the 99th-percentile pixel
    max_chroma_mean: float = 40.0         # mean C* (A on the eval set: median 16, max 31)
    max_chroma_gain: float = 2.5          # mean C* output / neutral render (neutral is desaturated)
    # Highlights / shadows (absolute increase in the fraction of pixels)
    max_clip_increase: float = 0.02       # any channel >= 0.998
    max_crush_increase: float = 0.08      # L* < 2
    # Skin (median over detected face centres)
    skin_hue_range: tuple[float, float] = (15.0, 75.0)   # Lab hue angle, degrees
    max_skin_chroma: float = 45.0
    max_skin_hue_shift: float = 15.0
    # Spatial artefacts: sharpening, smoothing, noise, HDR look
    max_detail_ratio: float = 2.5         # Laplacian energy output / input
    min_detail_ratio: float = 0.5
    max_noise_ratio: float = 2.0          # noise sigma output / input
    max_local_contrast_ratio: float = 2.2  # band-pass energy (halo / HDR look)
    min_global_contrast_ratio: float = 0.6  # std(L*) output / input (flat HDR look)

    @classmethod
    def from_overrides(cls, overrides: dict | None) -> Safeguards:
        names = {f.name for f in fields(cls)}
        unknown = set(overrides or {}) - names
        if unknown:
            raise ValueError(f"unknown safeguard settings: {sorted(unknown)}")
        vals = {**asdict(cls()), **(overrides or {})}
        if isinstance(vals["skin_hue_range"], list):
            vals["skin_hue_range"] = tuple(vals["skin_hue_range"])
        return cls(**vals)


def shrink(rgb: np.ndarray, edge: int = STATS_EDGE) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = edge / max(h, w)
    if s >= 1:
        return rgb.astype(np.float32, copy=False)
    return cv2.resize(rgb.astype(np.float32, copy=False), (round(w * s), round(h * s)),
                      interpolation=cv2.INTER_AREA)


def _noise_sigma(gray: np.ndarray) -> float:
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray, -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6)


def image_stats(rgb: np.ndarray, faces: list[dict] | None = None) -> dict:
    """rgb: HxWx3 float32 sRGB [0,1], ideally already shrunk. faces: normalised boxes."""
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    gray = L / 100.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    band = gray - cv2.GaussianBlur(gray, (0, 0), 20)
    st = {
        "mean_L": float(L.mean()), "std_L": float(L.std()),
        "p01_L": float(np.percentile(L, 1)), "p99_L": float(np.percentile(L, 99)),
        "clip_fraction": float((rgb.max(axis=2) >= 0.998).mean()),
        "crush_fraction": float((L < 2.0).mean()),
        "chroma_mean": float(C.mean()), "chroma_p99": float(np.percentile(C, 99)),
        "detail": float(lap.var()), "noise_sigma": _noise_sigma(gray),
        "local_contrast": float(band.var()),
        # white-point cast: mean a*/b* of bright, low-chroma pixels (walls, sky, paper)
        "neutral_ab": _neutral_cast(L, a, b, C),
    }
    st["skin"] = _skin(lab, faces) if faces else None
    return st


def _neutral_cast(L, a, b, C):
    m = (L > np.percentile(L, 70)) & (C < 12)
    if m.sum() < 500:
        return None
    return [float(a[m].mean()), float(b[m].mean())]


def _skin(lab: np.ndarray, faces: list[dict]) -> dict | None:
    h, w = lab.shape[:2]
    hues, chromas = [], []
    for f in faces:
        x0, y0, x1, y1 = f["box"]
        # central part of the face box: cheeks/forehead, little hair or background
        cx0, cx1 = x0 + 0.3 * (x1 - x0), x1 - 0.3 * (x1 - x0)
        cy0, cy1 = y0 + 0.35 * (y1 - y0), y1 - 0.25 * (y1 - y0)
        reg = lab[int(cy0 * h):int(np.ceil(cy1 * h)), int(cx0 * w):int(np.ceil(cx1 * w))]
        if reg.size < 3 * 16:
            continue
        a, b = np.median(reg[..., 1]), np.median(reg[..., 2])
        hues.append(float(np.degrees(np.arctan2(b, a)) % 360))
        chromas.append(float(np.hypot(a, b)))
    if not hues:
        return None
    return {"hue": float(np.median(hues)), "chroma": float(np.median(chromas)), "n": len(hues)}


def check(inp: dict, out: dict, sg: Safeguards) -> list[str]:
    """Violations of the safeguards by `out` (enhanced) relative to `inp` (neutral)."""
    v = []
    eps = 1e-9
    if out["chroma_p99"] > sg.max_chroma_p99 and out["chroma_p99"] > inp["chroma_p99"] + 5:
        v.append(f"oversaturated (chroma p99 {out['chroma_p99']:.0f})")
    if out["chroma_mean"] > sg.max_chroma_mean:
        v.append(f"oversaturated (mean chroma {out['chroma_mean']:.0f})")
    elif out["chroma_mean"] > sg.max_chroma_gain * max(inp["chroma_mean"], 3.0):
        v.append(f"saturation boosted {out['chroma_mean'] / max(inp['chroma_mean'], eps):.2f}x")
    if out["clip_fraction"] - inp["clip_fraction"] > sg.max_clip_increase:
        v.append(f"highlights clipped (+{100 * (out['clip_fraction'] - inp['clip_fraction']):.1f} % of pixels)")
    if out["crush_fraction"] - inp["crush_fraction"] > sg.max_crush_increase:
        v.append(f"shadows crushed (+{100 * (out['crush_fraction'] - inp['crush_fraction']):.1f} % of pixels)")
    si, so = inp.get("skin"), out.get("skin")
    if si and so:
        lo, hi = sg.skin_hue_range
        if not lo <= so["hue"] <= hi and lo <= si["hue"] <= hi:
            v.append(f"skin hue {so['hue']:.0f} deg outside natural range")
        elif abs(so["hue"] - si["hue"]) > sg.max_skin_hue_shift:
            v.append(f"skin hue shifted {so['hue'] - si['hue']:+.0f} deg")
        if so["chroma"] > sg.max_skin_chroma and so["chroma"] > si["chroma"]:
            v.append(f"skin oversaturated (chroma {so['chroma']:.0f})")
    # A pointwise tone change scales local energy with the square of the global
    # contrast change; anything beyond that is sharpening, smoothing, noise or a halo.
    g = out["std_L"] / inp["std_L"] if inp["std_L"] > 1 else 1.0
    if inp["detail"] > eps:
        r = out["detail"] / inp["detail"] / g ** 2
        if r > sg.max_detail_ratio:
            v.append(f"over-sharpened (detail x{r:.2f} beyond the contrast change)")
        elif r < sg.min_detail_ratio:
            v.append(f"over-smoothed (detail x{r:.2f} beyond the contrast change)")
    if inp["noise_sigma"] > eps and out["noise_sigma"] / inp["noise_sigma"] / g > sg.max_noise_ratio:
        v.append(f"noise amplified x{out['noise_sigma'] / inp['noise_sigma'] / g:.2f} beyond the contrast change")
    lc = out["local_contrast"] / inp["local_contrast"] / g ** 2 if inp["local_contrast"] > eps else 1.0
    if lc > sg.max_local_contrast_ratio:
        v.append(f"local contrast x{lc:.2f} (HDR look)")
    if inp["std_L"] > 1 and g < sg.min_global_contrast_ratio:
        v.append(f"contrast flattened x{g:.2f} (HDR look)")
    return v
