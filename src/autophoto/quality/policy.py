"""Rejection policy: turns measurements into keep/reject decisions.

Principles (Phase 2 requirements):
* Reject only on strong evidence of a *technical* failure; when unsure, keep.
* Never reject on aesthetics.
* Protections run first and veto blur/shake/focus rejection: any sharp face,
  long exposures (intentional motion), or missing face analysis.
* Near-duplicate / burst rejection is off by default; ranks are always recorded.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from .assess import Assessment
from .metrics import hamming

STRICTNESS = ("conservative", "balanced", "aggressive")


@dataclass
class Thresholds:
    # Defocus: the sharpest region of the frame is below this detail level
    # (analysis resolution) and still below blur_full_max when re-measured
    # at full sensor resolution.
    blur_peak_max: float
    blur_full_max: float
    # Camera shake: soft *and* directionally smeared *and* slow shutter.
    shake_peak_max: float
    shake_direction_max: float
    shake_reciprocal_factor: float | None   # shutter slower than factor/focal35 (None: any)
    shake_full_max: float
    long_exposure_s: float                  # at or above: never reject for blur/shake
    # Missed focus: prominent face soft at full resolution while something else is sharp.
    missed_focus: bool
    missed_focus_face_min_width: float
    missed_focus_eye_max: float
    missed_focus_elsewhere_min: float
    # Faces with full-res eye detail at or above this protect the photo from blur rules.
    sharp_face_eye_min: float
    # Closed eyes on their own (bursts handle them via ranking).
    eyes_closed: bool
    eyes_closed_min: float
    eyes_face_min_width: float
    eyes_min_frontal: float
    # Exposure (RAW: stops below clipping; JPEG: rendered levels).
    black_frame_ev: float          # brightest 0.01 % at least this many stops below clip
    blown_clipped_min: float       # fraction of photosites clipped
    jpeg_black_p999_max: float
    jpeg_blown_min: float
    # Group ranking: reject a member only if this much worse (log10 detail units).
    group_margin: float


# Calibrated on 131 real Sony A6400 night/indoor frames plus synthetic blur
# (README "Calibration"). Detail units: see metrics.py.
DARK_RENDER_P999 = 0.35   # brightest tones over 1.5 EV below white

PRESETS: dict[str, Thresholds] = {
    "conservative": Thresholds(
        blur_peak_max=0.0012, blur_full_max=0.0030,
        shake_peak_max=0.0015, shake_full_max=0.0025, shake_direction_max=0.30,
        shake_reciprocal_factor=1.0, long_exposure_s=0.5,
        missed_focus=False, missed_focus_face_min_width=0.12, missed_focus_eye_max=0.0010,
        missed_focus_elsewhere_min=0.03, sharp_face_eye_min=0.008,
        eyes_closed=False, eyes_closed_min=0.6, eyes_face_min_width=0.08, eyes_min_frontal=0.6,
        black_frame_ev=10.5, blown_clipped_min=0.75, jpeg_black_p999_max=0.02, jpeg_blown_min=0.85,
        group_margin=0.30),
    "balanced": Thresholds(
        blur_peak_max=0.0020, blur_full_max=0.0035,
        shake_peak_max=0.0030, shake_full_max=0.0035, shake_direction_max=0.35,
        shake_reciprocal_factor=0.5, long_exposure_s=0.5,
        missed_focus=True, missed_focus_face_min_width=0.10, missed_focus_eye_max=0.0015,
        missed_focus_elsewhere_min=0.02, sharp_face_eye_min=0.008,
        eyes_closed=False, eyes_closed_min=0.6, eyes_face_min_width=0.08, eyes_min_frontal=0.6,
        black_frame_ev=9.5, blown_clipped_min=0.55, jpeg_black_p999_max=0.04, jpeg_blown_min=0.7,
        group_margin=0.20),
    "aggressive": Thresholds(
        blur_peak_max=0.0040, blur_full_max=0.0060,
        shake_peak_max=0.0060, shake_full_max=0.0070, shake_direction_max=0.50,
        shake_reciprocal_factor=0.5, long_exposure_s=2.0,
        missed_focus=True, missed_focus_face_min_width=0.06, missed_focus_eye_max=0.0030,
        missed_focus_elsewhere_min=0.008, sharp_face_eye_min=0.008,
        eyes_closed=True, eyes_closed_min=0.55, eyes_face_min_width=0.06, eyes_min_frontal=0.5,
        black_frame_ev=8.5, blown_clipped_min=0.40, jpeg_black_p999_max=0.06, jpeg_blown_min=0.55,
        group_margin=0.10),
}


def thresholds_for(strictness: str, overrides: dict[str, dict[str, Any]] | None = None) -> Thresholds:
    if strictness not in PRESETS:
        raise ValueError(f"strictness must be one of {STRICTNESS}")
    t = Thresholds(**asdict(PRESETS[strictness]))
    for k, v in ((overrides or {}).get(strictness) or {}).items():
        if k not in {f.name for f in fields(Thresholds)}:
            raise ValueError(f"unknown threshold {k!r}")
        setattr(t, k, v)
    return t


@dataclass
class Reason:
    code: str          # stable machine-readable identifier
    detail: str        # human explanation with the measured numbers
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    accept: bool
    reasons: list[Reason] = field(default_factory=list)       # why rejected
    protections: list[str] = field(default_factory=list)      # why blur rules were vetoed
    notes: list[str] = field(default_factory=list)            # informational
    group: dict | None = None

    def to_dict(self) -> dict:
        return {"accept": self.accept, "reasons": [r.to_dict() for r in self.reasons],
                "protections": self.protections, "notes": self.notes, "group": self.group}

    def summary(self) -> str:
        if self.accept:
            return "keep" + (f" ({'; '.join(self.protections)})" if self.protections else "")
        return "reject: " + "; ".join(r.detail for r in self.reasons)


def prominent_faces(a: Assessment, min_width: float, min_frontal: float = 0.0) -> list[dict]:
    return [f for f in (a.faces or []) if f["width_frac"] >= min_width and f["frontal"] >= min_frontal]


def decide_individual(a: Assessment, t: Thresholds) -> Decision:
    d = Decision(accept=True)
    if not a.ok:
        d.notes.append(f"assessment failed, kept: {a.error}")
        return d

    # ---- exposure (independent of the blur protections) -------------------
    if a.raw_p9999_ev is not None:
        if a.raw_p9999_ev >= t.black_frame_ev:
            d.reasons.append(Reason("black_frame",
                f"essentially no signal: brightest points {a.raw_p9999_ev:.1f} stops below clipping",
                {"raw_p9999_ev": a.raw_p9999_ev}))
        if a.raw_clipped is not None and a.raw_clipped >= t.blown_clipped_min:
            d.reasons.append(Reason("blown_out",
                f"{a.raw_clipped:.0%} of the sensor clipped (unrecoverable)", {"raw_clipped": a.raw_clipped}))
    else:
        if a.rendered_p999 is not None and a.rendered_p999 <= t.jpeg_black_p999_max:
            d.reasons.append(Reason("black_frame", f"near-black image (p99.9 level {a.rendered_p999:.3f})",
                                    {"rendered_p999": a.rendered_p999}))
        if a.rendered_clipped is not None and a.rendered_clipped >= t.jpeg_blown_min:
            d.reasons.append(Reason("blown_out", f"{a.rendered_clipped:.0%} of pixels pure white",
                                    {"rendered_clipped": a.rendered_clipped}))

    # ---- protections for sharpness rules ------------------------------------
    if a.faces is None:
        d.protections.append("face analysis unavailable")
    else:
        sharp = [f for f in a.faces if (f.get("eye_detail_full") or 0) >= t.sharp_face_eye_min
                 and f["width_frac"] >= 0.03]
        if sharp:
            d.protections.append(f"sharp face (eye detail {max(f['eye_detail_full'] for f in sharp):.4f})")
    if a.exposure_time is not None and a.exposure_time >= t.long_exposure_s:
        d.protections.append(f"long exposure {a.exposure_time:g}s (motion may be intentional)")
    if a.image_source == "preview":
        d.protections.append("only the embedded preview was readable")

    if a.detail_peak is None:
        d.protections.append("no measurable detail (flat or noise-dominated frame)")
    st = t
    if a.rendered_p999 is not None and a.rendered_p999 < DARK_RENDER_P999:
        # Dim frames lose fine detail to quantisation and compression, so the
        # measurement under-reads; never judge them more strictly than conservative.
        c = PRESETS["conservative"]
        st = replace(t, **{f: min(getattr(t, f), getattr(c, f)) for f in
                           ("blur_peak_max", "blur_full_max", "shake_peak_max", "shake_full_max",
                            "shake_direction_max")})
        if st != t:
            d.notes.append("dark frame: sharpness thresholds relaxed to conservative")
    if not d.protections:
        peak = a.detail_peak
        # Full-resolution confirmation is required for every sharpness rejection.
        full = a.detail_peak_full
        if full is None:
            d.notes.append("full-resolution check unavailable; sharpness rules skipped")
        elif peak < st.blur_peak_max and full < st.blur_full_max:
            d.reasons.append(Reason("out_of_focus",
                f"no sharp region anywhere (peak detail {peak:.4f}, full-res {full:.4f})",
                {"detail_peak": peak, "detail_peak_full": full}))
        elif peak < st.shake_peak_max and full < st.shake_full_max \
                and (a.directional_ratio or 1) < st.shake_direction_max \
                and _slow_shutter(a, t.shake_reciprocal_factor):
            d.reasons.append(Reason("camera_shake",
                f"directional smear (ratio {a.directional_ratio:.2f}) with soft detail "
                f"({peak:.4f}) at {_fmt_shutter(a.exposure_time)}",
                {"detail_peak": peak, "directional_ratio": a.directional_ratio,
                 "exposure_time": a.exposure_time}))
        if t.missed_focus and a.faces and full is not None:
            big = prominent_faces(a, t.missed_focus_face_min_width, 0.5)
            soft = [f for f in big if f.get("eye_detail_full") is not None
                    and f["eye_detail_full"] <= t.missed_focus_eye_max]
            if big and len(soft) == len(big) and peak >= t.missed_focus_elsewhere_min:
                d.reasons.append(Reason("missed_focus",
                    f"main face soft (eye detail {max(f['eye_detail_full'] for f in soft):.4f}) "
                    f"while another area is sharp ({peak:.4f})",
                    {"eye_detail": [f["eye_detail_full"] for f in soft], "detail_peak": peak}))

    # ---- eyes ---------------------------------------------------------------
    closed = eyes_closed_faces(a, t)
    if closed:
        msg = f"eyes closed on {len(closed)} prominent face(s) (blink {max(_blink(f) for f in closed):.2f})"
        if t.eyes_closed:
            d.reasons.append(Reason("eyes_closed", msg, {"blink": [_blink(f) for f in closed]}))
        else:
            d.notes.append(msg)

    d.accept = not d.reasons
    return d


def _blink(f: dict) -> float:
    return min(f.get("blink_left") or 0, f.get("blink_right") or 0)


def eyes_closed_faces(a: Assessment, t: Thresholds) -> list[dict]:
    faces = prominent_faces(a, t.eyes_face_min_width, t.eyes_min_frontal)
    closed = [f for f in faces if f.get("blink_left") is not None and _blink(f) >= t.eyes_closed_min]
    return closed if faces and len(closed) == len(faces) else []


def _slow_shutter(a: Assessment, factor: float | None) -> bool:
    if factor is None:
        return True
    if not a.exposure_time or not a.focal_length_35:
        return False  # no evidence for shake
    return a.exposure_time > factor / a.focal_length_35


def _fmt_shutter(t: float | None) -> str:
    if not t:
        return "unknown shutter"
    return f"1/{round(1 / t)}s" if t < 1 else f"{t:g}s"


# --------------------------------------------------------------------------
# Groups: exact duplicates, bursts and near-duplicates
# --------------------------------------------------------------------------

@dataclass
class GroupConfig:
    reject_exact_duplicates: bool = True
    reject_near_duplicates: bool = False
    keep_per_group: int = 1
    burst_gap_seconds: float = 2.0
    burst_phash_max: int = 14
    near_duplicate_window_seconds: float = 60.0
    near_duplicate_phash_max: int = 6


def capture_time(a: Assessment) -> float | None:
    if not a.datetime_original:
        return None
    try:
        import datetime as dt
        base = dt.datetime.strptime(a.datetime_original, "%Y:%m:%d %H:%M:%S").timestamp()
    except ValueError:
        return None
    if a.subsec and a.subsec.isdigit():
        base += int(a.subsec) / (10 ** len(a.subsec))
    return base


def rank_score(a: Assessment, t: Thresholds) -> float:
    """Higher is better. Subject sharpness (faces' eyes when present), minus
    penalties for closed eyes and exposure failures."""
    faces = prominent_faces(a, 0.04)
    eye = [f["eye_detail_full"] for f in faces if f.get("eye_detail_full") is not None]
    detail = (sum(eye) / len(eye)) if eye else (a.detail_peak or 0.0)
    score = math.log10(max(detail, 1e-5))
    if faces:
        blinks = [_blink(f) for f in faces if f.get("blink_left") is not None]
        score -= 0.5 * sum(b >= t.eyes_closed_min for b in blinks) / max(len(blinks), 1)
    return score


def decide_groups(items: dict[str, Assessment], individual: dict[str, Decision],
                  t: Thresholds, gc: GroupConfig, done_keys: set[str], order: dict[str, str]) -> None:
    """Mutates `individual` decisions for keys still to be processed.

    items: key -> assessment, for pending photos *and* already processed ones
    (so a late burst frame is compared with frames already kept).
    done_keys: keys already in an output directory (never re-decided).
    order: key -> stable sort string (source path) for deterministic tie-breaks.
    """
    # Exact duplicates: identical bytes, or same camera + same shutter count + time.
    by_content: dict[tuple, list[str]] = {}
    for k, a in items.items():
        if a.sha256:
            by_content.setdefault(("sha", a.sha256), []).append(k)
        if a.shutter_count and a.camera and a.datetime_original:
            by_content.setdefault(("shot", a.camera, a.shutter_count, a.datetime_original), []).append(k)
    for (kind, *_), keys in by_content.items():
        keys = sorted(set(keys), key=lambda k: (k not in done_keys, order.get(k, k)))
        if len(keys) < 2:
            continue
        keeper = keys[0]
        for k in keys[1:]:
            if k in done_keys or k not in individual:
                continue
            what = "identical file" if kind == "sha" else "same exposure (camera shutter count)"
            individual[k].group = {"kind": "exact_duplicate", "of": keeper}
            if gc.reject_exact_duplicates:
                individual[k].reasons.append(Reason("exact_duplicate", f"{what} as {order.get(keeper, keeper)}",
                                                    {"duplicate_of": keeper}))
                individual[k].accept = False

    # Bursts / near-duplicates via union-find over time-adjacent, similar frames.
    timed = sorted(((capture_time(a), k) for k, a in items.items()
                    if a.phash and capture_time(a) is not None and a.ok),
                   key=lambda x: (x[0], items[x[1]].shutter_count or 0, order.get(x[1], x[1])))
    parent = {k: k for _, k in timed}
    kind: dict[str, str] = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, (ti, ki) in enumerate(timed):
        for tj, kj in timed[i + 1:]:
            if tj - ti > gc.near_duplicate_window_seconds:
                break
            ai, aj = items[ki], items[kj]
            if ai.camera != aj.camera:
                continue
            dist = hamming(int(ai.phash, 16), int(aj.phash, 16))
            link = None
            if tj - ti <= gc.burst_gap_seconds and dist <= gc.burst_phash_max:
                link = "burst"
            elif dist <= gc.near_duplicate_phash_max:
                link = "near_duplicate"
            if link:
                ri, rj = find(ki), find(kj)
                parent[rj] = ri
                kind[ri] = "burst" if link == "burst" and kind.get(ri, "burst") == "burst" \
                    and kind.get(rj, "burst") == "burst" else "near_duplicate"

    groups: dict[str, list[str]] = {}
    for _, k in timed:
        groups.setdefault(find(k), []).append(k)
    for root, members in groups.items():
        if len(members) < 2:
            continue
        gkind = kind.get(root, "burst")
        scores = {k: rank_score(items[k], t) for k in members}
        ranked = sorted(members, key=lambda k: (-scores[k], order.get(k, k)))
        best = scores[ranked[0]]
        gid = f"{gkind}:{order.get(ranked[0], ranked[0])}"
        for rank, k in enumerate(ranked, 1):
            if k in done_keys or k not in individual:
                continue
            dec = individual[k]
            if dec.group and dec.group.get("kind") == "exact_duplicate":
                continue
            dec.group = {"kind": gkind, "id": gid, "size": len(members), "rank": rank,
                         "score": round(scores[k], 3), "best_score": round(best, 3)}
            worse = best - scores[k] >= t.group_margin
            if gc.reject_near_duplicates and rank > gc.keep_per_group and worse and dec.accept:
                dec.reasons.append(Reason(f"{gkind}_not_best",
                    f"rank {rank}/{len(members)} in {gkind.replace('_', '-')} "
                    f"(score {scores[k]:.2f} vs best {best:.2f})",
                    {"rank": rank, "size": len(members), "score": scores[k], "best": best}))
                dec.accept = False
            elif rank > gc.keep_per_group:
                dec.notes.append(f"{gkind} rank {rank}/{len(members)}"
                                 + ("" if gc.reject_near_duplicates else " (near-duplicate rejection disabled)"))
