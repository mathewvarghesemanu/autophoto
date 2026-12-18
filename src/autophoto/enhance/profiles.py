"""Validated enhancement profiles.

A profile only scales and masks the learned transform; it never introduces new
tone curves, exposure values, noise reduction or sharpening. `baseline` means
"use the traditional RawTherapee development for this photograph".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Profile:
    name: str
    strength: float = 1.0        # blend of the learned transform: 0 = neutral render, 1 = full
    shadow_protect: float = 0.0  # 0..1: keep the neutral render in the darkest tones (night/dark styles)
    skin_protect: float = 0.0    # 0..1: reduce the transform on skin-coloured pixels
    baseline: bool = False       # bypass learned enhancement entirely
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# Evaluated on eval/a6400_eval_set.csv (README, Phase 3). Without shadow protection
# the FiveK Expert-C LUT pushes a median 13 % of pixels below L*=2 (A: 2 %), so
# every profile except `deep` keeps the darkest tones from the neutral render.
# A skin-protecting "portrait" profile was evaluated and dropped: blending skin
# towards the (desaturated) neutral render made faces greyer than both A and B.
# `skin_protect` remains available for user-defined profiles.
BUILTIN: dict[str, Profile] = {p.name: p for p in (
    Profile("natural", 1.0, shadow_protect=1.0,
            description="learned FiveK Expert-C tone and colour; darkest tones kept from the neutral render"),
    Profile("subtle", 0.6, shadow_protect=1.0, description="60 % of the learned transform"),
    Profile("deep", 1.0, description="full learned transform including deep blacks (high-contrast look)"),
    Profile("baseline", baseline=True, description="traditional automatic development, no learned model"),
)}


def resolve_profiles(overrides: dict | None) -> dict[str, Profile]:
    """Built-in profiles plus user-defined/overridden ones from the config."""
    out = dict(BUILTIN)
    names = {f.name for f in fields(Profile)} - {"name"}
    for name, params in (overrides or {}).items():
        params = dict(params or {})
        unknown = set(params) - names
        if unknown:
            raise ProfileError(f"profile {name!r}: unknown parameters {sorted(unknown)}")
        base = out.get(name, Profile(name))
        p = Profile(**{**asdict(base), **params, "name": name})
        for k in ("strength", "shadow_protect", "skin_protect"):
            if not 0.0 <= float(getattr(p, k)) <= 1.0:
                raise ProfileError(f"profile {name!r}: {k} must be within 0..1")
        out[name] = p
    return out
