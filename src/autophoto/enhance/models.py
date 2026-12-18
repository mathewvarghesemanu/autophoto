"""Registry of enhancement models: pinned sources, licences and domains.

Only models that passed evaluation are registered (see README, "Phase 3").
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_LUT3D = "https://raw.githubusercontent.com/HuiZeng/Image-Adaptive-3DLUT/b491f6df64a588864739a157db271e5c848e1805"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    version: str                 # bump when weights or the inference code change
    kind: str                    # "lut3d"
    files: tuple[ModelFile, ...]
    licence: str
    dataset: str
    input_domain: str
    paired: bool = True


MODELS: dict[str, ModelSpec] = {
    "lut3d_fivek_srgb": ModelSpec(
        key="lut3d_fivek_srgb", version="1", kind="lut3d",
        files=(ModelFile("lut3d_fivek_srgb_LUTs.pth", f"{_LUT3D}/pretrained_models/sRGB/LUTs.pth",
                         "c1bb2bc4b7239c1a7e96159f5923123ba796b1fceb0b8c3132b423ea825b821a"),
               ModelFile("lut3d_fivek_srgb_classifier.pth", f"{_LUT3D}/pretrained_models/sRGB/classifier.pth",
                         "bae9865395625ecae58cfe86147e521093bb1e29e7b2544e02adb238b8035021")),
        licence="Apache-2.0 (code and weights, HuiZeng/Image-Adaptive-3DLUT)",
        dataset="MIT-Adobe FiveK, Expert C targets, paired, 480p",
        input_domain="developed, display-referred sRGB (FiveK 'as shot' renders)",
    ),
}


class ModelUnavailable(RuntimeError):
    pass


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_files(spec: ModelSpec, models_dir: Path, download: bool) -> list[Path]:
    """Return local paths of the model's files, downloading and verifying if allowed."""
    models_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for mf in spec.files:
        p = models_dir / mf.name
        if p.exists() and _sha256(p) == mf.sha256:
            out.append(p)
            continue
        if not download:
            raise ModelUnavailable(f"{p} missing or wrong checksum and downloads are disabled")
        tmp = p.with_suffix(p.suffix + ".part")
        log.info("downloading %s", mf.url)
        try:
            with urllib.request.urlopen(mf.url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise ModelUnavailable(f"download of {mf.name} failed: {e}") from e
        if _sha256(tmp) != mf.sha256:
            tmp.unlink(missing_ok=True)
            raise ModelUnavailable(f"checksum mismatch for {mf.name}")
        tmp.replace(p)
        out.append(p)
    return out
