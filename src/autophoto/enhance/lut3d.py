"""Image-Adaptive 3D LUT (Zeng et al., TPAMI 2020) inference.

Reimplementation of the inference path of
https://github.com/HuiZeng/Image-Adaptive-3DLUT (Apache-2.0); weights are the
authors' FiveK models from that repository.

A tiny CNN looks at a 256x256 thumbnail and predicts 3 weights; the image-adaptive
LUT is the weighted sum of 3 learned 33^3 basis LUTs. The LUT is then applied
pointwise (trilinear) to the full-resolution image, so the prediction costs the
same for any resolution and the transform cannot add halos, noise or sharpening.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .safeload import load_state

DIM = 33


def _block(cin, cout, norm):
    layers = [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
    if norm:
        layers.append(nn.InstanceNorm2d(cout, affine=True))
    return layers


class Classifier(nn.Module):
    def __init__(self, paired: bool = True):
        super().__init__()
        self.model = nn.Sequential(
            nn.Upsample(size=(256, 256), mode="bilinear"),
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.InstanceNorm2d(16, affine=True),
            *_block(16, 32, paired), *_block(32, 64, paired), *_block(64, 128, paired),
            *_block(128, 128, False),
            *([nn.Dropout(p=0.5)] if paired else []),
            nn.Conv2d(128, 3, 8, padding=0),
        )

    def forward(self, x):
        return self.model(x)


class AdaptiveLUT:
    """Loads once; thread-safe for inference (no mutable state)."""

    def __init__(self, luts_path: Path, classifier_path: Path, paired: bool = True,
                 device: str = "cpu"):
        self.device = torch.device(device)
        luts = load_state(luts_path)
        self.basis = torch.stack([luts[str(i)]["LUT"].float() for i in range(3)])  # (3, 3, D, D, D)
        self.net = Classifier(paired)
        self.net.load_state_dict(load_state(classifier_path))
        self.net.eval().to(self.device)
        for prm in self.net.parameters():
            prm.requires_grad_(False)

    def predict(self, thumb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """thumb: HxWx3 float32 in [0,1] (~480 px long edge). Returns (LUT (3,D,D,D), weights)."""
        # inference_mode is per call: grad mode is thread-local and workers are threads.
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(thumb.transpose(2, 0, 1)))[None].to(self.device)
            w = self.net(x).squeeze().cpu()
            lut = torch.einsum("k,kcdhw->cdhw", w, self.basis)
            return lut.numpy(), w.numpy()


def apply_lut(lut: np.ndarray, img: np.ndarray, strength: float = 1.0, rows_per_chunk: int = 512,
              device: str = "cpu") -> np.ndarray:
    """Trilinear 3D LUT on an HxWx3 float32 [0,1] image, chunked to bound memory.
    LUT layout follows the reference CUDA kernel: lut[c, b, g, r]."""
    with torch.inference_mode():
        return _apply_lut(lut, img, strength, rows_per_chunk, torch.device(device))


def _apply_lut(lut, img, strength, rows_per_chunk, dev):
    t_lut = torch.from_numpy(np.ascontiguousarray(lut))[None].to(dev)  # (1,3,D,D,D) = N,C,Z(b),Y(g),X(r)
    out = np.empty_like(img, dtype=np.float32)
    for y in range(0, img.shape[0], rows_per_chunk):
        chunk = torch.from_numpy(np.ascontiguousarray(img[y:y + rows_per_chunk], dtype=np.float32)).to(dev)
        grid = (chunk.clamp(0, 1) * 2 - 1)[None, None]           # (1,1,h,w,3) with (x=r, y=g, z=b)
        res = F.grid_sample(t_lut, grid, mode="bilinear", padding_mode="border", align_corners=True)
        res = res[0, :, 0].permute(1, 2, 0)                      # (h,w,3)
        if strength != 1.0:
            res = chunk + strength * (res - chunk)
        out[y:y + rows_per_chunk] = res.clamp(0, 1).cpu().numpy()
    return out
