"""Optional scene understanding with a local vision-language model via Ollama.

The model only labels the scene and *selects* one of the validated profiles; its
answer is constrained by a JSON schema with enumerated values and checked again
here. It never supplies tone curves, exposure, noise reduction or sharpening
values. Any failure (Ollama not running, timeout, malformed answer) returns None
and the default profile is used.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from ..config import SemanticConfig
from ..metadata import Metadata

log = logging.getLogger(__name__)

SCENES = ["portrait", "group", "indoor", "landscape", "architecture", "night_street", "night_sky",
          "food", "object", "event", "other"]
LIGHTING = ["daylight", "golden_hour", "blue_hour", "overcast", "night", "tungsten", "mixed",
            "backlit", "flash", "low_light", "other"]

PROFILE_GUIDE = {
    "natural": "default learned edit for ordinary photographs, indoor or outdoor, day or night",
    "subtle": "the photograph already looks finished or has delicate pastel colours; edit lightly",
    "deep": "bold, high-contrast scene where deep blacks look intended (graphic light against dark)",
    "baseline": "intentional effect a learned edit could damage: star field, long-exposure light trails, "
                "deliberate silhouette or deliberately unusual colour",
}

PROMPT = """You are helping an automatic photo editor. Look at the photograph and answer in JSON.
Describe only what you see. Choose recommended_profile from this list:
{guide}
Camera data: {camera}."""


class SemanticAnalyzer:
    def __init__(self, cfg: SemanticConfig):
        self.cfg = cfg
        self._down_until = 0.0

    def schema(self, profiles: list[str]) -> dict:
        return {
            "type": "object",
            "properties": {
                "scene": {"type": "string", "enum": SCENES},
                "lighting": {"type": "string", "enum": LIGHTING},
                "primary_subject": {"type": "string"},
                "intentional_bokeh": {"type": "boolean"},
                "intentional_dark_mood": {"type": "boolean"},
                "preserve_skin_tones": {"type": "boolean"},
                "recommended_profile": {"type": "string", "enum": profiles},
                "caption": {"type": "string"},
            },
            "required": ["scene", "lighting", "primary_subject", "intentional_bokeh",
                         "intentional_dark_mood", "preserve_skin_tones", "recommended_profile", "caption"],
        }

    def analyze(self, rgb: np.ndarray, md: Metadata | None, profiles: list[str]) -> dict | None:
        if time.time() < self._down_until:
            return None
        guide = "\n".join(f"- {p}: {PROFILE_GUIDE.get(p, 'user-defined profile')}" for p in profiles)
        cam = "unknown"
        if md:
            cam = f"ISO {md.iso}, exposure {md.exposure_time} s, f/{md.fnumber}, {md.focal_length} mm"
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        im.thumbnail((self.cfg.preview_edge, self.cfg.preview_edge))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        body = {
            "model": self.cfg.model, "stream": False, "think": False,
            "format": self.schema(profiles),
            "options": {"temperature": 0, "seed": 0},
            "messages": [{"role": "user", "content": PROMPT.format(guide=guide, camera=cam),
                          "images": [base64.b64encode(buf.getvalue()).decode()]}],
        }
        req = urllib.request.Request(f"{self.cfg.ollama_url.rstrip('/')}/api/chat",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_seconds) as r:
                reply = json.loads(r.read())
            ctx = json.loads(reply["message"]["content"])
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
            log.warning("semantic analysis unavailable (%s); using default profile", e)
            if isinstance(e, (urllib.error.URLError, ConnectionError)):
                self._down_until = time.time() + 300
            return None
        if not isinstance(ctx, dict) or ctx.get("recommended_profile") not in profiles:
            log.warning("semantic analysis returned an invalid answer; using default profile")
            return None
        ctx["latency_s"] = round(time.time() - t0, 2)
        ctx["model"] = self.cfg.model
        return ctx
