"""Extension points for later phases.

Phase 2 (quality assessment / culling) lives in `autophoto.quality` and
`autophoto.culling` and runs *before* development.

Phase 3 (neural enhancement) plugs in here: enhancers run on the developed JPEG
before validation and publishing. Phase 2 ships none.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .identity import SourcePhoto
from .metadata import Metadata


class Enhancer(Protocol):
    """Transforms a developed JPEG in place (must keep it a valid sRGB JPEG)."""

    name: str

    def enhance(self, photo: SourcePhoto, developed_jpeg: Path, md: Metadata | None) -> None: ...
