"""Culling regression on real Sony A6400 frames (skipped without the samples).

Labels in tests/data/a6400_visual_labels.csv were assigned during development by
inspecting 100 % crops; they are not the photographer's own judgement.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from autophoto.config import QualityConfig
from autophoto.quality.harness import assess_paths, evaluate, read_labels

from .conftest import EXIFTOOL, MODELS_CACHE, SAMPLE_ARW_DIR, needs_exiftool

LABELS = Path(__file__).parent / "data" / "a6400_visual_labels.csv"


def available():
    with open(LABELS) as f:
        return SAMPLE_ARW_DIR.is_dir() and all((SAMPLE_ARW_DIR / r["path"]).exists() for r in csv.DictReader(f))


pytestmark = [needs_exiftool, pytest.mark.skipif(not available(), reason="A6400 samples not available")]


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    csv_path = tmp_path_factory.mktemp("labels") / "labels.csv"
    with open(LABELS) as f, open(csv_path, "w") as out:
        rows = list(csv.DictReader(f))
        w = csv.DictWriter(out, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({**r, "path": str(SAMPLE_ARW_DIR / r["path"])})
    labels = read_labels(csv_path)
    q = QualityConfig(models_dir=MODELS_CACHE)
    items = assess_paths([lab.path for lab in labels], q, EXIFTOOL)
    return {s: evaluate(labels, items, q, s) for s in ("conservative", "balanced", "aggressive")}


def test_conservative_never_rejects_a_keeper(reports):
    assert reports["conservative"].false_rejections == []


def test_balanced_never_rejects_a_keeper(reports):
    assert reports["balanced"].false_rejections == []


def test_accidental_frame_rejected_at_every_level(reports):
    for rep in reports.values():
        assert not any(lab.category == "accidental_blur" for lab, _ in rep.false_acceptances)


def test_aggressive_keeps_intentional_styles(reports):
    protected = {"bokeh", "night_stars", "long_exposure", "portrait_sharp", "high_iso", "night"}
    assert not [lab.path.name for lab, _ in reports["aggressive"].false_rejections
                if lab.category in protected]


def test_print_report(reports, capsys):
    for rep in reports.values():
        print(rep.render())
