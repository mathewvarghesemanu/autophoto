"""Pipeline comparison: A = traditional RawTherapee development, B = A's sensor
processing + learned 3D LUT, C = B with optional semantic profile selection.

    autophoto compare --set eval/a6400_eval_set.csv --source-dir ~/Desktop/DCIM/100MSDCF \
        --out ~/autophoto-eval --pipelines A,B,C

Each pipeline runs in its own subprocess so peak memory (self + RawTherapee
children) is measured per pipeline. Outputs: full-resolution JPEGs (optional),
1600 px previews, 100 % crops, contact sheets per category, results JSON and a
Markdown summary. The metrics are objective proxies (clipping, crushing,
saturation, skin hue, noise, detail, consistency); they are not a substitute for
looking at the sheets.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..config import Config, load_config
from ..engine import RawTherapeeEngine
from ..metadata import ExifTool
from .core import EnhanceError, NeuralEnhancer
from .safeguards import image_stats, shrink

log = logging.getLogger(__name__)
PIPELINES = {"A": "traditional RawTherapee development (baseline)",
             "B": "RawTherapee neutral render + 3D LUT (default profile)",
             "C": "B + semantic profile selection (local VLM via Ollama)"}
PREVIEW_EDGE = 1600
CROP = 512


def read_rows(set_csv: Path, source_dir: Path) -> list[dict]:
    rows = []
    with open(set_csv, newline="") as f:
        for r in csv.DictReader(f):
            p = Path(r["file"])
            rows.append({"path": str(p if p.is_absolute() else source_dir / p), "stem": p.stem,
                         "categories": [c.strip() for c in r["categories"].split(";") if c.strip()],
                         "note": r.get("note", "")})
    return rows


def _faces(cfg: Config, rows: list[dict], out: Path, exiftool: ExifTool) -> dict:
    cache = out / "faces.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [r for r in rows if r["stem"] not in known]
    if todo:
        from ..quality.assess import assess
        from ..quality.faces import FaceAnalyzer
        fa = FaceAnalyzer(cfg.quality.models_dir, download=cfg.quality.download_models)
        for r in todo:
            p = Path(r["path"])
            a = assess(p, "raw", exiftool.read_one(p), fa, cfg.exiftool)
            known[r["stem"]] = [{"box": f["box"]} for f in (a.faces or []) if f.get("width_frac", 0) >= 0.03]
        cache.write_text(json.dumps(known))
    return known


def _read_jpeg(p: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def _save_views(img: np.ndarray, faces: list[dict], out: Path, pipeline: str, stem: str) -> None:
    (out / "previews" / pipeline).mkdir(parents=True, exist_ok=True)
    (out / "crops" / pipeline).mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    pv = shrink(u8.astype(np.float32), PREVIEW_EDGE).astype(np.uint8)
    Image.fromarray(pv).save(out / "previews" / pipeline / f"{stem}.jpg", quality=90)
    h, w = u8.shape[:2]
    if faces:
        x0, y0, x1, y1 = max(faces, key=lambda f: f["box"][2] - f["box"][0])["box"]
        cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    else:
        cx, cy = w / 2, h / 2
    xa = int(min(max(cx - CROP / 2, 0), w - CROP))
    ya = int(min(max(cy - CROP / 2, 0), h - CROP))
    Image.fromarray(u8[ya:ya + CROP, xa:xa + CROP]).save(out / "crops" / pipeline / f"{stem}.png")


def run(cfg: Config, rows: list[dict], pipeline: str, out: Path, keep_full: bool,
        enforce: bool = True) -> dict:
    exiftool = ExifTool(cfg.exiftool)
    engine = RawTherapeeEngine(cfg.engine)
    faces = _faces(cfg, rows, out, exiftool)
    semantic = None
    if pipeline == "C":
        from dataclasses import replace

        from .semantic import SemanticAnalyzer
        semantic = SemanticAnalyzer(replace(cfg.enhancement.semantic, select_profile=True))
    enh = NeuralEnhancer(cfg.enhancement, semantic) if pipeline in ("B", "C") else None
    if enh is not None and not enforce:
        enh.sg_enforce = False
    full_dir = out / "full" / pipeline
    full_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for r in rows:
        src = Path(r["path"])
        md = exiftool.read_one(src)
        target = full_dir / f"{r['stem']}.jpg"
        rec = {"stem": r["stem"], "categories": r["categories"], "iso": md.iso if md else None}
        t0 = time.time()
        img = None
        if enh is not None:
            try:
                res = enh.develop(engine, src, md, target, cfg.jpeg_quality, faces=faces.get(r["stem"]))
                rec.update(pipeline=res.pipeline, profile=res.profile, lut_weights=res.lut_weights,
                           timings=res.timings, semantic=res.semantic, stats_neutral=res.stats_in,
                           violations=getattr(res, "violations", []))
            except EnhanceError as e:
                rec.update(fallback=str(e), profile=e.detail.get("profile"), semantic=e.detail.get("semantic"),
                           stats_neutral=e.detail.get("stats_in"))
                base = out / "full" / "A" / f"{r['stem']}.jpg"
                if base.exists():
                    shutil.copyfile(base, target)
                else:
                    engine.develop(src, target, md, "raw", cfg.jpeg_quality)
        else:
            engine.develop(src, target, md, "raw", cfg.jpeg_quality)
            rec["timings"] = {"total_s": time.time() - t0}
        rec["wall_s"] = time.time() - t0
        img = _read_jpeg(target)
        rec["stats"] = image_stats(shrink(img), faces.get(r["stem"]))
        _save_views(img, faces.get(r["stem"]) or [], out, pipeline, r["stem"])
        del img
        if not keep_full and pipeline != "A":
            target.unlink(missing_ok=True)
        records.append(rec)
        log.info("%s %s %.1fs %s", pipeline, r["stem"], rec["wall_s"], rec.get("fallback") or rec.get("profile") or "")
    ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    result = {"pipeline": pipeline, "description": PIPELINES[pipeline], "records": records,
              "peak_rss_mb": round(ru_self / 2**20, 1), "peak_child_rss_mb": round(ru_child / 2**20, 1)}
    (out / f"results_{pipeline}.json").write_text(json.dumps(result, indent=1))
    return result


# ---------------------------------------------------------------------- report

def _sheet(out: Path, stems: list[str], pipelines: list[str], kind: str, dest: Path, width: int,
           labels: dict[str, dict[str, str]]) -> None:
    ims = [[Image.open(out / kind / p / f"{s}.{'jpg' if kind == 'previews' else 'png'}") for p in pipelines]
           for s in stems]
    h = max(round(width * im.height / im.width) for row in ims for im in row)
    sheet = Image.new("RGB", (width * len(pipelines), 18 + len(stems) * (h + 30)), "white")
    d = ImageDraw.Draw(sheet)
    for j, p in enumerate(pipelines):
        d.text((j * width + 4, 3), f"{p}: {PIPELINES[p]}", fill="black")
    for i, row in enumerate(ims):
        y = 18 + i * (h + 30)
        for j, im in enumerate(row):
            im = im.copy()
            im.thumbnail((width, h))
            sheet.paste(im, (j * width, y))
            d.text((j * width + 4, y + h + 2), labels[pipelines[j]].get(stems[i], "")[:90], fill="black")
        d.text((4, y + h + 15), stems[i], fill="gray")
    sheet.save(dest, quality=88)


def _agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    return f"{statistics.median(vals):.3g} (max {max(vals):.3g})"


def report(out: Path, pipelines: list[str]) -> str:
    res = {p: json.loads((out / f"results_{p}.json").read_text()) for p in pipelines
           if (out / f"results_{p}.json").exists()}
    pipelines = list(res)
    recs = {p: {r["stem"]: r for r in res[p]["records"]} for p in pipelines}
    stems = list(recs[pipelines[0]])
    labels = {}
    for p in pipelines:
        labels[p] = {}
        for s, r in recs[p].items():
            if r.get("fallback"):
                labels[p][s] = "FALLBACK " + r["fallback"]
            elif r.get("profile"):
                labels[p][s] = f"profile {r['profile']}" + (f" | {r['semantic']['scene']}/{r['semantic']['lighting']}"
                                                         if r.get("semantic") else "")
    cats = sorted({c for r in recs[pipelines[0]].values() for c in r["categories"]})
    (out / "sheets").mkdir(exist_ok=True)
    for c in cats:
        members = [s for s in stems if c in recs[pipelines[0]][s]["categories"]]
        _sheet(out, members, pipelines, "previews", out / "sheets" / f"{c}.jpg", 560, labels)
    for i in range(0, len(stems), 7):
        _sheet(out, stems[i:i + 7], pipelines, "crops", out / "sheets" / f"crops_{i // 7 + 1}.jpg", 512, labels)

    lines = ["# Pipeline comparison", "", "| | " + " | ".join(f"{p}" for p in pipelines) + " |",
             "|---|" + "---|" * len(pipelines)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(p) for p in pipelines) + " |")

    def stat(key, sub=None):
        def f(p):
            vals = []
            for r in recs[p].values():
                v = r["stats"].get(key)
                if sub is not None:
                    v = None if v is None else v[sub]
                vals.append(v)
            return _agg(vals)
        return f
    row("photos", lambda p: str(len(recs[p])))
    row("fallbacks to A", lambda p: str(sum(1 for r in recs[p].values() if r.get("fallback"))) if p != "A" else "-")
    row("highlight clip fraction, median (max)", stat("clip_fraction"))
    row("crushed shadow fraction (L*<2)", stat("crush_fraction"))
    row("mean chroma C*", stat("chroma_mean"))
    row("chroma p99", stat("chroma_p99"))
    row("skin hue deg (faces)", stat("skin", "hue"))
    row("skin chroma (faces)", stat("skin", "chroma"))
    row("noise sigma (L/100 at 1500 px)", stat("noise_sigma"))
    row("detail (Laplacian var at 1500 px)", stat("detail"))
    row("global contrast std(L*)", stat("std_L"))

    def neutral_cast(p):
        vals = [float(np.hypot(*r["stats"]["neutral_ab"])) for r in recs[p].values() if r["stats"].get("neutral_ab")]
        return _agg(vals)
    row("cast of bright near-neutrals |a*b*|", neutral_cast)

    def consistency(p):
        burst = [r for r in recs[p].values() if "burst" in r["categories"]]
        if len(burst) < 2:
            return "n/a"
        L = [r["stats"]["mean_L"] for r in burst]
        C = [r["stats"]["chroma_mean"] for r in burst]
        return f"sd L* {statistics.pstdev(L):.2f}, sd C* {statistics.pstdev(C):.2f}"
    row("burst consistency (4 frames)", consistency)

    def lat(p, key="wall_s"):
        v = [r.get(key) for r in recs[p].values() if r.get(key) is not None and not r.get("fallback")]
        return f"{statistics.mean(v):.2f} s (max {max(v):.2f})" if v else "n/a"
    row("latency per photo (wall, non-fallback)", lat)

    def part(key):
        def f(p):
            v = [r["timings"].get(key) for r in recs[p].values() if r.get("timings") and key in r["timings"]]
            return f"{statistics.mean(v):.2f} s" if v else "-"
        return f
    for k in ("render_s", "semantic_s", "predict_s", "apply_s", "encode_s"):
        row(f"  {k}", part(k))
    row("peak RSS python / RawTherapee",
        lambda p: f"{res[p]['peak_rss_mb']:.0f} / {res[p]['peak_child_rss_mb']:.0f} MB")

    if "C" in recs:
        lines += ["", "## Semantic analysis (C)", "", "| photo | scene | lighting | profile | caption |",
                  "|---|---|---|---|---|"]
        for s, r in recs["C"].items():
            sm = r.get("semantic") or {}
            lines.append(f"| {s} | {sm.get('scene', '-')} | {sm.get('lighting', '-')} | "
                         f"{r.get('profile') or sm.get('recommended_profile', '-')} | "
                         f"{sm.get('caption', 'unavailable')} |")
    for p in pipelines:
        fb = [(s, r["fallback"]) for s, r in recs[p].items() if r.get("fallback")]
        if fb:
            lines += ["", f"## Fallbacks in {p}", ""] + [f"- {s}: {why}" for s, why in fb]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    return text


def compare(cfg_path: str | None, set_csv: Path, source_dir: Path, out: Path, pipelines: list[str],
            keep_full: bool, enforce: bool) -> str:
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for p in pipelines:
        cmd = [sys.executable, "-m", "autophoto.enhance.evaluate", "run", "--pipeline", p,
               "--set", str(set_csv), "--source-dir", str(source_dir), "--out", str(out)]
        if cfg_path:
            cmd += ["--config", cfg_path]
        if keep_full:
            cmd.append("--keep-full")
        if not enforce:
            cmd.append("--no-safeguards")
        log.info("running pipeline %s", p)
        subprocess.run(cmd, check=True)
    return report(out, pipelines)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="autophoto.enhance.evaluate")
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--pipeline", choices=list(PIPELINES))
    ap.add_argument("--set", type=Path)
    ap.add_argument("--source-dir", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", help="required for run")
    ap.add_argument("--keep-full", action="store_true")
    ap.add_argument("--no-safeguards", action="store_true")
    ap.add_argument("--pipelines", default="A,B,C")
    a = ap.parse_args(argv)
    a.out = a.out.expanduser().resolve()   # RawTherapee needs absolute output paths
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "report":
        print(report(a.out, a.pipelines.split(",")))
        return 0
    if not a.config:
        ap.error("run needs --config")
    cfg = load_config(a.config)
    run(cfg, read_rows(a.set, a.source_dir.expanduser()), a.pipeline, a.out, a.keep_full, not a.no_safeguards)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
