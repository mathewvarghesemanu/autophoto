# autophoto — Phases 1–3

autophoto is a local, unattended RAW development pipeline for macOS on Apple Silicon. It watches folders for new photographs and develops each RAW once, using RawTherapee's automatic tools. The results go to `Images Edited` as full-resolution sRGB JPEGs at quality 95 with the original metadata. Originals are never modified, moved or deleted.

Phase 2 adds **culling** before development. Photographs with strong evidence of a technical failure are copied unmodified, in their original format, to `Images Rejected` with an XMP sidecar that gives the reasons. These failures are: nothing in focus, camera shake, missed focus on the main face, closed eyes, black or blown frames, exact duplicates, and (optionally) the weaker frames of a burst. Everything else is developed. When in doubt, the photo is kept.

Phase 3 adds **learned enhancement** for RAW files. RawTherapee does the sensor-level work once, producing a neutral render. A small image-adaptive 3D LUT trained on the MIT-Adobe FiveK retouching dataset then sets tone and colour. Safeguards check every result; if a check fails, or anything goes wrong, the traditional Phase 1 development is used instead. An optional local vision-language model (Gemma via Ollama) can choose between validated profiles, but it measurably did not help, so it is off by default.

## Install

```bash
brew install exiftool
brew install --cask rawtherapee        # 5.13, universal binary (native arm64)
cd "auto photo"
uv sync --extra neural                 # Python 3.12 venv + pyyaml, watchdog, pillow, rawpy, opencv, mediapipe, torch
                                       # (plain `uv sync` omits torch: photos then get the traditional development)
# optional, for semantic profile selection only: Ollama + `ollama pull gemma4`
mkdir -p ~/.config/autophoto
cp config.example.yaml ~/.config/autophoto/config.yaml   # then edit sources/output_root
uv run autophoto status                # checks tools and paths
```

## Commands

| Command | Purpose |
|---|---|
| `autophoto scan` | Process everything new once. Waits for in-progress copies (`--no-wait`, `--max-wait N`), then exits. |
| `autophoto scan --dry-run` | Show what would be developed, rejected (with reasons) or skipped. Writes nothing to the outputs. |
| `autophoto watch` | Run as a daemon: FSEvents trigger, periodic reconciliation, retries. |
| `autophoto status` | Show the daemon state, job counts, edited/rejected counts, top rejection reasons, failures with reasons, and average time. |
| `autophoto reprocess PATH…` / `--failed` / `--all` [`--keep`] [`--dry-run`] | Process again. Culling is re-run; `--keep` overrides a rejection and develops the photo. The old output and sidecar are replaced. |
| `autophoto reprocess --outdated` [`--profile NAME`] [`--dry-run`] | Re-develop RAWs that were made by a different pipeline, model or profile than the one configured now. This is the only way a new model reaches old photos. `--profile` forces a profile (`baseline` = traditional) for the chosen photos. |
| `autophoto compare --set CSV --source-dir DIR --out DIR [--pipelines A,B,C]` | Compare the pipelines: contact sheets, 100 % crops, metrics, latency and memory. |
| `autophoto assess PATH…` [`--strictness all\|conservative\|balanced\|aggressive`] [`--json F`] [`--verbose-reasons`] | Measure any files or folders and show the decision at each strictness. Never writes outputs. |
| `autophoto evaluate LABELS.csv` [`--strictness …`] | False-rejection and false-acceptance rates against your labels, per category. |
| `autophoto rebuild-index` | Delete the journal and rebuild it from metadata in the output files. |
| `autophoto install-launchd [--load]` / `uninstall-launchd` | User LaunchAgent that runs `watch`. |

Run these with `uv run autophoto …` or `.venv/bin/autophoto …`. Global options are `-c CONFIG` and `-v`.

### launchd

```bash
uv run autophoto install-launchd --load
```

This writes `~/Library/LaunchAgents/local.autophoto.watch.plist`, which runs the venv's Python directly:

- `KeepAlive` restarts the agent after a crash, but not after a clean stop.
- On logout, SIGTERM lets in-flight work finish (`ExitTimeOut` is 120 s).
- Logs go to `state_dir/logs/`.

**macOS privacy:** a launchd agent that reads `~/Desktop`, `~/Documents`, `~/Downloads` or removable volumes needs **Full Disk Access** for the Python binary. Get its real path with `.venv/bin/python -c 'import sys,os;print(os.path.realpath(sys.executable))'`. Without that access, macOS hides the files and the scan finds nothing. A source under `~/Pictures` also needs permission.

## How it works

```
scanner ──► metadata (ExifTool) ──► identity ──► journal (SQLite) ──► queue/workers
                                                                      │
   watcher (FSEvents + reconcile) ─ triggers ─┘     integrity gate ◄──┘
                                                         │
                       RawTherapee engine ──► exporter (metadata, validate, atomic publish)
                                                         │
                         [Phase 2 QualityAssessor] [Phase 3 Enhancer]   ← extensions.py
```

| Module | Responsibility |
|---|---|
| `config.py` | YAML → typed config and validation (a source inside an output directory is an error) |
| `scanner.py` | Recursive walk. Prunes output directories, hidden files, `._*` files and partial-download names. Classifies RAW/JPEG/video and runs the settle check. `OutputIndex` lists the photographs present in both output directories. |
| `metadata.py` | Batch ExifTool reads, the `-validate` integrity check, and the metadata transfer to outputs |
| `identity.py` | Composite keys, hashing, RAW-over-JPEG selection, and recovering keys from outputs |
| `journal.py` | SQLite (WAL) source cache, output cache, and job states with attempts and backoff |
| `engine.py` | `DevelopEngine` protocol and `RawTherapeeEngine` (generated `.pp3` profiles) |
| `exporter.py` | Collision-safe naming, validation, no-clobber atomic publish, and temp cleanup |
| `pipeline.py` | Plan → enqueue → thread pool; retries, crash recovery, disk-space guard, instance lock |
| `watcher.py` | The watch loop |
| `launchd.py` | The LaunchAgent plist |
| `extensions.py` | Phase 2/3 interfaces (`QualityAssessor`, `Enhancer`) and the pass-through `AcceptAll` |

### Identity

- **Key:** `exif:<stem, lowercased>|<DateTimeOriginal>|<SubSecTimeOriginal>`. The extension is not part of the key, so `X.ARW` and `X.JPG` from RAW+JPEG mode share one key, and the RAW wins.
- **No DateTimeOriginal:** the key is `sha256:<hash of the file>`. Path, size, mtime and hash are stored in `source_files`, so a file is hashed only once.
- **JPEG without EXIF:** if a RAW with the same stem is in the same folder, the JPEG is treated as that RAW's sibling and skipped.
- **Outputs:** each output carries `XMP-dc:Identifier = autophoto:v1:<key>` and `XMP-xmpMM:PreservedFileName`. The index is therefore rebuilt from the output files themselves.
- **Outputs without an identifier** (for example, made by another tool): the key is rebuilt from the file name and DateTimeOriginal.
- **Already processed:** a photograph whose key is present in *either* output directory is skipped. Moving a file to `Images Rejected` by hand works. Deleting an output from both directories makes it develop again.
- **Collisions:** when a name is taken by a different photograph, the output becomes `name-2.jpg`, `name-3.jpg`, and so on. This covers counter wrap and unrelated existing files. Publishing uses `os.link`, which never overwrites a file that appears meanwhile. With more than one source, outputs are prefixed with the source folder's name.

### Reliability

- **Transfer completion:** a file counts as fully copied once `max(mtime, ctime)` is older than `settle_seconds`. ctime changes on every write and cannot be back-dated, so copiers that preserve mtime (Finder, `cp -p`, rsync) are still detected. Size and mtime are checked again just before processing.
- **Integrity gate:** RawTherapee 5.13 renders a half-copied ARW without complaint (exit 0, with a partly black image). Each source therefore first goes through `exiftool -validate`, which flags strips past the end of the file, bad IFDs and similar damage. JPEG sources are also fully decoded. All 131 real A6400 files pass the gate, and truncated copies are caught.
- **Atomic output:** the pipeline renders to `.autophoto-tmp-*`, transfers metadata, then validates: a full decode, size against the source, ICC profile present, identity and capture time match, Orientation=1. It then fsyncs and links into place, and only then records the job as done.
- **Retries:** backoff doubles after each failed attempt. After `max_attempts` the job is `failed`. A failed job is retried automatically if the source file changes (a redone copy). Low disk space and ENOSPC defer work without using up attempts.
- **Crash recovery:** at startup, jobs left `processing` are queued again and stray temp files are deleted. This is tested by SIGKILLing a running `scan`.
- **Idempotent:** a lock file allows only one instance (`scan` exits 3 while `watch` runs). Repeated runs do nothing.

### Development profile (RawTherapee 5.13)

Each photograph gets a partial `.pp3` layered on RawTherapee's *neutral* defaults, so your RawTherapee GUI preferences have no effect.

| Step | RawTherapee tool |
|---|---|
| Demosaic | AMaZE; LMMSE above ISO 6400 |
| Exposure + tone mapping | Auto-matched tone curve (`HistogramMatching`), which fits the RAW to the camera's own JPEG rendering |
| White balance | As shot (`white_balance: auto` uses temperature-correlation auto WB) |
| Highlights / shadows | Highlight reconstruction (color propagation); Shadows & Highlights at 15/15 |
| Color | Auto-matched camera profile, which uses the bundled `SONY ILCE-6400.dcp` with its look table and hue/sat map; Rec2020 working space; RTv4_sRGB output |
| Lens | lensfun auto (distortion + vignetting); lateral CA removed on raw data |
| Noise | ISO ≤400: none; ≤1600: luma 10; ≤6400: luma 25; above: luma 45 + median. Chroma is automatic throughout. |
| Sharpening | Capture sharpening with automatic radius and contrast |

Verified on the A6400 + Sigma 30mm F1.4 DC DN samples:

- **Lens match:** lensfun auto-detection gives pixel-identical output to a manually selected lens. Corner brightness rose from 10.1 to 18.5 (vignetting removed).
- **Rotation:** portrait files come out rotated in the pixels (4016×6016) with Orientation=1.

To change the look, put partial `.pp3` files in `engine.extra_profiles`. They are applied last.

## Culling (Phase 2)

### Flow

1. **Scan**, as in Phase 1. Identity matching covers both output folders. `Images Rejected` holds original-format copies: each is identified by its sidecar's `dc:identifier`, by its own EXIF, or by its SHA-256 when it has no EXIF. `rebuild-index` therefore restores rejections too.
2. **Assess**, before the expensive development step, in parallel (`quality.workers`). Results are cached in the journal (`assessments` table, keyed by identity, invalidated by file fingerprint or algorithm version).
   - **Analysis image:** a LibRaw half-size decode, 3012×2012, about 0.19 s. The embedded preview is used only if LibRaw fails, and the preview is cropped to 16:9.
   - **Full-resolution check:** the sharpest regions and each face's eye band are re-measured on a full-resolution crop demosaiced from the raw mosaic.
3. **Decide:**
   - First, individual rules with protections.
   - Then group rules over the batch plus already-processed neighbours (same camera, nearby timestamps, matching hashes).
   - Decisions are stored as JSON with structured reasons, evidence and protections.
4. **Process:**
   - *Accepted* → RawTherapee → `Images Edited`, exactly as in Phase 1.
   - *Rejected*: the original is copied to a temporary file in the destination folder (with `copystat`). The copy is checked byte-for-byte by SHA-256 against the source, renamed atomically, and then the `<name>.ARW.xmp` sidecar is written (Rating −1, Label "Rejected", reasons). Only then is the photo marked done (`outcome=rejected`). If the copy fails or does not verify, the photo is retried like any failed job and never marked processed.

### What is measured

| Signal | Method | Why this one |
|---|---|---|
| Detail / focus | Per-tile (128 px at 3000 px) Laplacian energy. Noise is subtracted (Immerkær σ, plus a per-tile Haar MAD for shadow noise), then normalised by tile contrast². "Peak" = mean of the 3 sharpest tiles, so a sharp subject on a blurred background scores as sharp. | Separated sharp from blurred versions of the same 30 real frames with AUC 1.000 (Gaussian σ3 and σ6) and 0.973 (25 px motion). An edge-width metric tried first reached only 0.74 on real frames. Normalising by contrast makes it exposure-independent. |
| Full-res confirmation | The same metric on overlapping 64 px sub-tiles of full-resolution crops of the top tiles. Returns *unknown*, not *blurred*, on dim or flat crops. | Half-size images hide slight softness and show detail that 100 % does not. No sharpness rejection happens without this confirmation. |
| Camera shake | Directional second-derivative ratio (weakest / strongest direction) over the sharpest tiles, combined with the reciprocal shutter rule from EXIF (1 / 35 mm focal length). | A linear smear is directional, and defocus is not. The shutter rule stops fast-shutter subject motion from being called shake. |
| Faces | **YuNet** (OpenCV Zoo, MIT, 230 KB ONNX) for detection. **MediaPipe FaceLandmarker** (Apache-2.0, 3.6 MB) blendshapes `eyeBlinkLeft/Right` for closed eyes. Eye-band detail is measured at full resolution. A frontal estimate comes from the nose offset. | Both run on CPU in about 60 ms + 10 ms per face, with pinned SHA-256 downloads. |
| Exposure | Raw-domain: clipped fraction; p99.99 after 4×4 max-pooling, in EV below clipping (keeps stars). JPEG: rendered p99.9 / clipped fraction. | Judging the raw data, not a rendering, means "dark but recoverable" is kept. |
| Duplicates / bursts | SHA-256 for exact duplicates. Camera serial + shutter count + timestamp for the same capture stored twice. 64-bit DCT pHash + capture time + same camera for bursts (≤ 2 s apart, Hamming ≤ 14) and near-duplicates (≤ 60 s, Hamming ≤ 6), grouped with union-find. | Cheap and deterministic. Time plus same camera stops similar-looking photos from unrelated scenes from being grouped. |

**Rejected candidates:**
- **DINOv2 and other embeddings** for near-duplicates: pHash plus time already separated every burst in the sample. Torch is about 1 GB and there was no headroom on disk.
- **MUSIQ and MANIQA** aesthetic/IQA models: the spec forbids rejecting on aesthetics alone, and their scores mix aesthetics with defects. Each needs torch, so they were left out.
- **FFT** high-frequency ratio and **Tenengrad**: not adopted. Both are gradient/high-frequency energy measures like the Laplacian and need the same noise and contrast correction. The corrected Laplacian already separated the synthetic blur. They were not benchmarked separately.

No vision-language model or generative AI is used.

### Protections (each one vetoes all sharpness rules)

- A face whose full-resolution eye detail is ≥ `sharp_face_eye_min`. This covers subject-sharp bokeh portraits.
- Exposure ≥ `long_exposure_s`. This covers intentional motion blur, light trails and night exposures.
- Face analysis unavailable (model download or initialisation failed, or the model crashed).
- Only the embedded preview was readable.
- No measurable detail at all (flat frame).
- Full-resolution confirmation unavailable.

Dark frames (rendered p99.9 < 0.35) are never judged more strictly than conservative, because quantisation lowers the measured detail. If an eye measurement is dominated by noise (SNR < 0.25), it counts as *unknown*, not soft. A crash anywhere in assessment means the photo is kept and developed. Aesthetic judgements are never made.

### Strictness

| | conservative (default) | balanced | aggressive |
|---|---|---|---|
| Out of focus (half / full-res detail below) | 0.0012 / 0.0030 | 0.0020 / 0.0035 | 0.0040 / 0.0060 |
| Camera shake (detail, direction ratio, shutter vs 1/f) | 0.0015 / 0.0025, < 0.30, slower than 1/f | 0.0030 / 0.0035, < 0.35, slower than 2/f | 0.0060 / 0.0070, < 0.50, slower than 2/f |
| Long exposure protection | ≥ 0.5 s | ≥ 0.5 s | ≥ 2 s |
| Missed focus (all faces ≥ X width have eye detail ≤ Y, frame peak ≥ Z) | off | 10 %, 0.0015, 0.02 | 6 %, 0.003, 0.008 |
| Eyes closed (blink score, face width, frontal) | note only | note only | ≥ 0.55, ≥ 6 %, ≥ 0.5 |
| Black frame (brightest 0.01 % below clip) | > 10.5 EV | > 9.5 EV | > 8.5 EV |
| Blown out (raw clipped fraction) | ≥ 75 % | ≥ 55 % | ≥ 40 % |
| Burst/near-duplicate ranking margin | 30 % | 20 % | 10 % |

Exact duplicates are rejected at every level (`reject_exact_duplicates`). The kept copy is the one already in the outputs; otherwise it is the first by path. Bursts and near-duplicates are **always ranked but only rejected if `reject_near_duplicates: true`**. The ranking uses eye detail (or frame detail) with a penalty for closed eyes. A frame is only rejected if it falls outside `keep_per_group` and is worse than the best frame by the margin.

### Calibrating

Any threshold can be overridden per strictness in `quality.thresholds` (see `config.example.yaml`); no code changes are needed. To calibrate:

- `autophoto assess ~/Pictures/some-shoot --json m.json` prints every measurement and the decision at all three strictness levels.
- `autophoto evaluate labels.csv` reports false-rejection and false-acceptance rates per category:
  - columns are `path,expected,category,note`;
  - `expected` is `keep` or `reject`;
  - paths are relative to the CSV.

`tests/data/a6400_visual_labels.csv` shows the format.

### Measured results

No accuracy numbers here come from a labelled ground truth set by the photographer. The real photos were labelled by the developer, by inspecting 100 % crops. The synthetic set has ground truth by construction, but it is synthetic.

**Real: 131 Sony A6400 ARWs** (one card, Dec 2026, ISO 100–16000, people, night, stars, bokeh):

| strictness | rejected | which |
|---|---|---|
| conservative | 1 | 8215 (accidental frame, nothing in focus) |
| balanced | 1 | 8215 |
| aggressive | 9 | 8215; 8168 (soft phone-like shot); 8213, 8214, 8219, 8252, 8253 (missed focus on the face); 8189, 8263 (eyes closed) |

- **Visually labelled subset (13 photos, `tests/test_quality_real.py`):**
  - conservative and balanced: 0/9 false rejections, 3/4 false acceptances (they let through one blink and two soft faces, which is intended for those levels);
  - aggressive: 1/9 false rejections (8263, eyes closed while laughing) and 2/4 false acceptances.
- **Kept at every level:** star fields (8286/8287), the intentionally defocused bokeh tree (8216), the 1 s interior (8272), the ISO 16000 street and the portrait in dim light.

**Synthetic: 210 images from 30 of those frames.**
- Each frame was used as-is plus six variants: Gaussian blur σ3 / σ6, 25 px motion blur, subject-sharp bokeh (sharp ellipse around YuNet faces, or the centre), 2 EV underexposure, and σ 8 added noise.
- Excluded source frames that are themselves soft or rejected.

| strictness | false rejections (keep-labelled) | false acceptances (reject-labelled) |
|---|---|---|
| conservative | 0 / 120 | 52 / 90 (58 %) |
| balanced | 0 / 120 | 40 / 90 (44 %) |
| aggressive | 0 / 120 | 20 / 90 (22 %) |

Most acceptances are motion blur: 28/30 kept at conservative and 20/30 at aggressive. This is by design. Smear at a fast shutter speed is treated as possibly intentional subject motion, and the camera-shake rule needs a shutter slower than the reciprocal rule. In conservative mode, mild σ3 blur (13/30 kept) is "soft but usable at small sizes" and is not rejected. Two earlier aggressive-mode false rejections were found and fixed by this harness: noisy eyes read as soft, and dark frames read as blurred.

### Benchmarks (M1 Max)

- **Assessment:** 0.70 s CPU per photo (raw decode 0.08 s, raw statistics 0.3 s, detail 0.1 s, faces 60 ms + 10 ms/face, full-res crops). 131 photos in 23 s wall with 4 threads (0.18 s/photo), about 7 % of the time RawTherapee needs for the same files.
- **Rejected photographs skip RawTherapee:** integrity check + copy + SHA-256 verification + sidecar took 0.19 s for a 24 MP ARW, against 4.8–5.0 s for developing the other two photos in the same run.
- **Memory:** peak RSS 3.4 GB for 131 ARWs with 4 threads, because each thread holds a decoded raw mosaic and a half-size image. The model files total 4 MB.

## Learned enhancement (Phase 3)

### Pipeline

```
ARW ─► RawTherapee "neutral" render (16-bit sRGB TIFF, temporary)
        white balance · demosaic · lens/CA · ISO-scaled NR · capture sharpening
        (no auto-matched tone curve, no shadows/highlights)
     ─► [optional] Gemma via Ollama picks one validated profile
     ─► 3D-LUT CNN on a 480 px thumbnail → image-adaptive 33³ LUT
     ─► LUT applied pointwise to the full 24 MP render (Apple GPU via MPS)
     ─► profile blending (strength, shadow protection)
     ─► safeguards (output vs neutral render) ──fail──► traditional development (Phase 1)
     ─► JPEG q95 4:4:4 + sRGB ICC ─► metadata transfer ─► validation ─► atomic publish
```

Design rules:
- **Each stage runs once.** Noise reduction and sharpening happen once, in RawTherapee, on sensor data. Tone and colour are set once, by the LUT; RawTherapee's tone matching is switched off for this render.
- **The LUT is pointwise and global,** so it cannot sharpen, smooth, create halos or move noise.
- **The model sees its own training domain:** developed, display-referred sRGB, as in the FiveK "as shot" inputs. It never sees RAW sensor data.
- **Predict small, apply at full resolution:** the LUT is predicted from a thumbnail and applied to the full image.

Camera JPEGs (no RAW) are not enhanced. Rejected photos (Phase 2) are never developed.

**Fallback and reprocessing:**
- Enhancement can never fail or reject a photo. Each of these falls back to the traditional development and is recorded in the journal (`enhancements` table):
  - model download or initialisation failure, or torch missing;
  - a render error;
  - a safeguard violation;
  - a `baseline` profile choice.
- Every output records its pipeline in XMP `CreatorTool`, for example `… / rawtherapee+lut3d_fivek_srgb@1:natural`, and in the journal.
- Changing the model or profile does not touch existing outputs. Use `reprocess --outdated`, which reads `CreatorTool` for outputs the journal doesn't know.

### Candidate research

The table separates what I checked from what I didn't. Licences were read from each GitHub repository on 2026-12-17. "Weights" means downloadable pretrained files. Latency and memory were measured only for the model that was integrated.

| Model | Task | Weights / licence (verified) | Training data · input domain | Verdict |
|---|---|---|---|---|
| **Image-Adaptive 3D LUT** (Zeng et al.) | global tone and colour | in repo, 2.4 MB, **Apache-2.0** | FiveK Expert C, 480p. Two variants: 8-bit sRGB, or 16-bit "XYZ_WB" (the reference loader feeds it in **Z,Y,X order**) | **Integrated (sRGB variant).** The XYZ variant on LibRaw linear XYZ came out crushed and dark (domain mismatch) and would bypass RawTherapee's lens, NR and sharpening, so it was rejected. |
| AdaInt (Yang et al.) | 3D LUT with adaptive intervals | in repo, Apache-2.0 | FiveK sRGB/XYZ, PPR10K | Not integrated: needs a custom C++/CUDA operator, and the only prebuilt wheel is Linux x86_64 / py3.7. Same output family as 3D LUT. |
| CURL (Moran et al.) | global curves (Lab/RGB/HSV) | in repo, BSD-3-Clause | FiveK (DPE split), sRGB. Test PSNR 24.15 dB, taken from the checkpoint filename | Not integrated: the network runs at input resolution, and applying its curves at full resolution would need re-implementing the curve head. Same task as 3D LUT. Not benchmarked. |
| DeepLPF (Moran et al.) | local parametric filters | in repo, MIT | FiveK (DPE), sRGB. PSNR 24.18 dB, from the checkpoint filename | Not integrated: its local filters overlap with what RawTherapee already does, and they need a full-resolution re-implementation. Not benchmarked. |
| HDRNet (Gharbi et al.) | local tone mapping via bilateral grid | google/hdrnet, Apache-2.0, TensorFlow 1.x | FiveK and others | Not integrated: legacy TensorFlow 1 stack on macOS arm64. Checkpoints not downloaded. |
| CSRNet | global retouching | `csrnet.pth` in repo, **no licence file** | FiveK | Excluded: no licence. |
| NeurOp | neural colour operators | MIT; weights only via Baidu | FiveK, PPR10K | Excluded: weights not reliably downloadable. |
| Deep White Balance (Afifi & Brown) | white-balance correction (sRGB) | PyTorch weights in repo, **CC BY-NC-SA 4.0** | rendered sRGB | Not integrated: non-commercial licence. The camera's as-shot WB from the RAW is used, and the measured cast of bright near-neutral surfaces was the same for A and B (median \|a\*b\*\| 3.2). |
| Restormer | restoration (incl. real denoising) | MIT, weights on Google Drive | SIDD (smartphone sRGB noise) | Not evaluated: Drive-hosted weights, heavy at 24 MP. |
| NAFNet | restoration (SIDD denoising) | MIT, weights on Google Drive/Baidu | SIDD sRGB | Not evaluated, same reasons. |
| SCUNet | blind real-image denoising | Apache-2.0, GitHub release (72 MB, SHA-256 `fa78899b…`) | synthetic realistic degradations, sRGB | **Evaluation pending.** The comparison run against RawTherapee NR at ISO 6400–16000 was blocked in this session by the tool permission policy. No results are claimed. |

Runtimes: PyTorch MPS was measured. Core ML and MLX were not tried, because the integrated model is a 0.6 M-parameter CNN plus a LUT lookup, and conversion would add complexity with nothing to gain. ONNX Runtime is not needed.

| Stage | CPU | MPS (default `auto`) |
|---|---|---|
| LUT prediction (480 px thumbnail) | 3 ms | 3 ms |
| LUT application, 24 MP | 1.03 s | 0.14 s (identical output: max difference 2.4e-7) |

Checkpoints are legacy pickle files. They are loaded through an unpickler that allows only tensor-rebuild globals (`enhance/safeload.py`), never with an unrestricted `torch.load`.

### Evaluation

**Set:** `eval/a6400_eval_set.csv`, 28 real A6400 ARWs. Categories:
- portraits;
- indoor and groups;
- food;
- mixed lighting (tungsten, coloured LEDs);
- night architecture;
- night street;
- dusk/night landscape at ISO 16000;
- backlit scenes;
- star fields;
- a 4-frame burst.

There are **no daylight landscapes or daylight architecture**: none exist on the sample card.

**Pipelines:**
- **A:** Phase 1 traditional development.
- **B:** neutral render + 3D LUT, profile `natural`.
- **C:** B + Gemma 4 (8B, Q4_K_M, local Ollama) choosing the profile.

Each pipeline ran in its own process so peak memory could be measured. The outputs show personal photos, so they are not in the repository. `compare` writes them to `--out`:
- `sheets/<category>.jpg`: side-by-side previews;
- `sheets/crops_*.jpg`: 100 % crops on the largest face, or the centre;
- `summary.md`: the metrics below;
- `results_*.json`: per-photo records.

Re-run with `autophoto -c CONFIG compare --set eval/a6400_eval_set.csv --source-dir ~/Desktop/DCIM/100MSDCF --out DIR --pipelines A,B,C`.

| metric (median over 28; max in brackets) | A traditional | B 3D LUT | C B + Gemma |
|---|---|---|---|
| fallbacks to A | – | 0 | 6 |
| highlight clipping (fraction of pixels) | 0.0017 (0.043) | **0.0006** (0.032) | 0.0011 (0.030) |
| crushed shadows (L\* < 2) | **0.020** (0.38) | 0.023 (0.33) | 0.034 (0.39) |
| mean chroma C\* | 15.8 | 17.8 | 18.1 |
| skin hue (deg) / chroma, faces | 49.0 / 26.1 | 48.7 / 26.0 | 48.7 / 26.0 |
| cast of bright near-neutrals \|a\*b\*\| | 3.24 | 3.20 | 3.20 |
| noise σ / detail at 1500 px | 0.0075 / 0.0037 | 0.0079 / 0.0039 | 0.0078 / 0.0041 |
| burst consistency (sd of mean L\*, 4 frames) | 0.91 | **0.78** | 0.78 |
| latency per photo (wall, single worker) | 3.62 s | 4.01 s | 8.17 s |
| of which: render / Gemma / LUT predict+apply / encode | – | 2.91 / – / 0.38 / 0.51 s | 2.93 / 4.17 / 0.36 / 0.52 s |
| peak RSS (python / RawTherapee) | 1.8 / 3.4 GB | 2.3 / 3.4 GB | 2.2 / 3.4 GB |

**How the default was reached:**
1. The full-strength LUT, now the `deep` profile, matched FiveK Expert C's deep blacks. It pushed a median **13 %** of pixels below L\*=2 (A: 2 %) and crushed hair, faces in shade and night scenes. Safeguards rejected 10 of 28 frames.
2. Shadow protection keeps the darkest tones from the neutral render. The result is `natural`: crushing at A's level and 0 fallbacks.
3. The `subtle` (60 %) blend without shadow protection still crushed 7 of 28.
4. A skin-protecting `portrait` profile made faces greyer than both A and B in 100 % crops, so it was dropped.

**Visual judgement** (the author's own, from all 28 pairs of sheets; no human panel or preference study was run):
- **Overall:** A and B are close. B has slightly richer colour, a little more contrast, warmer skin, and better-held lamp, sky and garage highlights. A looks a touch flatter.
- **Regressions:** on the star field (8287), B shows fewer faint stars than A. Some dark night frames (8236) are slightly darker.
- **Detail and noise** are unchanged, as expected from a pointwise LUT; the 100 % crops confirm it.
- **What the numbers can and can't show:** they support "no regressions in clipping, crushing or skin; fewer clipped highlights; more consistent bursts". They cannot show "better photographs", because no-reference metrics don't measure preference.
- **Verdict:** a modest, mostly global gain. It is on by default because it measured as safe and looked equal or better on 27 of 28 frames. Teams that prefer the camera-matched look can set `profile: baseline`.

**Gemma ablation (C vs B):**
- **Profile choices:** Gemma picked `natural` for every indoor and portrait frame, so the output was identical to B. For every night scene it picked `deep`. Six of those were caught by the safeguards and fell back to A; the five that passed look darker than B and lose shadow detail (8235, 8300).
- **Scene labels:** often wrong. Indoor groups, food and a bright overcast road came back as "architecture", and tungsten rooms as "daylight". Labels also varied within the burst.
- **Latency:** 4.2 s per photo, doubling processing time.
- **Verdict:** no measurable improvement and a 2× latency cost. Semantic selection is **disabled by default**. When enabled, its answer is constrained by a JSON schema to the profile names, re-validated, and logged. Captions and scene/lighting keywords go into XMP `dc:description` / `dc:subject`, after sanitising.

**Captions (after the evaluation):** the semantic step now defaults to **Inkling 2 mini** (`inkling-2-mini:26b-a5b-nvfp4`, Apache-2.0, 20 GB, vision), and by default it only writes captions and keywords (`select_profile: false`).
- **Spot check** (6 eval photos, M1 Max): its scene labels and captions were accurate where Gemma's were wrong (food and the group shot as indoor/group, the night house as night_street).
- **Speed:** 7–12 s per photo once loaded; the first call takes about 35 s to load the model.
- **Profile choice:** it still recommended `deep` for a night scene, which is why profile selection stays off.
- **Not run:** the full A/B/C table above with Inkling.

### Safeguards

Statistics are computed on a 1500 px version of the output and compared with the neutral render. A pointwise tone change scales local energy by the square of the global contrast change, so the spatial checks are normalised by that change. The defaults are set from the evaluation, and all can be overridden in `enhancement.safeguards`.

| check | default |
|---|---|
| oversaturation | mean C\* > 40, or p99 C\* > 95, or mean C\* > 2.5× neutral |
| highlight clipping | > +2 % of pixels with any channel ≥ 0.998 |
| crushed shadows | > +8 % of pixels with L\* < 2 |
| skin (YuNet faces from culling) | hue outside 15–75°, shifted > 15°, or chroma > 45 |
| over-sharpening / over-smoothing | Laplacian energy > 2.5× or < 0.5× beyond the contrast change |
| noise amplification | noise σ > 2× beyond the contrast change |
| HDR look | band-pass energy > 2.2× beyond the contrast change, or global contrast < 0.6× |

### Recommended production configuration

```yaml
enhancement:
  enabled: true
  model: lut3d_fivek_srgb
  profile: natural
  device: auto
  max_concurrent: 2
  semantic:
    enabled: false
```

Set `enhancement.enabled: false`, or use `profile: baseline`, to get the Phase 1 development back exactly. Measured cost: 4.01 s against 3.62 s per photo (single worker, wall time), so +0.4 s. That covers LUT prediction and application (0.38 s), plus Pillow JPEG encoding (0.51 s), offset by a faster neutral render (2.91 s against the full traditional render). Peak memory is +0.45 GB in the Python process. The traditional render runs again only on fallback.

## Mac app

`mac/` contains **AutoPhoto.app**, a native SwiftUI front end. It does not reimplement anything: every action runs the autophoto CLI, and settings go through `autophoto app get|set|status|tools`. That command validates with the same loader the daemon uses and keeps any config keys the app doesn't manage.

```bash
mac/build.sh                      # self-contained app: mac/build/AutoPhoto.app, copied to ~/Applications
mac/build.sh --no-install --zip   # also writes dist/AutoPhoto-VERSION-macos-arm64.zip, installs nothing
mac/build.sh --dev                # small build that runs this project's .venv
```

The app includes its own Python, autophoto with the locked dependencies (PyTorch too), and ExifTool (`mac/bundle_engine.sh`; about 1 GB unpacked, 300 MB zipped). Two things come from elsewhere:
- **RawTherapee** is installed by the user. If it is missing or does not start, the app opens on a setup screen with the link to rawtherapee.com and the Homebrew command, and checks again when you return to it. RawTherapee 5.13 needs macOS 26 on Apple Silicon.
- **Model files** (about 6 MB, SHA-256 verified) are downloaded the first time photos are processed.

The build needs Xcode or the Command Line Tools (Swift 5.10+) uv, and macOS 15 or later on Apple Silicon. Developers can point the app at a checkout under Photos ▸ Use Project Folder.

The app is ad-hoc signed and not notarized, so macOS blocks a downloaded copy until it is allowed under System Settings ▸ Privacy & Security. Move it to Applications before turning on **Watch**: the login agent stores the app's path.

What the app shows:
- **Main window:** the Before & After view, a filmstrip of processed photos, and a status bar.
  - **Before & After:** the camera original (its embedded preview) next to the edited JPEG, in Side by Side, Original or Edited mode. While photos are being processed (by the app or the watcher) it follows each one as it finishes, marked **Live**; ‹ › and the filmstrip step through earlier ones. Rejected photos show the original with the reason. Each image has an expand button (top right) that opens it full size in the default photo app (the RAW for Original, the JPEG for Edited); macOS gives apps no way to open another app in full screen without Accessibility permission, so it opens as a normal window.
  - **Status bar:** the current step (looking for new photos, checking for failed shots, developing), the file(s) being worked on, and "n of N" with a progress bar. When idle it shows the edited, rejected, waiting and failed counts. It comes from `state_dir/progress.json`, which the processor rewrites on every change; a file left by a dead process is ignored.
- **Toolbar:**
  - **Process New Photos** (`scan`), which becomes **Stop**, or **Stop Watching** while the watcher runs. Photos in progress are finished first (measured: 9 s mid-development).
  - **Watch** switch: installs or removes the launchd agent, which also runs after login.
  - **⋯** menu: Preview New Photos (`scan --dry-run`, writes nothing), Retry Failed Photos, Re-develop Photos Made With Other Settings (`reprocess --outdated`), Activity Log (⇧⌘L), Open Edited/Rejected Folder.
  - **⚙︎ Settings** (⌘,): opens as a sheet inside the main window.
- **Settings sheet:**
  - **Folders:** camera, edited and rejected, each with a Finder picker. They are saved to `~/.config/autophoto/config.yaml` as `sources`, `edited_dir` and `rejected_dir`, and can be chosen in any order; the configuration is fully validated once all three are set. Identical folders, or an output folder that is also the camera folder, are refused. When you change an output folder that already holds photos, the app asks first; existing photos are never moved.
  - **Processing:** culling strictness (Off / Conservative / Balanced / Aggressive); look (Standard = Phase 1 development; Subtle / Natural / Deep = learned profiles); optional captions and keywords from a local VLM (Inkling 2 mini via Ollama).
- **First run:** the settings sheet opens by itself with a short welcome, and again on any launch while folders are missing. **Later** closes it; the main window then offers **Open Settings**.
- **Watching and the lock:** only one processor may hold the lock, so manual runs are disabled while watching. Switching **Watch** on during a manual run hands over: the run finishes the photos in progress, then the watcher continues with the next one, and the live view and status bar keep following (tested: 9 photos manual, 3 by the watcher, none lost or repeated). A stop request interrupts the reject check between photos. Saving settings restarts the agent so new folders take effect.

Permissions:
- The first time the app reads a protected location (Desktop, Documents, a memory card), macOS asks for permission.
- The background watcher runs as the app's own Python under launchd (the venv's in a `--dev` build), and launchd agents cannot show that prompt. If the camera folder is on the Desktop or a memory card, grant Full Disk Access (System Settings ▸ Privacy & Security) to `AutoPhoto.app/Contents/Resources/engine/python/bin/python3.12`. For a `--dev` build, that is the interpreter `.venv/bin/python` links to; `readlink -f .venv/bin/python` shows it, for example `~/.local/share/uv/python/cpython-3.12.*/bin/python3.12`. Alternatively, keep the camera folder somewhere unprotected.
- The app is ad-hoc signed, so macOS may ask again after each rebuild.

## License

autophoto is released under the [MIT License](LICENSE). Other parts have their own terms:
- **In the app bundle:** Python, the Python packages and [ExifTool](https://exiftool.org) keep their own licenses.
- **Installed separately:** [RawTherapee](https://rawtherapee.com) (GPL-3.0).
- **Downloaded on first use:** the face models, and the LUT model from [Image-Adaptive-3DLUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT) (Apache-2.0). It was trained on [MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/), whose photos are licensed for research.

## Engine selection

| Candidate | Finding | Decision |
|---|---|---|
| **RawTherapee 5.13** | Homebrew cask with a universal arm64 binary (checked with `file`). The CLI supports `-o`, `-j95`, `-js3` (4:4:4), layered `-p` profiles and `-Y`. The pp3 keys were taken from a neutral profile dumped with `-O`. Bundles lensfun data (including ILCE-6400 and the Sigma lens) and a DCP for the camera. | **Selected** |
| darktable 5.6.2 | The Homebrew cask is *disabled* ("does not pass the macOS Gatekeeper check", 2026-09-01). It would need a manual DMG install outside Homebrew. | Not used; its CLI was not evaluated further |
| rawpy / LibRaw | A library: it demosaics, applies WB and auto-brightens. Lens correction, profiled noise reduction and tone mapping would have to be written by hand. | Rejected for Phase 1 |
| RAWmakase | Not evaluated: I found no packaged release to verify against | Not used |

## Tests

```bash
uv run pytest -q          # 135 passed in ~110 s (needs `uv sync --extra neural` for the Phase 3 tests)
```

- `tests/test_pipeline.py` uses real ExifTool and a fake engine. It covers:
  - filename collisions: an unrelated existing file, camera counter wrap, multiple sources
  - missing EXIF (hash key, persistence, a duplicate copy)
  - RAW/JPEG matching: same capture, extension case, a JPEG sibling without EXIF
  - SubSec in keys
  - existing outputs: Rejected, outputs from other tools, deleted outputs
  - rebuilding the index after deleting the journal
  - partial transfers: unsettled files, a growing file, a truncated copy that is later fixed
  - corrupted RAWs, transient retries, invalid engine output
  - interrupted processing: journal and temp-file recovery, plus SIGKILL of a real `scan` process and resume
  - the instance lock, video/junk exclusion, outputs nested inside a source
  - orientation, the GPS on/off option, reprocess-in-place, the low-disk deferral
  - the watcher picking up new files and stopping promptly
  - the launchd plist
- `tests/test_engine.py` runs real RawTherapee. It covers profile generation and ISO tiers, a JPEG source, and a real ARW (full resolution, EXIF preserved, sRGB ICC, quality 95, ColorSpace=sRGB). It also covers a portrait ARW coming out upright, a truncated real ARW being rejected, and a real RAW+JPEG pair.

- `tests/test_quality.py`: metric behaviour on synthetic blur, bokeh, motion and noise; every protection and preset; burst/near-duplicate/exact-duplicate grouping; the reject flow end to end (byte-identical copy, sidecar, journal outcome, no temp files); index rebuild with and without sidecars; model failure and assessment crash → keep; corrupt copy → never marked done; `reprocess --keep`; dry-run output; the evaluate harness.
- `tests/test_quality_real.py`: the labelled real-ARW regression above.
- `tests/test_enhance.py`:
  - LUT axis layout;
  - the restricted unpickler refusing code;
  - profile and config validation;
  - blending and shadow protection;
  - every safeguard (a plain tone curve must pass);
  - enhanced output recorded with its pipeline label;
  - fallback on render failure, safeguard violation or missing model;
  - camera JPEGs and the disabled setting left alone;
  - no automatic reprocessing after a model change, and `--outdated` selection;
  - `--profile baseline`;
  - Gemma via a fake Ollama: schema enum, off-list answers ignored, caption sanitised into XMP, unreachable server backs off;
  - a real ARW through RawTherapee + LUT (24 MP, q95, EXIF kept);
  - model use from a worker thread (a real bug found in the end-to-end run: grad mode is thread-local).

The real-ARW tests use `~/Desktop/DCIM/100MSDCF` by default; for another folder, set `AUTOPHOTO_TEST_ARW_DIR`. They are skipped if no sample files are found.

## Benchmarks (M1 Max, 64 GB, real A6400 ARWs, 24 MP, ISO 100–16000)

20 photographs, read straight from the camera folder:

| workers | wall time | throughput | photos/hour | avg latency per photo |
|---|---|---|---|---|
| 1 | 104.7 s | 5.24 s/photo | 687 | 5.2 s |
| 2 | 63.1 s | 3.16 s/photo | 1141 | 6.2 s |
| 3 (default) | 52.5 s | 2.62 s/photo | 1372 | 7.5 s |
| 4 | 47.7 s | 2.38 s/photo | 1511 | 9.2 s |
| 6 | 47.5 s | 2.38 s/photo | 1515 | 13.0 s |

- **RawTherapee alone:** 2.7–4.5 s per photograph. Higher ISO is slower because of noise reduction.
- **Other overhead:** about 1 s per photograph for the integrity check (0.13 s), ExifTool reads and writes, and the full-decode validation.
- **Scanning:** a cold scan of 131 files (batch ExifTool) takes 2.6 s. A warm rescan is near 0 s.
- **Memory:** about 1.5 GB peak per RawTherapee process.
- **Output size:** 6–15 MB per JPEG.

## Known limitations

- **Phase 3 evaluation:**
  - one camera, one card;
  - no daylight landscapes or architecture;
  - judged by objective proxies plus the author's eye, with no preference study;
  - the FiveK Expert C style is one retoucher's taste.
- **The learned LUT is global.** It cannot brighten a backlit face without brightening everything at that tone; local adjustments are still RawTherapee's job.
- **Neural denoising is not integrated.** SCUNet was shortlisted but not evaluated (see above). High-ISO noise reduction is RawTherapee's ISO-scaled pyramid denoise in all pipelines.
- **Star fields and very dark scenes:** the `deep` profile, and Gemma's choices, fall back to the traditional development.
- **Torch is an optional extra** (about 600 MB installed). Without it, photos are developed traditionally and `status` warns.

- RawTherapee trims a few border pixels: 6048×4024 sensor → 6016×4016 output. This is RawTherapee's full output size.
- The auto-matched tone curve follows the camera's embedded JPEG, including the in-camera Creative Style and DRO settings. That keeps the look natural and close to the camera, but it is not an independent exposure analysis. Use `exposure: auto_levels` to change this.
- Lens correction works only for lenses in RawTherapee's bundled lensfun database. Unmatched lenses are left uncorrected without a warning.
- Shadows/highlights and noise strengths are fixed per ISO tier. There is no per-image scene analysis for development; that is Phase 3 territory.
- Camera JPEGs without a RAW twin are re-encoded to sRGB at quality 95, not developed again.
- Hash identity applies only when EXIF is missing. An edited copy of such a file has different bytes and therefore counts as a different photograph.
- Each watch event burst triggers a full scan backed by the cache. It has been measured on 131 files; very large libraries (100k+) have not been measured.
- DNG and other RAW formats go through the same path but were tested only with Sony ARW. HEIC is ignored, as are videos.
- **Culling was calibrated on one card from one camera.** Thresholds are in contrast-normalised units and should transfer, but other sensors, lenses and JPEG-only sources have not been measured. Run `assess` or `evaluate` on your own shoots before choosing balanced or aggressive.
- Motion blur at fast shutter speeds is deliberately not rejected. Conservative mode lets mildly soft frames through.
- Closed-eye detection uses MediaPipe blink scores. They are unreliable on profiles and motion-blurred faces, so aggressive mode ignores faces that are not frontal. It cannot tell a laughing squint from a blink: 8263 is rejected in aggressive mode.
- Missed-focus detection needs a face. Missed focus on non-human subjects (animals, products) is only caught when nothing at all is sharp.
- 23 of 131 real frames (18 %) have no measurable full-resolution region (dark, flat or noise-dominated crops). Sharpness rules are skipped for them, so a blurred frame among them is kept.
- Burst ranking does not consider composition or expression beyond closed eyes, and does not handle multiple cameras shooting the same moment (different serials never group).
- LiteRT (inside MediaPipe) prints a few INFO lines to stderr when the face models load; they cannot be turned off from Python.
- The full 131-file benchmark run was not done: the disk had only about 2 GB free, and the outputs would be about 1.3 GB. At the measured 2.62 s per photograph with 3 workers, it would take about 5.7 minutes. This is an extrapolation, not a measurement.
