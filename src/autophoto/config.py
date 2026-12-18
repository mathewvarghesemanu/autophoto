"""YAML configuration loading and validation."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RAW_EXTENSIONS = frozenset(
    {".arw", ".srf", ".sr2", ".cr2", ".cr3", ".nef", ".nrw", ".dng", ".raf",
     ".orf", ".rw2", ".pef", ".srw", ".3fr", ".iiq", ".rwl"}
)
JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".m4v", ".avi", ".mts", ".m2ts", ".mkv", ".xml", ".thm"}
)


class ConfigError(ValueError):
    pass


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


RAWTHERAPEE_FALLBACKS = ["/Applications/RawTherapee.app/Contents/MacOS/rawtherapee-cli"]


def bundled_exiftool() -> str | None:
    """The ExifTool inside AutoPhoto.app (engine/exiftool next to engine/python), if that is what runs us."""
    tool = Path(sys.base_prefix).parent / "exiftool" / "exiftool"
    return str(tool) if tool.is_file() else None


def find_rawtherapee(configured: str | None) -> str:
    return _find_tool(configured, "rawtherapee-cli", RAWTHERAPEE_FALLBACKS)


def find_exiftool(configured: str | None) -> str:
    return _find_tool(configured or bundled_exiftool(), "exiftool", ["/opt/homebrew/bin/exiftool"])


def _find_tool(configured: str | None, name: str, fallbacks: list[str]) -> str:
    if configured:
        return str(Path(configured).expanduser())
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        if Path(candidate).exists():
            return candidate
    return name  # resolved lazily; doctor/startup will report it missing


@dataclass
class EngineConfig:
    rawtherapee_cli: str = ""
    white_balance: str = "camera"        # camera | auto
    exposure: str = "match_camera"       # match_camera | auto_levels | none
    noise_reduction: str = "auto"        # auto (ISO-scaled) | off
    lens_correction: bool = True
    sharpening: bool = True
    shadows_highlights: bool = True
    extra_profiles: list[Path] = field(default_factory=list)
    timeout_seconds: int = 600


@dataclass
class QualityConfig:
    enabled: bool = True
    strictness: str = "conservative"     # conservative | balanced | aggressive
    face_analysis: bool = True
    models_dir: Path | None = None       # default: <state_dir>/models
    download_models: bool = True
    workers: int = 4
    reject_exact_duplicates: bool = True
    reject_near_duplicates: bool = False  # bursts / near-duplicates: rank only until validated
    keep_per_group: int = 1
    burst_gap_seconds: float = 2.0
    burst_phash_max: int = 14
    near_duplicate_window_seconds: float = 60.0
    near_duplicate_phash_max: int = 6
    thresholds: dict = field(default_factory=dict)  # {preset: {name: value}} overrides


@dataclass
class SemanticConfig:
    """Optional local vision-language model (Ollama) for captions and keywords.
    With select_profile it may also pick among validated profiles; it never sets
    numeric edit parameters. Profile selection is off by default: in the evaluation
    the VLM chose the deep profile for night scenes, which crushed shadows."""
    enabled: bool = False
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "inkling-2-mini:26b-a5b-nvfp4"
    select_profile: bool = False
    timeout_seconds: float = 180.0   # first call loads the model (Inkling 2 mini: ~35 s)
    preview_edge: int = 768


@dataclass
class EnhancementConfig:
    enabled: bool = True
    model: str = "lut3d_fivek_srgb"          # see autophoto.enhance.models.MODELS
    profile: str = "natural"                 # default profile (see README / profiles)
    profiles: dict = field(default_factory=dict)  # extra/override profiles {name: {param: value}}
    models_dir: Path | None = None           # default: <state_dir>/models
    download_models: bool = True
    device: str = "auto"                     # auto (MPS if available) | mps | cpu; measured 0.14 s vs 1.0 s per 24 MP
    max_concurrent: int = 2                  # simultaneous full-resolution LUT applications
    safeguards: dict = field(default_factory=dict)  # overrides of Safeguards fields
    semantic: SemanticConfig = field(default_factory=SemanticConfig)


@dataclass
class Config:
    sources: list[Path]
    edited_dir: Path
    rejected_dir: Path
    state_dir: Path
    exiftool: str = ""
    preserve_gps: bool = True
    jpeg_quality: int = 95
    workers: int = 3
    settle_seconds: float = 15.0
    reconcile_interval_seconds: float = 600.0
    max_attempts: int = 5
    retry_backoff_seconds: float = 60.0
    jpeg_sources: str = "convert"        # convert (re-encode to sRGB q95) | ignore
    min_free_space_mb: int = 1024
    log_file: Path | None = None
    engine: EngineConfig = field(default_factory=EngineConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)

    @property
    def db_path(self) -> Path:
        return self.state_dir / "journal.sqlite3"

    @property
    def output_dirs(self) -> list[Path]:
        return [self.edited_dir, self.rejected_dir]

    def ensure_dirs(self) -> None:
        for d in (self.edited_dir, self.rejected_dir, self.state_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> Config:
    path = Path(path).expanduser()
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    if not raw.get("sources"):
        raise ConfigError("'sources' must list at least one directory")
    sources = [_path(s) for s in raw["sources"]]

    output_root = raw.get("output_root")
    edited = raw.get("edited_dir") or (output_root and Path(output_root) / "Images Edited")
    rejected = raw.get("rejected_dir") or (output_root and Path(output_root) / "Images Rejected")
    if not edited or not rejected:
        raise ConfigError("set 'output_root' or both 'edited_dir' and 'rejected_dir'")
    edited, rejected = _path(edited), _path(rejected)
    state_dir = _path(raw.get("state_dir", "~/Library/Application Support/autophoto"))

    # Outputs nested inside a source are allowed (the scanner prunes them);
    # a source inside an output directory is not.
    for src in sources:
        for out in (edited, rejected):
            if out == src or out in src.parents:
                raise ConfigError(f"source {src} is inside output directory {out}")

    eng_raw = dict(raw.get("engine") or {})
    engine = EngineConfig(
        rawtherapee_cli=find_rawtherapee(eng_raw.get("rawtherapee_cli")),
        white_balance=eng_raw.get("white_balance", "camera"),
        exposure=eng_raw.get("exposure", "match_camera"),
        noise_reduction=eng_raw.get("noise_reduction", "auto"),
        lens_correction=bool(eng_raw.get("lens_correction", True)),
        sharpening=bool(eng_raw.get("sharpening", True)),
        shadows_highlights=bool(eng_raw.get("shadows_highlights", True)),
        extra_profiles=[_path(p) for p in eng_raw.get("extra_profiles", [])],
        timeout_seconds=int(eng_raw.get("timeout_seconds", 600)),
    )
    _check_choice("engine.white_balance", engine.white_balance, {"camera", "auto"})
    _check_choice("engine.exposure", engine.exposure, {"match_camera", "auto_levels", "none"})
    _check_choice("engine.noise_reduction", engine.noise_reduction, {"auto", "off"})

    cfg = Config(
        sources=sources,
        edited_dir=edited,
        rejected_dir=rejected,
        state_dir=state_dir,
        exiftool=find_exiftool(raw.get("exiftool")),
        preserve_gps=bool(raw.get("preserve_gps", True)),
        jpeg_quality=int(raw.get("jpeg_quality", 95)),
        workers=max(1, int(raw.get("workers", 3))),
        settle_seconds=float(raw.get("settle_seconds", 15)),
        reconcile_interval_seconds=float(raw.get("reconcile_interval_seconds", 600)),
        max_attempts=max(1, int(raw.get("max_attempts", 5))),
        retry_backoff_seconds=float(raw.get("retry_backoff_seconds", 60)),
        jpeg_sources=raw.get("jpeg_sources", "convert"),
        min_free_space_mb=int(raw.get("min_free_space_mb", 1024)),
        log_file=_path(raw["log_file"]) if raw.get("log_file") else None,
        engine=engine,
    )
    _check_choice("jpeg_sources", cfg.jpeg_sources, {"convert", "ignore"})

    q_raw = dict(raw.get("quality") or {})
    known = set(QualityConfig.__dataclass_fields__)
    unknown = set(q_raw) - known
    if unknown:
        raise ConfigError(f"unknown quality settings: {sorted(unknown)}")
    q = QualityConfig(**q_raw)
    q.models_dir = _path(q.models_dir) if q.models_dir else state_dir / "models"
    q.workers = max(1, int(q.workers))
    _check_choice("quality.strictness", q.strictness, {"conservative", "balanced", "aggressive"})
    from .quality.policy import thresholds_for
    for preset in q.thresholds or {}:
        try:
            thresholds_for(preset, q.thresholds)
        except ValueError as e:
            raise ConfigError(f"quality.thresholds.{preset}: {e}") from e
    cfg.quality = q
    cfg.enhancement = _parse_enhancement(dict(raw.get("enhancement") or {}), state_dir)
    if not 1 <= cfg.jpeg_quality <= 100:
        raise ConfigError("jpeg_quality must be 1-100")
    return cfg


def _parse_enhancement(e_raw: dict, state_dir: Path) -> EnhancementConfig:
    sem_raw = dict(e_raw.pop("semantic", None) or {})
    for name, raw_d, cls in (("enhancement", e_raw, EnhancementConfig),
                             ("enhancement.semantic", sem_raw, SemanticConfig)):
        unknown = set(raw_d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"unknown {name} settings: {sorted(unknown)}")
    e = EnhancementConfig(**e_raw, semantic=SemanticConfig(**sem_raw))
    e.models_dir = _path(e.models_dir) if e.models_dir else state_dir / "models"
    e.max_concurrent = max(1, int(e.max_concurrent))
    _check_choice("enhancement.device", e.device, {"auto", "cpu", "mps"})
    from .enhance.models import MODELS
    _check_choice("enhancement.model", e.model, set(MODELS))
    from .enhance.profiles import ProfileError, resolve_profiles
    from .enhance.safeguards import Safeguards
    try:
        profiles = resolve_profiles(e.profiles)
        Safeguards.from_overrides(e.safeguards)
    except (ProfileError, ValueError, TypeError) as ex:
        raise ConfigError(f"enhancement: {ex}") from ex
    _check_choice("enhancement.profile", e.profile, set(profiles))
    return e


def _check_choice(name: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
