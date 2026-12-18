"""Command-line interface."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import signal
import sys
import threading
from pathlib import Path

from .config import Config, ConfigError, load_config
from .engine import EngineError, RawTherapeeEngine
from .identity import choose_sources
from .journal import Journal
from .metadata import ExifTool, ExifToolError
from .pipeline import AlreadyRunning, InstanceLock, Processor

log = logging.getLogger("autophoto")

DEFAULT_CONFIG = Path("~/.config/autophoto/config.yaml").expanduser()


def setup_logging(cfg: Config | None, verbose: bool) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s")
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(fmt)
    root.handlers[:] = [h]
    if cfg and cfg.log_file:
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(cfg.log_file, maxBytes=10 << 20, backupCount=5)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    logging.getLogger("watchdog").setLevel(logging.WARNING)


def build_processor(cfg: Config) -> tuple[Processor, Journal]:
    journal = Journal(cfg.db_path)
    exiftool = ExifTool(cfg.exiftool)
    engine = RawTherapeeEngine(cfg.engine)
    return Processor(cfg, journal, exiftool, engine), journal


def stop_event_on_signals() -> threading.Event:
    stop = threading.Event()

    def handler(signum, _frame):
        log.info("received signal %d, finishing in-flight work", signum)
        stop.set()

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    return stop


def check_tools(cfg: Config) -> list[str]:
    problems = []
    try:
        if not ExifTool(cfg.exiftool).version():
            problems.append(f"exiftool not working at {cfg.exiftool}")
    except ExifToolError as e:
        problems.append(str(e))
    try:
        RawTherapeeEngine(cfg.engine).version()
    except EngineError as e:
        problems.append(str(e))
    return problems


def enhancement_problems(cfg: Config) -> list[str]:
    import importlib.util

    from .enhance.models import MODELS
    problems = []
    if importlib.util.find_spec("torch") is None:
        problems.append("PyTorch not installed (run: uv sync --extra neural)")
    missing = [f.name for f in MODELS[cfg.enhancement.model].files
               if not (Path(cfg.enhancement.models_dir) / f.name).exists()]
    if missing and not cfg.enhancement.download_models:
        problems.append(f"model files missing in {cfg.enhancement.models_dir}: {', '.join(missing)}")
    return problems


# -- commands ------------------------------------------------------------------

def cmd_scan(cfg: Config, args) -> int:
    proc, journal = build_processor(cfg)
    if args.dry_run:
        return _dry_run(proc)
    with InstanceLock(cfg.state_dir):
        proc.startup()
        stop = stop_event_on_signals()
        plan, stats = proc.drain(stop=stop, wait_unsettled=not args.no_wait,
                                 max_wait=args.max_wait)
    gave_up = sum(1 for k in stats.failed_keys
                  if (j := journal.get_job(k)) is not None and j.status == "failed")
    print(f"developed: {stats.processed}  rejected: {stats.rejected}  failed: {gave_up}  "
          f"in outputs: {len(plan.already_done)}  skipped (RAW preferred/duplicate): "
          f"{len(plan.skipped)}  videos ignored: {plan.scan.counts.get('video', 0)}  "
          f"time: {stats.seconds:.1f}s")
    for e in stats.errors[-20:]:
        print(f"  error: {e}")
    pending = [j for j in journal.jobs("pending") if j.key in proc.photos]
    if pending:
        print(f"{len(pending)} photographs pending retry (run `watch` or `scan` again)")
    return 1 if gave_up else 0


def _dry_run(proc: Processor) -> int:
    """Report what would happen, including culling decisions and reasons.
    Nothing is written to the output folders; measurements are cached in the journal."""
    proc.index.build()
    plan = proc.plan()
    decisions = {}
    if proc.culler is not None and plan.to_process:
        proc.photos = {p.key: p for p in plan.to_process} | proc.photos
        decisions = proc.cull([p.key for p in plan.to_process])
    for p in plan.to_process:
        d = decisions.get(p.key)
        if d is not None and not d.accept:
            target = proc.cfg.rejected_dir / proc.namer.relative_dir(p) / p.path.name
            print(f"would REJECT   {p.path}  ->  {target}")
            for r in d.reasons:
                print(f"                 {r.code}: {r.detail}")
        else:
            target = proc.cfg.edited_dir / proc.namer.relative_dir(p) / f"{p.stem}.jpg"
            extra = f"  [{'; '.join(d.protections + d.notes)}]" if d and (d.protections or d.notes) else ""
            print(f"would develop  {p.path}  ->  {target}{extra}")
    for p, why in plan.skipped:
        print(f"would skip     {p.path}  ({why})")
    for p in plan.failed:
        print(f"failed before  {p.path}  (use `reprocess --failed`)")
    if plan.scan:
        for u in plan.scan.unsettled:
            print(f"still copying  {u}")
    summary = dict(proc.summary(plan))
    summary["would_reject"] = sum(1 for d in decisions.values() if not d.accept)
    print(summary)
    return 0


def cmd_assess(cfg: Config, args) -> int:
    """Measure and judge arbitrary files/folders; never touches outputs."""
    import json

    from .quality.harness import assess_paths, decide_all
    items = assess_paths([Path(p) for p in args.paths], cfg.quality, cfg.exiftool, cfg.quality.workers)
    levels = ["conservative", "balanced", "aggressive"] if args.strictness == "all" else [args.strictness]
    table = {lvl: decide_all(items, lvl, cfg.quality, args.reject_near_duplicates or None) for lvl in levels}
    for path in sorted(items):
        a = items[path]
        cols = "  ".join(f"{lvl[:4]}={'KEEP' if table[lvl][path].accept else 'REJECT'}" for lvl in levels)
        nf = "?" if a.faces is None else len(a.faces)
        print(f"{path.name:28s} {cols}  detail={a.detail_peak or 0:.4f} full="
              f"{(a.detail_peak_full if a.detail_peak_full is not None else float('nan')):.4f} "
              f"faces={nf} {a.elapsed_ms}ms")
        for lvl in levels:
            d = table[lvl][path]
            for r in d.reasons:
                print(f"    [{lvl}] {r.code}: {r.detail}")
            if args.verbose_reasons:
                for n in d.protections + d.notes:
                    print(f"    [{lvl}] note: {n}")
    for lvl in levels:
        print(f"{lvl}: {sum(not d.accept for d in table[lvl].values())}/{len(items)} would be rejected")
    if args.json:
        Path(args.json).write_text(json.dumps({str(p): {"assessment": items[p].to_dict(),
                                   **{lvl: table[lvl][p].to_dict() for lvl in levels}} for p in items},
                                   indent=1))
        print(f"wrote {args.json}")
    return 0


def cmd_evaluate(cfg: Config, args) -> int:
    from .quality.harness import assess_paths, evaluate, read_labels
    labels = read_labels(Path(args.labels))
    items = assess_paths([lab.path for lab in labels], cfg.quality, cfg.exiftool, cfg.quality.workers)
    levels = ["conservative", "balanced", "aggressive"] if args.strictness == "all" else [args.strictness]
    for lvl in levels:
        print(evaluate(labels, items, cfg.quality, lvl, args.reject_near_duplicates or None).render())
    return 0


def cmd_watch(cfg: Config, args) -> int:
    from .watcher import watch
    problems = check_tools(cfg)
    if problems:
        for p in problems:
            log.error("%s", p)
        return 2
    proc, _ = build_processor(cfg)
    with InstanceLock(cfg.state_dir):
        proc.startup()
        stop = stop_event_on_signals()
        watch(proc, stop)
    return 0


def cmd_status(cfg: Config, args) -> int:
    journal = Journal(cfg.db_path)
    counts = journal.counts()
    outputs = journal.cached_outputs()
    print(f"config sources: {', '.join(str(s) + ('' if s.is_dir() else ' (missing)') for s in cfg.sources)}")
    print(f"edited:   {cfg.edited_dir}")
    print(f"rejected: {cfg.rejected_dir}")
    print(f"journal:  {cfg.db_path}")
    for p in check_tools(cfg):
        print(f"PROBLEM: {p}")
    try:
        with InstanceLock(cfg.state_dir):
            print("daemon:   not running")
    except AlreadyRunning:
        pid = (cfg.state_dir / "autophoto.lock").read_text().strip()
        print(f"daemon:   running (pid {pid})")
    edited = sum(1 for p in outputs if Path(p).is_relative_to(cfg.edited_dir))
    rejected = sum(1 for p in outputs if Path(p).is_relative_to(cfg.rejected_dir))
    print(f"outputs indexed: {edited} edited, {rejected} rejected")
    print("jobs: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) if counts else "jobs: none")
    outcomes = journal.outcome_counts()
    if outcomes:
        print("outcomes: " + ", ".join(f"{k}={v}" for k, v in sorted(outcomes.items())))
    import json as _json
    from collections import Counter as _Counter
    reasons = _Counter()
    for row in journal.all_decisions():
        for r in _json.loads(row["decision"])["reasons"]:
            reasons[r["code"]] += 1
    if reasons:
        print("rejection reasons: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
    e = cfg.enhancement
    print(f"enhancement: {'on' if e.enabled else 'off'} (model {e.model}, profile {e.profile}; semantic "
          f"{'on: ' + e.semantic.model if e.semantic.enabled else 'off'})")
    if e.enabled:
        for problem in enhancement_problems(cfg):
            print(f"  warning: {problem} -> photographs get the traditional development")
    pcounts = journal.pipeline_counts()
    if pcounts:
        print("developed by: " + ", ".join(f"{k}={v}" for k, v in sorted(pcounts.items())))
    for why, n in journal.fallback_reasons(5):
        print(f"  fallback x{n}: {why[:120]}")
    print(f"culling: {'on' if cfg.quality.enabled else 'off'} ({cfg.quality.strictness}; "
          f"near-duplicate rejection {'on' if cfg.quality.reject_near_duplicates else 'off'})")
    avg = journal.average_duration()
    if avg:
        print(f"average development time: {avg:.1f}s per photograph")
    for j in journal.jobs("failed")[-args.limit:]:
        print(f"FAILED  {j.source_path}  attempts={j.attempts}  {j.last_error}")
    for j in journal.jobs("pending")[-args.limit:]:
        extra = f"  last error: {j.last_error}" if j.last_error else ""
        print(f"PENDING {j.source_path}  attempts={j.attempts}{extra}")
    return 0


def cmd_reprocess(cfg: Config, args) -> int:
    if not (args.paths or args.failed or args.all or args.outdated):
        print("give source paths, --failed, --outdated or --all", file=sys.stderr)
        return 2
    proc, journal = build_processor(cfg)
    with InstanceLock(cfg.state_dir):
        proc.startup()
        scan = proc.scanner.scan()
        chosen, _ = choose_sources(scan.photos)
        if args.all:
            keys = {p.key for p in chosen}
        else:
            keys = set()
            if args.failed:
                journal.reset_failed()
                keys |= {j.key for j in journal.jobs("pending")}
            if args.paths:
                wanted = {Path(p).expanduser().resolve() for p in args.paths}
                by_path = {p.path: p.key for p in scan.photos}
                missing = [w for w in wanted if w not in by_path]
                for m in missing:
                    print(f"not a known source photograph: {m}", file=sys.stderr)
                keys |= {by_path[w] for w in wanted if w in by_path}
            if args.outdated:
                keys |= outdated_keys(proc, journal, chosen)
        if args.profile:
            if proc.enhancer is None:
                print("--profile needs enhancement.enabled: true", file=sys.stderr)
                return 2
            if args.profile not in proc.enhancer.profiles:
                print(f"unknown profile {args.profile!r}; known: {', '.join(sorted(proc.enhancer.profiles))}",
                      file=sys.stderr)
                return 2
            proc.profile_overrides = {k: args.profile for k in keys}
        if args.dry_run:
            for p in chosen:
                if p.key in keys:
                    print(f"would reprocess {p.path}")
            return 0
        if args.keep:
            proc.keep_overrides = {k: "keep" for k in keys}
        stop = stop_event_on_signals()
        _, stats = proc.drain(force_keys=keys, stop=stop, wait_unsettled=False, max_wait=0)
    print(f"reprocessed: {stats.processed}  failed: {stats.failed}")
    for e in stats.errors[-20:]:
        print(f"  error: {e}")
    return 1 if stats.failed else 0


def recorded_pipeline(creator_tool: str | None) -> str:
    """Pipeline label from an output's XMP CreatorTool (outputs before Phase 3: baseline)."""
    last = (creator_tool or "").split(" / ")[-1].strip()
    return last if last.startswith("rawtherapee") else "rawtherapee"


def outdated_keys(proc, journal, chosen) -> set[str]:
    """Developed RAWs whose recorded pipeline differs from the configured one.
    Nothing is ever reprocessed automatically when the model changes: only via this."""
    current = proc.current_pipeline()
    raw_keys = {p.key for p in chosen if p.kind == "raw"}
    done = [(k, o, pl) for k, o, pl in journal.done_edited() if k in raw_keys]
    unknown = [o for k, o, pl in done if pl is None and o is not None and o.exists()]
    creators = proc.exiftool.read_tag(unknown, "XMP-xmp:CreatorTool") if unknown else {}
    keys = set()
    for k, o, pl in done:
        label = pl or recorded_pipeline(creators.get(o))
        if label != current:
            keys.add(k)
    return keys


def cmd_compare(cfg: Config, args) -> int:
    from .enhance.evaluate import compare
    text = compare(str(Path(args.config).expanduser()), Path(args.set).expanduser(), Path(args.source_dir).expanduser(),
                   Path(args.out).expanduser(), args.pipelines.split(","), args.keep_full, not args.no_safeguards)
    print(text)
    print(f"contact sheets: {Path(args.out).expanduser() / 'sheets'}")
    return 0


def cmd_rebuild_index(cfg: Config, args) -> int:
    proc, journal = build_processor(cfg)
    with InstanceLock(cfg.state_dir):
        journal.wipe_index()
        proc.startup()  # rebuilds the output index from output-file metadata
        plan = proc.plan()
    unknown = sum(1 for k in proc.index.by_path.values() if k is None)
    print(f"indexed {len(proc.index.by_path)} output files "
          f"({len(proc.index.by_key)} photographs, {unknown} unidentifiable)")
    print(dict(proc.summary(plan)))
    return 0


def cmd_install_launchd(cfg: Config, args) -> int:
    from . import launchd
    path = launchd.install(Path(args.config), cfg.state_dir / "logs", load=args.load)
    print(f"wrote {path}")
    if not args.load:
        print(f"load with: launchctl bootstrap gui/{os.getuid()} '{path}'")
    return 0


def cmd_uninstall_launchd(cfg: Config, args) -> int:
    from . import launchd
    print("removed" if launchd.uninstall() else "not installed")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autophoto", description="Unattended RAW development")
    ap.add_argument("--config", "-c", default=os.environ.get("AUTOPHOTO_CONFIG", str(DEFAULT_CONFIG)))
    ap.add_argument("--verbose", "-v", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="process everything new once, then exit")
    s.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    s.add_argument("--no-wait", action="store_true", help="do not wait for in-progress transfers")
    s.add_argument("--max-wait", type=float, default=300, help="max seconds to wait for transfers/retries")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("watch", help="run continuously (used by launchd)")
    s.set_defaults(func=cmd_watch)

    s = sub.add_parser("status", help="show journal and daemon status")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("reprocess", help="develop again, replacing existing outputs")
    s.add_argument("paths", nargs="*")
    s.add_argument("--failed", action="store_true", help="retry permanently failed photographs")
    s.add_argument("--all", action="store_true", help="redevelop every photograph")
    s.add_argument("--outdated", action="store_true",
                   help="developed RAWs made by a different pipeline/model/profile than configured now")
    s.add_argument("--profile", help="force this enhancement profile (e.g. baseline, subtle, deep)")
    s.add_argument("--keep", action="store_true",
                   help="develop even if culling would reject (overrides the decision)")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_reprocess)

    s = sub.add_parser("assess", help="report culling decisions for any files/folders (no outputs)")
    s.add_argument("paths", nargs="+")
    s.add_argument("--strictness", default="all",
                   choices=["all", "conservative", "balanced", "aggressive"])
    s.add_argument("--reject-near-duplicates", action="store_true")
    s.add_argument("--verbose-reasons", action="store_true", help="also print protections and notes")
    s.add_argument("--json", help="write measurements and decisions to this file")
    s.set_defaults(func=cmd_assess)

    s = sub.add_parser("compare", help="compare pipelines A/B/C on an evaluation set (sheets, metrics)")
    s.add_argument("--set", required=True, help="CSV: file,categories,note")
    s.add_argument("--source-dir", default=".", help="directory the CSV's file names are relative to")
    s.add_argument("--out", required=True)
    s.add_argument("--pipelines", default="A,B", help="A,B,C (C needs Ollama)")
    s.add_argument("--keep-full", action="store_true", help="keep full-resolution JPEGs of B/C")
    s.add_argument("--no-safeguards", action="store_true", help="record violations instead of falling back")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("evaluate", help="false rejection/acceptance rates against a labels CSV")
    s.add_argument("labels")
    s.add_argument("--strictness", default="all",
                   choices=["all", "conservative", "balanced", "aggressive"])
    s.add_argument("--reject-near-duplicates", action="store_true")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("rebuild-index", help="discard the journal and rebuild it from output metadata")
    s.set_defaults(func=cmd_rebuild_index)

    s = sub.add_parser("install-launchd", help="install the launchd user agent")
    s.add_argument("--load", action="store_true", help="also load it now")
    s.set_defaults(func=cmd_install_launchd)

    s = sub.add_parser("uninstall-launchd", help="unload and remove the launchd agent")
    s.set_defaults(func=cmd_uninstall_launchd)

    s = sub.add_parser("app", help="JSON bridge for the macOS app: get | set JSON | status | tools")
    s.add_argument("action", nargs="*", default=["get"])

    args = ap.parse_args(argv)
    if args.cmd == "app":   # works before any config exists
        from .appapi import main as app_main
        return app_main(Path(args.config).expanduser(), args.action)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    setup_logging(cfg, args.verbose)
    try:
        return args.func(cfg, args)
    except AlreadyRunning as e:
        print(str(e), file=sys.stderr)
        return 3
