"""The JSON bridge used by the macOS app."""

from __future__ import annotations

import json

import pytest
import yaml

from autophoto import appapi
from autophoto.cli import main
from autophoto.config import ConfigError

from .conftest import make_jpeg, needs_exiftool


def run(capsys, cfg, *action) -> tuple[int, dict]:
    code = main(["-c", str(cfg), "app", *action])
    return code, json.loads(capsys.readouterr().out)


def test_get_before_any_config(tmp_path, capsys):
    code, s = run(capsys, tmp_path / "none.yaml", "get")
    assert code == 0 and not s["exists"] and s["sources"] == [] and s["edited_dir"] is None
    assert s["profile"] == "natural" and "natural" in s["profiles"] and s["strictness"] == "conservative"


def test_set_merges_and_keeps_unmanaged_keys(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cam = tmp_path / "cam"
    cam.mkdir()
    cfg.write_text(yaml.safe_dump({"sources": [str(cam)], "output_root": str(tmp_path / "out"),
                                   "state_dir": str(tmp_path / "st"), "jpeg_quality": 92,
                                   "enhancement": {"device": "cpu"}}))
    code, s = run(capsys, cfg, "set", json.dumps({"rejected_dir": str(tmp_path / "rej"), "strictness": "balanced",
                                                  "profile": "subtle", "semantic_enabled": True}))
    assert code == 0, s
    raw = yaml.safe_load(cfg.read_text())
    assert "output_root" not in raw
    assert raw["edited_dir"] == str(tmp_path / "out" / "Images Edited")      # the other folder stays put
    assert raw["rejected_dir"] == str(tmp_path / "rej")
    assert raw["jpeg_quality"] == 92 and raw["enhancement"]["device"] == "cpu"
    assert raw["enhancement"]["semantic"] == {"enabled": True}
    assert s["strictness"] == "balanced" and s["profile"] == "subtle" and s["agent_restarted"] in (True, False)


@pytest.mark.parametrize("changes, message", [
    ({"edited_dir": "SAME", "rejected_dir": "SAME"}, "must be different"),
    ({"edited_dir": "CAM"}, "output"),
    ({"strictness": "brutal"}, "strictness"),
    ({"profile": "vivid"}, "profile"),
])
def test_set_refuses_bad_settings_and_leaves_file(tmp_path, capsys, changes, message):
    cfg = tmp_path / "c.yaml"
    cam = tmp_path / "cam"
    cam.mkdir()
    original = yaml.safe_dump({"sources": [str(cam)], "edited_dir": str(tmp_path / "e"),
                               "rejected_dir": str(tmp_path / "r"), "state_dir": str(tmp_path / "st")})
    cfg.write_text(original)
    changes = {k: str(tmp_path / "same") if v == "SAME" else str(cam) if v == "CAM" else v for k, v in changes.items()}
    code, s = run(capsys, cfg, "set", json.dumps(changes))
    assert code == 2 and message in s["error"]
    assert cfg.read_text() == original


def test_partial_config_is_allowed_but_complete_one_is_fully_checked(tmp_path):
    appapi.validate(appapi.apply({}, {"sources": [str(tmp_path)], "edited_dir": str(tmp_path / "e")}))
    with pytest.raises(ConfigError):   # complete: the daemon's own loader runs
        appapi.validate(appapi.apply({}, {"sources": [str(tmp_path / "x")], "edited_dir": str(tmp_path),
                                          "rejected_dir": str(tmp_path / "r")}))


@needs_exiftool
def test_status_lists_recent_with_outcomes(env, capsys):
    make_jpeg(env.src / "DSC0001.ARW")
    proc = env.make()
    proc.drain(wait_unsettled=False, max_wait=0)
    cfg = env.tmp / "app.yaml"
    cfg.write_text(yaml.safe_dump({"sources": [str(env.src)], "output_root": str(env.out),
                                   "state_dir": str(env.tmp / "state")}))
    code, st = run(capsys, cfg, "status")
    assert code == 0 and st["configured"] and not st["running"]
    assert st["counts"]["edited"] == 1 and st["counts"]["rejected"] == 0
    item = st["recent"][0]
    assert item["outcome"] == "edited" and item["output"].endswith("DSC0001.jpg") and item["reasons"] == []


def test_status_without_config(tmp_path, capsys):
    code, st = run(capsys, tmp_path / "none.yaml", "status")
    assert code == 0 and not st["configured"] and st["recent"] == []


def test_folders_can_be_chosen_one_at_a_time(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cam = tmp_path / "cam"
    cam.mkdir()
    code, s = run(capsys, cfg, "set", json.dumps({"edited_dir": str(tmp_path / "e")}))
    assert code == 0, s
    assert s["edited_dir"] == str(tmp_path / "e") and s["error"] is None
    assert s["missing"] == ["camera folder", "rejected folder"]
    code, st = run(capsys, cfg, "status")
    assert not st["configured"] and st["problems"] == []
    code, s = run(capsys, cfg, "set", json.dumps({"rejected_dir": str(tmp_path / "e")}))
    assert code == 2 and "different" in s["error"]                 # still checked while partial
    run(capsys, cfg, "set", json.dumps({"sources": [str(cam)]}))
    code, s = run(capsys, cfg, "set", json.dumps({"rejected_dir": str(tmp_path / "r")}))
    assert code == 0 and s["missing"] == [] and s["sources"] == [str(cam)] and s["edited_dir"] == str(tmp_path / "e")


def test_tools_reports_missing_rawtherapee_before_any_folder_is_chosen(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"engine": {"rawtherapee_cli": str(tmp_path / "nope")}}))
    code, t = run(capsys, cfg, "tools")
    assert code == 0 and t["rawtherapee"] is None and "not found" in t["rawtherapee_error"]


def test_bundled_exiftool_wins_over_path_but_not_over_config(tmp_path, monkeypatch):
    from autophoto import config
    tool = tmp_path / "engine" / "exiftool" / "exiftool"
    tool.parent.mkdir(parents=True)
    tool.touch(mode=0o755)
    monkeypatch.setattr(config.sys, "base_prefix", str(tmp_path / "engine" / "python"))
    assert config.find_exiftool(None) == str(tool)
    assert config.find_exiftool("/x/exiftool") == "/x/exiftool"


def test_agent_whose_app_is_gone_is_reported(tmp_path, monkeypatch):
    import plistlib
    import sys

    from autophoto import launchd
    plist = tmp_path / "a.plist"
    monkeypatch.setattr(launchd, "plist_path", lambda: plist)
    assert launchd.missing_interpreter() is None
    plist.write_bytes(plistlib.dumps({"ProgramArguments": [str(tmp_path / "gone")]}))
    assert launchd.missing_interpreter() == str(tmp_path / "gone")
    plist.write_bytes(plistlib.dumps({"ProgramArguments": [sys.executable]}))
    assert launchd.missing_interpreter() is None


def test_tools_does_not_accept_a_rawtherapee_that_cannot_start(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"engine": {"rawtherapee_cli": "/usr/bin/false"}}))
    code, t = run(capsys, cfg, "tools")
    assert code == 0 and t["rawtherapee"] is None and "did not start" in t["rawtherapee_error"]
