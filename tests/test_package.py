"""The `triage` command and the files it ships with must work from any folder."""
from __future__ import annotations

import runpy
import webbrowser
from pathlib import Path

import pytest

from triage import __version__
from triage.cli import COMMANDS, main
from triage.paths import asset

ROOT = Path(__file__).resolve().parent.parent


def test_help_lists_every_command(capsys):
    assert main([]) == 0
    text = capsys.readouterr().out
    assert all(f"triage {c}" in text for c in COMMANDS) and text.isascii()
    assert main(["nonsense"]) == 2
    assert main(["--version"]) == 0 and __version__ in capsys.readouterr().out


def test_models_and_config_load_from_another_folder(tmp_path, monkeypatch):
    from triage.demo_assets import MODEL_DAYS, load_config, load_setup
    monkeypatch.chdir(tmp_path)
    assert load_config()["labels"]["k"] > 0
    for day in MODEL_DAYS:
        s = load_setup(day)
        assert s.champion().booster.num_feature() == s.stressed().booster.num_feature() == 20


def test_dashboard_saved_opens_the_local_page(tmp_path, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.chdir(tmp_path)
    assert main(["dashboard", "--saved"]) == 0
    assert opened[0].startswith("file:") and opened[0].endswith("results/dashboard/index.html")


def test_the_wheel_lists_every_file_the_demo_loads(monkeypatch):
    import setuptools

    from triage import demo_assets as d
    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)
    shipped = {asset(a) for a in runpy.run_path(str(ROOT / "setup.py"))["ASSETS"]}
    needed = [asset("config/default.yaml"), Path(f"{d.STRESSED}.txt"), Path(f"{d.STRESSED}_prior.npy")]
    needed += [d.MODEL_DIR / f"lgbm_{m}.txt" for m in d.MODEL_DAYS] + [d.calib_path(m) for m in d.MODEL_DAYS]
    needed += [d.story_path(n) for n in d.STORIES] + [d.recording_path(n) for n in d.RECORDINGS]
    needed += [d.EVENT_LOGS / s.saved_run / "triage_v4_combined_events.json" for s in d.STORIES.values()]
    assert shipped == set(needed)


@pytest.mark.parametrize("name", ["fomc", "quiet"])
def test_demo_recording_is_an_exact_cut_of_the_original(name):
    from triage.demo_assets import RECORDINGS, recording_path, utc_ms
    from triage.raw_io import iter_raw
    r = RECORDINGS[name]
    part = asset(f"data/raw/BTCUSDT/{r.parts[0]}.jsonl.gz")
    if not part.exists() or not recording_path(name).exists():
        pytest.skip("needs our own recordings")
    cut = iter_raw(recording_path(name))
    seen_snapshot = False
    n = 0
    for rec in iter_raw(part):
        if rec[0] < utc_ms(r.start_utc) * 1_000_000:
            continue
        assert next(cut) == rec
        seen_snapshot |= rec[1] == "snap"
        n += 1
        if n >= 20_000:
            break
    assert seen_snapshot           # the book can sync from the first minute
