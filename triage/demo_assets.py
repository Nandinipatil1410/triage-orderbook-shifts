"""Files the live demo needs, prepared once and stored as plain numpy archives.

    python -m triage.demo_assets            # build everything that is missing
    python -m triage.demo_assets --force    # rebuild all of it

Why a separate step: the demo has to start quickly, offline, and without pandas (Windows Smart App
Control has blocked pandas on the presenting laptop more than once). So the calibration of each
champion and the 2-hour feature stream of each real event are computed here and saved as .npz.

Nothing is tuned here. `calibrate_arrays` / `calibrate_v4_arrays` are the functions the one-shot
evaluation uses, on the same blocks of the champion's own training day.

    results/demo/calib_<model day>.npz      thresholds, base rates and KS reference (small)
    data/demo/story_<name>.npz              2 h of evaluated 100 ms rows around an event (git-ignored)
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import yaml

from triage.adapt import Champion
from triage.features import FEATURES
from triage.paths import asset

CALIB_DIR = asset("results/demo")
STORY_DIR = asset("data/demo")
MODEL_DIR = asset("results/models")
EVENT_LOGS = asset("results/v4/sacred/binance_logs")   # saved events of the evaluated runs
# Stressed forecaster of every real-event run: trained only on these two earlier volatile days.
STRESSED = MODEL_DIR / "v4" / "lgbm_stressed_tardis_2025-12-01_2026-02-01"
STRESSED_DAYS = ("2025-12-01", "2026-02-01")
MODEL_DAYS = ("2026-11-01", "2026-12-01")
WARM_PRE_S, POST_S = 3600, 3600    # same 2-hour layout as the evaluation


@dataclass(frozen=True)
class Story:
    title: str
    features: str      # file in data/features/chd
    t0_utc: str        # release time
    model_day: str     # champion used in the evaluated run
    saved_run: str     # folder in results/v4/sacred/binance_logs
    show: tuple[int, int]   # default seconds to show, relative to t0


STORIES = {
    "cpi": Story("US CPI release, 10 Dec 2026, Binance BTCUSDT", "cpi_2026-12-10",
                 "2026-12-10 13:30:00", "2026-12-01", "cpi_2026-12-10_champ1201", (-60, 780)),
    "cpi-nov": Story("US CPI release, 10 Nov 2026, Binance BTCUSDT", "cpi_2026-11-10",
                     "2026-11-10 13:30:00", "2026-11-01", "cpi_2026-11-10", (-60, 780)),
    "fomc": Story("FOMC decision, 9 Dec 2026, Binance BTCUSDT", "fomc_2026-12-09",
                  "2026-12-09 19:00:00", "2026-11-01", "fomc_2026-12-09", (-60, 780)),
}


def utc_ms(text: str) -> int:
    """'YYYY-MM-DD HH:MM[:SS]' (UTC) -> epoch ms."""
    text = text.replace("T", " ")
    fmt = "%Y-%m-%d %H:%M:%S" if text.count(":") == 2 else "%Y-%m-%d %H:%M"
    return calendar.timegm(time.strptime(text, fmt)) * 1000


def load_config() -> dict:
    return yaml.safe_load(asset("config/default.yaml").read_text("utf-8"))


def load_booster(path: Path) -> lgb.Booster:
    """Through the text, because LightGBM itself cannot open every path (accents, other scripts)."""
    return lgb.Booster(model_str=path.read_text("utf-8"))


# ------------------------------------------------------------------ calibration
def calib_path(day: str) -> Path:
    return CALIB_DIR / f"calib_{day}.npz"


def build_calib(day: str, cfg: dict) -> Path:
    from triage.data import load_arrays, split_masks
    from triage.experiments.trading_eval import calibrate_trading_thresholds
    from triage.shifts import calibrate_arrays, calibrate_v4_arrays

    booster = lgb.Booster(model_file=str(MODEL_DIR / f"lgbm_{day}.txt"))
    d = load_arrays("tardis", day)
    tr, va, _ = split_masks(d["ts"], tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
    Xtr, ytr, Xv, yv = d["X"][tr], d["y"][tr], d["X"][va], d["y"][va]
    thr, tau, _, prior, _ = calibrate_arrays(Xtr, ytr, Xv, yv, booster, cfg)
    v4 = calibrate_v4_arrays(Xtr, Xv, yv, booster, cfg)
    ks = v4["ks_ref"]
    theta = calibrate_trading_thresholds(booster.predict(Xv), mm_uptime_target=0.80,
                                         taker_active_target=0.10)["theta_mm"]
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        calib_path(day), thr=thr, tau=tau, prior=prior, theta_mm=theta,
        tau_down=v4["tau_down"], val_skill=v4["val_skill"],
        ks_ref_sorted=np.stack(ks["ref_sorted"]), ks_feat_scales=ks["feat_scales"],
        ks_thresholds=ks["thresholds"], ks_family_thresholds=ks["family_thresholds"],
        ks_min_families=ks["min_families"],
    )
    return calib_path(day)


@dataclass
class Setup:
    """One frozen TRIAGE v4 setup, exactly as evaluated."""
    model_day: str
    thr: np.ndarray
    tau: float
    prior: np.ndarray
    theta_mm: float
    v4_calib: dict
    stressed_prior: np.ndarray

    def champion(self) -> Champion:
        return Champion(load_booster(MODEL_DIR / f"lgbm_{self.model_day}.txt"), train_prior=self.prior)

    def stressed(self) -> Champion:
        return Champion(load_booster(Path(f"{STRESSED}.txt")), 1.0, train_prior=self.stressed_prior)


def load_setup(day: str) -> Setup:
    p = calib_path(day)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Run: python -m triage.demo_assets")
    with np.load(p) as z:
        return Setup(
            model_day=day, thr=z["thr"], tau=float(z["tau"]), prior=z["prior"], theta_mm=float(z["theta_mm"]),
            v4_calib=dict(
                tau_down=float(z["tau_down"]), val_skill=float(z["val_skill"]),
                ks_ref=dict(ref_sorted=list(z["ks_ref_sorted"]), feat_scales=z["ks_feat_scales"],
                            thresholds=z["ks_thresholds"], family_thresholds=z["ks_family_thresholds"],
                            min_families=int(z["ks_min_families"])),
            ),
            stressed_prior=np.load(f"{STRESSED}_prior.npy"),
        )


# ------------------------------------------------------------------ story streams
def story_path(name: str) -> Path:
    return STORY_DIR / f"story_{name}.npz"


def build_story(name: str) -> Path:
    from triage.data import load_arrays
    s = STORIES[name]
    d = load_arrays("chd", s.features)
    t0 = utc_ms(s.t0_utc)
    keep = (d["ts"] > t0 - WARM_PRE_S * 1000) & (d["ts"] <= t0 + POST_S * 1000)
    out = {k: v[keep] for k, v in d.items()}
    need = (WARM_PRE_S + POST_S) * 10
    if len(out["ts"]) != need or not (np.diff(out["ts"]) == 100).all():
        raise ValueError(f"{name}: stream is incomplete ({len(out['ts'])} of {need} rows)")
    STORY_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(story_path(name), features=np.array(FEATURES), **out)
    return story_path(name)


def load_story(name: str) -> dict[str, np.ndarray]:
    p = story_path(name)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Run: python -m triage.demo_assets")
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    if list(d.pop("features")) != FEATURES:
        raise ValueError(f"{p} was built with a different feature list. Rebuild it with --force.")
    return d


# ------------------------------------------------------------------ raw recordings
@dataclass(frozen=True)
class Recording:
    """An unbroken stretch of our own recording, starting just before an order book snapshot."""
    parts: tuple[str, ...]
    start_utc: str
    stop_utc: str


RECORDINGS = {
    "fomc": Recording(("2026-12-09/20261209T080233Z_p0010", "2026-12-09/20261209T080233Z_p0011"),
                      "2026-12-09 18:37:50", "2026-12-09 19:13:51"),
    "quiet": Recording(("2026-12-08/20261208T170501Z_p0005",),
                       "2026-12-08 21:59:55", "2026-12-08 22:40:00"),
}


def recording_path(name: str) -> Path:
    return STORY_DIR / f"raw_{name}.jsonl.gz"


def build_recording(name: str) -> Path:
    """Cut the stretch out of the hourly files. Every line is copied exactly as it was received."""
    r = RECORDINGS[name]
    lo, hi = utc_ms(r.start_utc) * 1_000_000, utc_ms(r.stop_utc) * 1_000_000
    STORY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = recording_path(name).with_suffix(".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0) as out:
        for part in r.parts:
            with gzip.open(asset(f"data/raw/BTCUSDT/{part}.jsonl.gz"), "rb") as fh:
                for line in fh:
                    if lo <= int(line[5:line.index(b",", 5)]) <= hi:
                        out.write(line)
    tmp.replace(recording_path(name))
    return recording_path(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="rebuild files that already exist")
    a = ap.parse_args()
    cfg = load_config()
    jobs = [(calib_path(d), lambda d=d: build_calib(d, cfg)) for d in MODEL_DAYS]
    jobs += [(story_path(n), lambda n=n: build_story(n)) for n in STORIES]
    jobs += [(recording_path(n), lambda n=n: build_recording(n)) for n in RECORDINGS]
    for path, job in jobs:
        if path.exists() and not a.force:
            print(f"ok      {path.as_posix()}")
            continue
        t = time.perf_counter()
        job()
        print(f"built   {path.as_posix()}  ({path.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - t:.1f} s)")


if __name__ == "__main__":
    main()
