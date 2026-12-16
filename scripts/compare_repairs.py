"""Paired v4.1 development check. Run from root for each of 2026-{08,09,10}-01.

python scripts/compare_repairs.py 2026-08-01 tmp/dev08.csv
Each stream has one warm-up hour and one measurement hour. The four fixed slots
retain the duplicate Calm and the same updating Defensive prior, with no repairs.
A negative loss difference favors the policy. These dates overlap tuning data.
"""
import argparse
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triage.adapt import Champion
from triage.data import load_arrays, split_masks
from triage.experts import ensure_stressed_head
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import calibrate_arrays, calibrate_v4_arrays
from triage.stream import Policy, simulate

DAYS = ("2026-08-01", "2026-09-01", "2026-10-01")
N = 36_000  # one hour on the 100 ms grid


def load_day(day, cfg, calibrate):
    data = load_arrays("tardis", day)
    split = cfg["split"]
    tr, va, te = split_masks(data["ts"], tuple(split["fracs"]), split["purge_ms"])
    sample = tuple(data[key][te][:2*N].copy() for key in ("X", "y", "fwd_bps"))
    if len(sample[0]) < 2*N:
        raise ValueError(f"{day} has less than two test hours")
    if not calibrate:
        return sample, None
    booster = lgb.Booster(model_file=f"results/models/lgbm_{day}.txt")
    x, y = data["X"], data["y"]
    thr, tau, _, prior, _ = calibrate_arrays(x[tr], y[tr], x[va], y[va], booster, cfg)
    calibration = calibrate_v4_arrays(x[tr], x[va], y[va], booster, cfg)
    return sample, (thr, tau, prior, calibration)


def episodes(day, samples, k):
    """Build the same 8, 6 and 3 streams as the earlier development comparisons."""
    x, y, forward = samples[day]
    month = day[5:7]
    band = 3 * k * x[N:, FEATURES.index("vol_5m")]
    wide = np.where(forward[N:] > band, 2, np.where(forward[N:] < -band, 0, 1))
    yield f"flip {month}", x, np.r_[y[:N], 2 - y[N:]]
    yield f"wide band {month}", x, np.r_[y[:N], wide]
    yield f"no shift {month}", x, y
    for other in sorted(d for d in samples if d > day):
        ox, oy, _ = samples[other]
        label = other[5:7]
        yield (f"splice {month} to {label}", np.vstack((x[:N], ox[:N])),
               np.r_[y[:N], oy[:N]])
        spike = 6_000
        yield (f"spike {month} with {label}", np.vstack((x[:N], ox[:spike], x[N:2*N-spike])),
               np.r_[y[:N], oy[:spike], y[N:2*N-spike]])
    index = DAYS.index(day)
    if index + 1 < len(DAYS):
        other = DAYS[index + 1]
        ox, oy, _ = samples[other]
        block = N // 3
        yield (f"alternating {month} and {other[5:7]}",
               np.vstack((x[:N], ox[:block], x[N:N+block], ox[block:2*block])),
               np.r_[y[:N], oy[:block], y[N:N+block], oy[block:2*block]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", choices=DAYS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    day, out = args.day, args.out
    if out.exists():
        parser.error("Use a fresh output filename")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    stressed, _ = ensure_stressed_head(DAYS[0], cfg, source="tardis",
                                       train_days=["2025-12-01", "2026-02-01"])
    samples = {}
    samples[day], cal = load_day(day, cfg, True)
    for later in DAYS[DAYS.index(day)+1:]:
        samples[later], _ = load_day(later, cfg, False)
    rows = []
    for name, x, y in episodes(day, samples, cfg["labels"]["k"]):
        model = lgb.Booster(model_file=f"results/models/lgbm_{day}.txt")
        frozen = row_log_loss(y, Champion(model, train_prior=cal[2]).proba(x))
        for policy in (Policy.hardened(), Policy.frozen_duplicate(), Policy.v4_hedge()):
            start = time.perf_counter()
            log = simulate(x, y, Champion(model, train_prior=cal[2]), cal[0], cal[1],
                           cfg, policy, v4_calib=cal[3], stressed_head=stressed)
            diff = row_log_loss(y, log.P.astype(np.float64)) - frozen
            accepted = [e["level"] for e in log.events if e["kind"] == "promote"]
            rows.append(dict(stream=name, version=policy.name,
                             d10=diff[N:N+6000].mean(), d60=diff[N:2*N].mean(),
                             L1=accepted.count(1), L2=accepted.count(2), L3=accepted.count(3),
                             unsupported=sum(e.get("reason")=="insufficient_directional_support" for e in log.events),
                             seconds=round(time.perf_counter()-start, 2)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
