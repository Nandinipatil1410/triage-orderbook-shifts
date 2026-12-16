"""Paired December 4 BTC crash diagnostic. Does not write to the event archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.data import load_features
from triage.demo_assets import load_config, load_setup, utc_ms
from triage.features import FEATURES
from triage.stream import Policy, RPS, simulate


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return max((int(b - a) for a, b in zip(edges[::2], edges[1::2])), default=0)


def compare(output, extend=False):
    event = "crash_2026-12-04"
    onset = utc_ms("2026-12-04 22:00:00")
    data = load_features("chd", event)
    duration = 3600
    if extend:
        duration = int((data.ts.max() - onset) // 1000)
    frame = data[(data.ts > onset - 3_600_000) & (data.ts <= onset + duration * 1000)]
    if duration < 3600 or len(frame) != (3600+duration)*RPS or not (np.diff(frame.ts) == 100).all():
        raise ValueError("need a continuous 100 ms recording with at least one hour on each side")
    x, y = frame[FEATURES].to_numpy(float), frame.y.to_numpy(int)
    setup = load_setup("2026-11-01")
    cfg = load_config()
    output.mkdir(parents=True, exist_ok=True)
    archive = Path("reports/finals_extra/logs") / event / "triage_v4_combined_seconds.feather"
    results = {}
    for name, factory in (("v4", Policy.v4_hedge), ("v4_1", Policy.hardened)):
        def run(enabled):
            policy = factory(recover_trust=enabled)
            return simulate(x, y, setup.champion(), setup.thr, setup.tau, cfg, policy,
                            v4_calib=setup.v4_calib, stressed_head=setup.stressed())

        old, new = run(False), run(True)
        np.testing.assert_array_equal(old.P, new.P)
        np.testing.assert_array_equal(old.version_idx, new.version_idx)
        for field, values in old.sec.items():
            np.testing.assert_array_equal(values, new.sec[field], err_msg=field)
        if old.events != new.events or old.versions != new.versions:
            raise AssertionError("trust feedback changed a repair decision")
        if name == "v4" and archive.exists():
            saved = pd.read_feather(archive)
            np.testing.assert_array_equal(old.low_trust[:len(saved)*RPS:RPS], saved.low_trust.to_numpy())
            np.testing.assert_allclose(old.P[RPS-1:len(saved)*RPS:RPS], saved[["p_down", "p_flat", "p_up"]],
                                       rtol=0, atol=1e-6)

        rows = pd.DataFrame({
            "second_from_crash": np.arange(len(frame)//RPS) - 3600,
            "utc_first_tick": pd.to_datetime(frame.ts.to_numpy()[::RPS], unit="ms", utc=True),
            "before": old.low_trust[::RPS], "after": new.low_trust[::RPS],
            **{k: new.sec[k] for k in ("temperature", "trust_skill", "w_defensive",
                                        "trust_blocked", "trust_clear_s", "trust_recovered")},
        })
        rows.to_csv(output / f"{name}_trust.csv", index=False)
        hour = rows.iloc[3600:7200]
        high = hour.temperature > factory().l1_t_escalate
        clear = (hour.trust_blocked == 0) & high
        results[name] = dict(
            seconds=len(hour), before_low_s=int(hour.before.sum()), after_low_s=int(hour.after.sum()),
            recovered_s=int(hour.trust_recovered.sum()), high_temperature_s=int(high.sum()),
            high_temp_without_other_alarm_s=int(clear.sum()),
            longest_clear_below_resume_s=longest(clear & (hour.w_defensive < factory().trust_resume_weight)),
            best_qualifying_streak_s=int(hour.trust_clear_s.max()),
            changed_forecasts=int(np.any(old.P != new.P, axis=1).sum()),
            repair_events_identical=True, historical_archive_checked=name == "v4" and archive.exists())
        if extend:
            tail = rows.iloc[7200:]
            released = tail[tail.trust_recovered > 0]
            results[name]["after_hour"] = dict(
                seconds=len(tail), before_low_s=int(tail.before.sum()), after_low_s=int(tail.after.sum()),
                best_streak_s=int(tail.trust_clear_s.max()), recovered_s=len(released),
                first_utc=str(released.utc_first_tick.iloc[0]) if len(released) else None)
        print(name, results[name], flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/trust_dec04"))
    parser.add_argument("--extend", action="store_true", help="also check the remaining full seconds")
    args = parser.parse_args()
    compare(args.out / "extended" if args.extend else args.out, args.extend)
