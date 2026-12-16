"""Read-only checks on the real events (no model is trained or changed here).

A. Order book in calm vs the first minute after CPI (Binance BTCUSDT perp, 2026-12-10).
   Source: data/grid/chd/cpi_2026-12-10.feather (100 ms grid of the top-10 book plus trades).
B. Skill over the base rate on the 6 Binance real-event runs that kept per-second logs.
   skill_w = 1 - mean log loss_w / H(class mix_w), the Murphy-style relative skill the slow
   path already uses. H(class mix_w) is the log loss of a forecaster that knew the window's
   down / flat / up mix in advance, so skill > 0 means the model beat that hindsight forecast.
   95% CIs: 1-minute block bootstrap, 2000 resamples, seed 42.

python -m triage.experiments.event_regimes  ->  results/event_regimes/{book_regimes,base_rate_skill}.json
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "event_regimes"
LOGS = ROOT / "results" / "v4" / "sacred" / "binance_logs"
RUNS = {
    "cpi_2026-11-10": "CPI 10 Nov (model 9 d old)",
    "cpi_2026-12-10": "CPI 10 Dec (model 39 d old)",
    "fomc_2026-12-09": "FOMC 9 Dec (model 38 d old)",
    "crash_2026-12-03": "Crash 3 Dec (model 32 d old)",
    "fomc_2026-12-09_champ1201": "FOMC 9 Dec (model 8 d old)",
    "cpi_2026-12-10_champ1201": "CPI 10 Dec (model 9 d old)",
}
WINDOWS = {"before_40m": (-2400, 0), "first_10m": (0, 600), "first_60m": (0, 3600)}
T0_IDX = 3600  # every saved log starts 60 min before the event second


def _entropy(y: np.ndarray) -> float:
    fr = np.bincount(y.astype(int), minlength=3) / len(y)
    fr = fr[fr > 0]
    return float(-(fr * np.log(fr)).sum())


def _skill(ll: np.ndarray, y: np.ndarray) -> float:
    return 1.0 - float(np.mean(ll)) / _entropy(y)


def book_regimes() -> dict:
    t = feather.read_table(ROOT / "data" / "grid" / "chd" / "cpi_2026-12-10.feather").to_pydict()
    ts = np.asarray(t["ts"], dtype=np.int64)
    t0 = int(dt.datetime(2026, 12, 10, 13, 30, tzinfo=dt.timezone.utc).timestamp() * 1000)
    bq = np.array([t[f"bq{k}"] for k in range(10)], dtype=float).T
    aq = np.array([t[f"aq{k}"] for k in range(10)], dtype=float).T
    bp = np.array([t[f"bp{k}"] for k in range(10)], dtype=float).T
    ap = np.array([t[f"ap{k}"] for k in range(10)], dtype=float).T
    mid = (bp[:, 0] + ap[:, 0]) / 2
    spread = (ap[:, 0] - bp[:, 0]) / mid * 1e4
    trades = np.asarray(t["n_trades"], dtype=float)
    vol = np.asarray(t["buy_qty"], dtype=float) + np.asarray(t["sell_qty"], dtype=float)
    out = {"source": "data/grid/chd/cpi_2026-12-10.feather", "event_utc": "2026-12-10 13:30:00"}
    for name, (a, b) in {"calm_13:00-13:20": (-1800, -600), "shock_13:30:00-13:31:00": (0, 60),
                         "shock_13:30-13:35": (0, 300)}.items():
        m = (ts >= t0 + a * 1000) & (ts < t0 + b * 1000)
        secs = b - a
        out[name] = {
            "rows": int(m.sum()),
            "bid_qty_btc_median_by_level": [round(float(np.median(bq[m, k])), 4) for k in range(10)],
            "ask_qty_btc_median_by_level": [round(float(np.median(aq[m, k])), 4) for k in range(10)],
            "ask_offset_bps_median_by_level": [round(float(np.median((ap[m, k] - mid[m]) / mid[m] * 1e4)), 3) for k in range(10)],
            "bid_offset_bps_median_by_level": [round(float(np.median((mid[m] - bp[m, k]) / mid[m] * 1e4)), 3) for k in range(10)],
            "touch_qty_btc_median": round(float(np.median(bq[m, 0] + aq[m, 0]) / 2), 3),
            "top10_qty_btc_median_per_side": round(float(np.median((bq[m].sum(1) + aq[m].sum(1)) / 2)), 3),
            "spread_bps_p50": round(float(np.median(spread[m])), 3),
            "spread_bps_p90": round(float(np.percentile(spread[m], 90)), 3),
            "trades_per_s": round(float(trades[m].sum() / secs), 1),
            "btc_traded_per_s": round(float(vol[m].sum() / secs), 2),
            "mid_range_bps": round(float((mid[m].max() - mid[m].min()) / np.median(mid[m]) * 1e4), 1),
        }
    return out


def base_rate_skill(n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    res = {"definition": "skill = 1 - mean log loss / entropy of the window's realised down/flat/up mix",
           "ci": "95% 1-minute block bootstrap, 2000 resamples, seed 42", "runs": {}}
    for run, label in RUNS.items():
        tr = feather.read_table(LOGS / run / "triage_v4_combined_seconds.feather").to_pydict()
        fr = feather.read_table(LOGS / run / "frozen_seconds.feather").to_pydict()
        y = np.asarray(tr["y_last"], dtype=float)
        ll = {"frozen": np.asarray(fr["ll"], dtype=float), "triage": np.asarray(tr["ll"], dtype=float)}
        row = {"label": label}
        for wname, (a, b) in WINDOWS.items():
            s = slice(T0_IDX + a, T0_IDX + b)
            ok = np.isfinite(y[s]) & np.isfinite(ll["frozen"][s]) & np.isfinite(ll["triage"][s])
            yw = y[s][ok]
            lw = {k: v[s][ok] for k, v in ll.items()}
            n_min = len(yw) // 60
            blocks = np.arange(n_min * 60).reshape(n_min, 60)
            point = {k: _skill(v, yw) for k, v in lw.items()}
            boots = {k: [] for k in lw}
            diffs = []
            for _ in range(n_boot):
                idx = blocks[rng.integers(0, n_min, n_min)].ravel()
                sk = {k: _skill(v[idx], yw[idx]) for k, v in lw.items()}
                for k in lw:
                    boots[k].append(sk[k])
                diffs.append(sk["triage"] - sk["frozen"])
            row[wname] = {
                "seconds": int(len(yw)),
                "class_mix_down_flat_up": [round(float(x), 3) for x in np.bincount(yw.astype(int), minlength=3) / len(yw)],
                "base_rate_logloss": round(_entropy(yw), 4),
                **{f"{k}_logloss": round(float(np.mean(v)), 4) for k, v in lw.items()},
                **{f"{k}_skill": round(point[k], 4) for k in lw},
                **{f"{k}_skill_ci": [round(float(np.percentile(boots[k], q)), 4) for q in (2.5, 97.5)] for k in lw},
                "triage_minus_frozen_skill_ci": [round(float(np.percentile(diffs, q)), 4) for q in (2.5, 97.5)],
            }
        res["runs"][run] = row
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    book = book_regimes()
    (OUT / "book_regimes.json").write_text(json.dumps(book, indent=1))
    skill = base_rate_skill()
    (OUT / "base_rate_skill.json").write_text(json.dumps(skill, indent=1))
    for run, row in skill["runs"].items():
        print(row["label"])
        for w in WINDOWS:
            r = row[w]
            print(f"  {w:11s} base {r['base_rate_logloss']:.3f} | frozen {r['frozen_logloss']:.3f} skill {r['frozen_skill']:+.3f} "
                  f"{r['frozen_skill_ci']} | triage {r['triage_logloss']:.3f} skill {r['triage_skill']:+.3f} {r['triage_skill_ci']}"
                  f" | diff CI {r['triage_minus_frozen_skill_ci']}")
    c, s = book["calm_13:00-13:20"], book["shock_13:30:00-13:31:00"]
    print("book calm vs first minute:", {k: (c[k], s[k]) for k in c if not k.endswith("level") and k != "rows"})


if __name__ == "__main__":
    main()
