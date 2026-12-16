"""Causal features and volatility-scaled labels on the 100 ms grid.

Every feature at row t uses rows <= t only, and no window ever spans a gap
(a gap = ts not advancing by exactly 100 ms; see triage.grid.segments).
Windows are in 100 ms ticks: 10 = 1 s, 50 = 5 s, 300 = 30 s, 3000 = 5 min.

Label (target): mid-price direction 1 s ahead.
    fwd = log(mid[t+10] / mid[t]) in basis points
    band = label_k * sigma_1s(t)  where sigma_1s is the recent (5 min) volatility of
           1-s mid moves, known at t  ->  the flat band widens when the market is jumpy
    y = 0 down (fwd < -band), 1 flat, 2 up (fwd > band)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from triage.grid import LEVELS, segments

if TYPE_CHECKING:  # type hints only: the live demo must start without pandas
    import pandas as pd

FEATURES = [
    "spread_bps", "qi1", "depth_imb5", "depth_imb10", "log_depth_bid10", "log_depth_ask10",
    "micro_dev_bps", "ofi_1s", "ofi_5s", "ofi_30s", "tflow_1s", "tflow_5s", "tflow_30s",
    "log_tvol_5s", "ret_1s", "ret_5s", "ret_30s", "vol_30s", "vol_5m", "upd_rate_5s",
]
MAX_WINDOW = 3000  # longest look-back (5 min); rows before that in a segment have NaNs


def _pos_in_segment(seg: np.ndarray) -> np.ndarray:
    """0,1,2,... counting rows since the start of each segment."""
    idx = np.arange(len(seg))
    starts = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(seg)]))
    return idx - first


def roll_sum(x: np.ndarray, n: int, pos: np.ndarray) -> np.ndarray:
    """Sum of x over the last n rows (t-n+1..t); NaN unless the window lies in one segment."""
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(x, nan=0.0))]
    out = cs[n:] - cs[:-n]
    out = np.r_[np.full(n - 1, np.nan), out]
    out[pos < n - 1] = np.nan
    return out


def lag(x: np.ndarray, n: int, pos: np.ndarray) -> np.ndarray:
    out = np.r_[np.full(n, np.nan), x[:-n]]
    out[pos < n] = np.nan
    return out


def compute_features(g: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd
    ts = g["ts"].to_numpy(np.int64)
    seg = segments(ts)
    pos = _pos_in_segment(seg)
    bp = g[[f"bp{i}" for i in range(LEVELS)]].to_numpy()
    bq = g[[f"bq{i}" for i in range(LEVELS)]].to_numpy()
    ap = g[[f"ap{i}" for i in range(LEVELS)]].to_numpy()
    aq = g[[f"aq{i}" for i in range(LEVELS)]].to_numpy()
    b0, a0, qb, qa = bp[:, 0], ap[:, 0], bq[:, 0], aq[:, 0]
    mid = (b0 + a0) / 2
    lmid = np.log(mid)
    f = {}

    # --- book shape
    f["spread_bps"] = (a0 - b0) / mid * 1e4
    f["qi1"] = (qb - qa) / (qb + qa)
    db5, da5 = bq[:, :5].sum(1), aq[:, :5].sum(1)
    db10, da10 = bq.sum(1), aq.sum(1)
    f["depth_imb5"] = (db5 - da5) / (db5 + da5)
    f["depth_imb10"] = (db10 - da10) / (db10 + da10)
    f["log_depth_bid10"] = np.log(db10)
    f["log_depth_ask10"] = np.log(da10)
    micro = (a0 * qb + b0 * qa) / (qb + qa)
    f["micro_dev_bps"] = (micro - mid) / mid * 1e4

    # --- order-flow imbalance at the best level (Cont, Kukanov & Stoikov 2014),
    #     between consecutive 100 ms book states, normalised by recent L1 depth
    pb, pq_b, pa, pq_a = lag(b0, 1, pos), lag(qb, 1, pos), lag(a0, 1, pos), lag(qa, 1, pos)
    e = ((b0 >= pb) * qb - (b0 <= pb) * pq_b - (a0 <= pa) * qa + (a0 >= pa) * pq_a)
    e = np.where(np.isnan(pb), np.nan, e)
    l1_depth = roll_sum((qb + qa) / 2, 300, pos) / 300
    for name, n in (("ofi_1s", 10), ("ofi_5s", 50), ("ofi_30s", 300)):
        f[name] = roll_sum(e, n, pos) / l1_depth

    # --- trade flow: (taker buy - taker sell) / total, over recent seconds
    buy, sell = g["buy_qty"].to_numpy(float), g["sell_qty"].to_numpy(float)
    for name, n in (("tflow_1s", 10), ("tflow_5s", 50), ("tflow_30s", 300)):
        sb, ss = roll_sum(buy, n, pos), roll_sum(sell, n, pos)
        tot = sb + ss
        f[name] = np.where(tot > 0, (sb - ss) / np.where(tot > 0, tot, 1), 0.0)
        f[name][np.isnan(tot)] = np.nan
    f["log_tvol_5s"] = np.log1p(roll_sum(buy + sell, 50, pos))

    # --- returns and volatility (bps). r1 = 100 ms log mid return
    r1 = (lmid - lag(lmid, 1, pos)) * 1e4
    for name, n in (("ret_1s", 10), ("ret_5s", 50), ("ret_30s", 300)):
        f[name] = (lmid - lag(lmid, n, pos)) * 1e4
    for name, n in (("vol_30s", 300), ("vol_5m", 3000)):
        s1, s2 = roll_sum(r1, n, pos), roll_sum(r1 ** 2, n, pos)
        var = np.maximum(s2 / n - (s1 / n) ** 2, 0.0)
        f[name] = np.sqrt(var * 10)  # per-1-second volatility in bps
        # first row of a segment has r1 = NaN -> require full window of valid returns
        f[name][pos < n] = np.nan

    # --- update rate: how many of the 40 top-10 numbers changed vs 100 ms ago (source-independent)
    book = np.hstack([bp, bq, ap, aq])
    prev = np.vstack([np.full((1, book.shape[1]), np.nan), book[:-1]])
    changed = (book != prev).sum(1).astype(float)
    changed[pos < 1] = np.nan
    f["upd_rate_5s"] = roll_sum(changed, 50, pos) / 50

    out = pd.DataFrame(f, index=g.index)[FEATURES]
    out.insert(0, "ts", ts)
    out["seg"] = seg
    out["mid"] = mid
    return out


def add_labels(feat: pd.DataFrame, horizon: int = 10, label_k: float = 0.5,
               band_floor_bps: float = 0.0) -> pd.DataFrame:
    """Adds fwd_bps, band_bps, y (0 down / 1 flat / 2 up). NaN where t+horizon is not
    in the same segment or the volatility estimate is not warmed up."""
    seg = feat["seg"].to_numpy()
    lmid = np.log(feat["mid"].to_numpy())
    fut = np.r_[lmid[horizon:], np.full(horizon, np.nan)]
    same = np.r_[seg[horizon:] == seg[:-horizon], np.zeros(horizon, bool)]
    fwd = np.where(same, (fut - lmid) * 1e4, np.nan)
    band = np.maximum(label_k * feat["vol_5m"].to_numpy(), band_floor_bps)
    y = np.where(fwd > band, 2, np.where(fwd < -band, 0, 1)).astype(float)
    y[np.isnan(fwd) | np.isnan(band)] = np.nan
    feat = feat.copy()
    feat["fwd_bps"], feat["band_bps"], feat["y"] = fwd, band, y
    return feat
