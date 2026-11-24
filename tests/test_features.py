"""No-leakage and gap tests for features/labels on a synthetic grid."""
import numpy as np
import pandas as pd

from triage.features import FEATURES, add_labels, compute_features
from triage.grid import LEVELS


def synthetic_grid(n=5000, seed=0, gap_at=None):
    rng = np.random.default_rng(seed)
    mid = 60000 + np.cumsum(rng.normal(0, 0.3, n)).round(1)
    ts = np.arange(n, dtype=np.int64) * 100 + 1_700_000_000_000
    if gap_at is not None:
        ts[gap_at:] += 5000  # 5 s hole
    d = {"ts": ts}
    for i in range(LEVELS):
        d[f"bp{i}"] = mid - 0.05 - 0.1 * i
        d[f"ap{i}"] = mid + 0.05 + 0.1 * i
        d[f"bq{i}"] = rng.uniform(0.1, 5, n)
        d[f"aq{i}"] = rng.uniform(0.1, 5, n)
    d["buy_qty"] = rng.exponential(0.5, n) * (rng.random(n) < 0.3)
    d["sell_qty"] = rng.exponential(0.5, n) * (rng.random(n) < 0.3)
    return pd.DataFrame(d)


def test_features_do_not_use_the_future():
    g = synthetic_grid()
    base = compute_features(g)
    cut = 4000
    g2 = g.copy()
    num = g2.columns.drop("ts")
    g2.loc[cut + 1:, num] = g2.loc[cut + 1:, num].to_numpy()[::-1]  # scramble the future
    alt = compute_features(g2)
    pd.testing.assert_frame_equal(base.loc[:cut, FEATURES], alt.loc[:cut, FEATURES])


def test_windows_do_not_cross_gaps():
    g = synthetic_grid(gap_at=4000)
    f = compute_features(g)
    assert f.loc[4000, "seg"] == f.loc[3999, "seg"] + 1
    assert np.isnan(f.loc[4005, "ret_1s"])        # 1-s window would span the hole
    assert not np.isnan(f.loc[4010, "ret_1s"])
    assert np.isnan(f.loc[4100, "vol_5m"])         # 5-min window not warmed up again


def test_labels_never_span_gap_and_are_three_class():
    g = synthetic_grid(gap_at=4000)
    f = add_labels(compute_features(g))
    assert np.isnan(f.loc[3995, "y"])  # t+10 lies after the hole
    ys = set(np.unique(f["y"].dropna()))
    assert ys <= {0.0, 1.0, 2.0} and len(ys) == 3
