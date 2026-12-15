"""Loading feature tables and time-ordered, purged splits."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from triage.features import FEATURES

if TYPE_CHECKING:  # type hints only: the live demo must start without pandas
    import pandas as pd


def load_features(source: str, name: str, root: str = "data/features") -> pd.DataFrame:
    import pandas as pd
    f = pd.read_feather(Path(root, source, f"{name}.feather"))
    return f.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)


def load_arrays(source: str, name: str, root: str = "data/features") -> dict[str, np.ndarray]:
    """Same rows as `load_features`, as plain numpy arrays (pyarrow only, no pandas)."""
    import pyarrow.feather as pf
    t = pf.read_table(str(Path(root, source, f"{name}.feather")))
    X = np.column_stack([t.column(c).to_numpy() for c in FEATURES]).astype(np.float64)
    y = t.column("y").to_numpy()
    ok = ~(np.isnan(X).any(1) | np.isnan(y))
    return dict(ts=t.column("ts").to_numpy()[ok], X=np.ascontiguousarray(X[ok]), y=y[ok].astype(int),
                mid=t.column("mid").to_numpy()[ok], fwd_bps=t.column("fwd_bps").to_numpy()[ok])


def available(source: str, root: str = "data/features") -> list[str]:
    return sorted(p.stem for p in Path(root, source).glob("*.feather"))


def split_masks(ts: np.ndarray, fracs=(0.6, 0.2, 0.2), purge_ms: int = 300_000):
    """Chronological train / validation / test blocks with a purge gap between them,
    so overlapping labels and autocorrelated rows never straddle two blocks."""
    t0, t1 = ts[0], ts[-1]
    c1 = t0 + (t1 - t0) * fracs[0]
    c2 = t0 + (t1 - t0) * (fracs[0] + fracs[1])
    return (ts < c1 - purge_ms / 2,
            (ts >= c1 + purge_ms / 2) & (ts < c2 - purge_ms / 2),
            ts >= c2 + purge_ms / 2)


def time_split(df: pd.DataFrame, fracs=(0.6, 0.2, 0.2), purge_ms: int = 300_000):
    """`split_masks` applied to a feature table."""
    return tuple(df[m] for m in split_masks(df["ts"].to_numpy(), fracs, purge_ms))


def xy(df: pd.DataFrame, stride: int = 1):
    d = df.iloc[::stride]
    return d[FEATURES].to_numpy(np.float64), d["y"].to_numpy().astype(int)


def block_bootstrap_ci(x: np.ndarray, block: int = 600, n_boot: int = 1000, seed: int = 42,
                       alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of x with a moving-block bootstrap CI (block = 600 rows = 1 minute),
    which respects the strong autocorrelation of 100 ms data."""
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = max(1, n // block)
    starts_max = n - block
    means = np.empty(n_boot)
    cs = np.r_[0.0, np.cumsum(x)]
    for b in range(n_boot):
        s = rng.integers(0, starts_max + 1, nb)
        means[b] = (cs[s + block] - cs[s]).sum() / (nb * block)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)
