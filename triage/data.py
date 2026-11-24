"""Loading feature tables and time-ordered, purged splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from triage.features import FEATURES


def load_features(source: str, name: str, root: str = "data/features") -> pd.DataFrame:
    f = pd.read_feather(Path(root, source, f"{name}.feather"))
    return f.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)


def available(source: str, root: str = "data/features") -> list[str]:
    return sorted(p.stem for p in Path(root, source).glob("*.feather"))


def time_split(df: pd.DataFrame, fracs=(0.6, 0.2, 0.2), purge_ms: int = 300_000):
    """Chronological train / validation / test blocks with a purge gap between them,
    so overlapping labels and autocorrelated rows never straddle two blocks."""
    ts = df["ts"].to_numpy()
    t0, t1 = ts[0], ts[-1]
    c1 = t0 + (t1 - t0) * fracs[0]
    c2 = t0 + (t1 - t0) * (fracs[0] + fracs[1])
    tr = df[ts < c1 - purge_ms / 2]
    va = df[(ts >= c1 + purge_ms / 2) & (ts < c2 - purge_ms / 2)]
    te = df[ts >= c2 + purge_ms / 2]
    return tr, va, te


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
