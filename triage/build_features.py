"""Grid files -> feature + label tables.

    python -m triage.build_features                 # all grids under data/grid/{live,tardis}
    python -m triage.build_features --label-stats   # also print class balance for several band widths

Output: data/features/<source>/<name>.feather (features, seg, mid, fwd_bps, band_bps, y)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from triage.features import FEATURES, add_labels, compute_features


def load_cfg(path="config/default.yaml") -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_one(grid_path: Path, out_path: Path, lab: dict) -> pd.DataFrame:
    g = pd.read_feather(grid_path)
    f = add_labels(compute_features(g), horizon=lab["horizon_ticks"], label_k=lab["k"],
                   band_floor_bps=lab["band_floor_bps"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f.reset_index(drop=True).to_feather(out_path, compression="zstd")
    return f


def label_stats(f: pd.DataFrame, ks=(0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    fwd, vol = f["fwd_bps"].to_numpy(), f["vol_5m"].to_numpy()
    ok = ~np.isnan(fwd) & ~np.isnan(vol)
    res = {"rows_labelled": int(ok.sum()), "share_mid_unchanged_1s": round(float((fwd[ok] == 0).mean()), 4)}
    for k in ks:
        band = k * vol[ok]
        up, dn = (fwd[ok] > band).mean(), (fwd[ok] < -band).mean()
        res[f"k={k}"] = {"down": round(float(dn), 3), "flat": round(float(1 - up - dn), 3), "up": round(float(up), 3)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--label-stats", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    lab = cfg["labels"]
    report = {}
    for src in ("tardis", "live"):
        for gp in sorted(Path("data/grid", src).glob("*.feather")):
            out = Path("data/features", src, gp.name)
            f = build_one(gp, out, lab)
            n_ok = int(f["y"].notna().sum())
            info = {"rows": len(f), "labelled_rows": n_ok,
                    "complete_feature_rows": int(f[FEATURES + ["y"]].notna().all(axis=1).sum())}
            if a.label_stats:
                info["labels"] = label_stats(f)
            report[f"{src}/{gp.stem}"] = info
            print(f"{src}/{gp.stem}: {json.dumps(info)}")
    Path("results").mkdir(exist_ok=True)
    Path("results/feature_build_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
