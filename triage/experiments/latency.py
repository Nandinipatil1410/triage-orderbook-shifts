"""Time the operations the proposal budgets for, on this machine, one CPU thread.

    python -m triage.experiments.latency [--day 2026-11-01]

  * one prediction (single 20-feature row): LightGBM Booster.predict and logistic
    -> proposal target p99 <= 2 ms per prediction (model part only here; the
       streaming feature update is timed separately once the fast path exists)
  * L1 temperature fit on 10 min of recent rows       -> proposal: "under 1 ms"
  * L2 Booster.refit (leaf values, decay blending) on 10 / 30 min -> "seconds"
  * L3 full retrain on 2 h of recent rows              -> "minutes"
Output: results/latency.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import yaml
from scipy.optimize import minimize_scalar

from triage.data import load_features, time_split, xy
from triage.models import make_model


def pct(a):
    a = np.asarray(a) * 1e3
    return {"p50_ms": round(float(np.percentile(a, 50)), 4), "p99_ms": round(float(np.percentile(a, 99)), 4),
            "max_ms": round(float(a.max()), 4), "n": len(a)}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        z = logits / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-11-01")
    ap.add_argument("--config", default="config/default.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    df = load_features("tardis", a.day)
    tr, va, te = time_split(df, tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
    booster = lgb.Booster(model_file=f"results/models/lgbm_{a.day}.txt")  # 1 thread passed per call
    Xte, yte = xy(te)
    rng = np.random.default_rng(cfg["seed"])
    rows = Xte[rng.integers(0, len(Xte), 3000)]
    res = {"machine": platform.processor() or platform.machine(), "python": platform.python_version(),
           "day": a.day, "trees_x_classes": booster.num_trees()}

    for x in rows[:200]:  # warm-up
        booster.predict(x.reshape(1, -1), num_threads=1)
    t = []
    for x in rows:
        t0 = time.perf_counter()
        booster.predict(x.reshape(1, -1), num_threads=1)
        t.append(time.perf_counter() - t0)
    res["predict_one_lgbm"] = pct(t)

    Xtr, ytr = xy(tr, cfg["split"]["train_stride"])
    logit = make_model("logistic", cfg).fit(Xtr[:200_000], ytr[:200_000])
    t = []
    for x in rows:
        t0 = time.perf_counter()
        logit.predict_proba(x.reshape(1, -1))
        t.append(time.perf_counter() - t0)
    res["predict_one_logistic_sklearn"] = pct(t)

    # L1: temperature on the last 10 min (6000 rows) of raw scores
    recent = te.iloc[:6000]
    Xr, yr = xy(recent)
    raw = booster.predict(Xr, raw_score=True, num_threads=1)
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        T = fit_temperature(raw, yr)
        t.append(time.perf_counter() - t0)
    res["L1_temperature_fit_10min"] = {**pct(t), "T": round(T, 3)}

    # L2: leaf refit with decay blending
    for mins in (10, 30):
        Xr, yr = xy(te.iloc[: mins * 600])
        t = []
        for _ in range(3):
            b = lgb.Booster(model_file=f"results/models/lgbm_{a.day}.txt")
            t0 = time.perf_counter()
            b.refit(Xr, yr, decay_rate=0.9, num_threads=1)
            t.append(time.perf_counter() - t0)
        res[f"L2_refit_{mins}min"] = pct(t)

    # L3: full retrain on 2 h of recent rows (stride as in config), 1 thread
    w = tr.iloc[-72_000:]
    Xw, yw = xy(w, cfg["split"]["train_stride"])
    Xv, yv = xy(va, cfg["split"]["train_stride"])
    m = make_model("lgbm", cfg)
    m.params["num_threads"] = 1
    t0 = time.perf_counter()
    m.fit(Xw, yw, Xv, yv)
    res["L3_retrain_2h_1thread"] = {"seconds": round(time.perf_counter() - t0, 2),
                                    "trees": int(m.booster.best_iteration or m.booster.current_iteration())}

    Path("results").mkdir(exist_ok=True)
    Path("results/latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
