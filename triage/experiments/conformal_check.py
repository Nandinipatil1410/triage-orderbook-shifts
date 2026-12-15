"""Conformal coverage check on the 6 real Binance events (read-only, no retraining).

    python -m triage.experiments.conformal_check

Question: when the market changes, do 90% conformal prediction sets built on each policy's
probabilities still contain the true 1-second direction 90% of the time, and how big do the
sets have to be?

Inputs are the saved per-second logs of the frozen sacred v4 run
(results/v4/sacred/binance_logs/<event>/<policy>_seconds.feather): the closing-tick class
probabilities p_down / p_flat / p_up and the matching label y_last (0 down, 1 flat, 2 up).
Nothing is re-simulated and no setting of TRIAGE is touched.

Two standard wrappers, applied the same way to every policy:
  * split conformal (LAC score 1 - p_y), calibrated once on the pre-event hour [warm, t0)
  * adaptive conformal inference (Gibbs & Candes 2021), gamma = 0.005, scores from a
    rolling 30-minute window, alpha updated one second late (when the label is known)

Outputs: results/conformal/coverage_summary.csv and coverage_summary.json.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

LOGS = Path("results/v4/sacred/binance_logs")
OUT = Path("results/conformal")
POLICIES = {"frozen": "frozen", "scheduled": "scheduled", "triage_v4": "triage_v4_combined"}
ALPHA = 0.10
GAMMA = 0.005
ACI_WINDOW = 1800
EVENTS = [
    ("cpi_2026-11-10", "Binance CPI 10 Nov (9d champion)"),
    ("cpi_2026-12-10", "Binance CPI 10 Dec (39d champion)"),
    ("cpi_2026-12-10_champ1201", "Binance CPI 10 Dec (fresh 9d)"),
    ("fomc_2026-12-09", "Binance FOMC 9 Dec (38d champion)"),
    ("fomc_2026-12-09_champ1201", "Binance FOMC 9 Dec (fresh 8d)"),
    ("crash_2026-12-03", "Binance crash 3 Dec (32d champion)"),
]
WINDOWS = {"first_10m": (0, 600), "full_60m": (0, 3600)}


def _load(event: str, policy_file: str) -> tuple[np.ndarray, np.ndarray]:
    t = feather.read_table(LOGS / event / f"{policy_file}_seconds.feather",
                           columns=["p_down", "p_flat", "p_up", "y_last"])
    P = np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
                         for c in ("p_down", "p_flat", "p_up")])
    y = t.column("y_last").to_numpy(zero_copy_only=False).astype(np.float64)
    return P, y


def _split_threshold(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def _sets_split(P: np.ndarray, q: float) -> np.ndarray:
    return (1.0 - P) <= q


def _sets_aci(P: np.ndarray, y: np.ndarray, valid: np.ndarray, t_start: int, calib: np.ndarray) -> np.ndarray:
    """Online ACI from t_start on. Score history starts with the calibration scores."""
    n = len(P)
    S = np.zeros_like(P, dtype=bool)
    hist = list(calib[-ACI_WINDOW:])
    alpha_t = ALPHA
    pending: tuple[int, bool] | None = None  # (second, covered) waiting one second for its label
    for s in range(t_start, n):
        if pending is not None:
            ps, covered = pending
            alpha_t = alpha_t + GAMMA * (ALPHA - (0.0 if covered else 1.0))
            hist.append(1.0 - P[ps, int(y[ps])])
            if len(hist) > ACI_WINDOW:
                hist = hist[-ACI_WINDOW:]
            pending = None
        if not valid[s]:
            continue
        a = min(max(alpha_t, 1e-3), 0.999)
        q = _split_threshold(np.asarray(hist), a) if a > 0 else 1.0
        S[s] = (1.0 - P[s]) <= q
        pending = (s, bool(S[s, int(y[s])]))
    return S


def _metrics(S: np.ndarray, P: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict:
    yi = y[idx].astype(int)
    Si = S[idx]
    covered = Si[np.arange(len(idx)), yi]
    size = Si.sum(axis=1)
    single = size == 1
    single_dir = single & ~Si[:, 1]
    hit = Si[np.arange(len(idx)), yi] & single
    return dict(
        n=int(len(idx)),
        coverage=float(covered.mean()),
        mean_set_size=float(size.mean()),
        singleton_rate=float(single.mean()),
        singleton_accuracy=float(hit.sum() / max(single.sum(), 1)),
        directional_call_rate=float(single_dir.mean()),
        directional_call_accuracy=float((hit & single_dir).sum() / max(single_dir.sum(), 1)),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for event, label in EVENTS:
        ev = json.loads((LOGS / event / "triage_v4_combined_events.json").read_text(encoding="utf-8"))
        t0, warm = int(ev["t0_s"]), int(ev["warm_s"])
        for pol, pfile in POLICIES.items():
            P, y = _load(event, pfile)
            valid = np.isfinite(P).all(axis=1) & np.isfinite(y)
            cal_idx = np.arange(warm, t0)[valid[warm:t0]]
            calib = 1.0 - P[cal_idx, y[cal_idx].astype(int)]
            q = _split_threshold(calib, ALPHA)
            sets = {"split": _sets_split(P, q), "aci": _sets_aci(P, y, valid, t0, calib)}
            for method, S in sets.items():
                for wname, (a, b) in WINDOWS.items():
                    idx = np.arange(t0 + a, min(t0 + b, len(P)))
                    idx = idx[valid[idx]]
                    m = _metrics(S, P, y, idx)
                    rows.append(dict(event=event, label=label, policy=pol, method=method,
                                     window=wname, q_split=round(q, 4), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
            pre = cal_idx
            m_pre = _metrics(sets["split"], P, y, pre)
            rows.append(dict(event=event, label=label, policy=pol, method="split", window="calibration_hour",
                             q_split=round(q, 4), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_pre.items()}))

    keys = list(rows[0].keys())
    with open(OUT / "coverage_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    agg: dict = {}
    for method in ("split", "aci"):
        for wname in WINDOWS:
            for pol in POLICIES:
                sel = [r for r in rows if r["method"] == method and r["window"] == wname and r["policy"] == pol]
                agg[f"{method}/{wname}/{pol}"] = {
                    k: round(float(np.mean([r[k] for r in sel])), 4)
                    for k in ("coverage", "mean_set_size", "singleton_rate", "singleton_accuracy",
                              "directional_call_rate", "directional_call_accuracy")
                } | {"min_coverage": round(float(min(r["coverage"] for r in sel)), 4), "events": len(sel)}
    (OUT / "coverage_summary.json").write_text(json.dumps(dict(alpha=ALPHA, gamma=GAMMA, aci_window_s=ACI_WINDOW,
                                                               mean_over_6_events=agg), indent=2), encoding="utf-8")
    for k, v in agg.items():
        print(f"{k:34s} cov {v['coverage']:.3f} (min {v['min_coverage']:.3f})  size {v['mean_set_size']:.2f}  "
              f"single {v['singleton_rate']:.2f} acc {v['singleton_accuracy']:.3f}  dir {v['directional_call_rate']:.3f} acc {v['directional_call_accuracy']:.3f}")


if __name__ == "__main__":
    main()
