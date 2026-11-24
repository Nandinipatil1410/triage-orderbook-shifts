"""Held-out evaluation of H1-H3 (protocol: docs/heldout_protocol.md). Run ONCE.

    python -m triage.experiments.heldout              # 28 held-out episodes x 8 policies
    python -m triage.experiments.heldout --analyze    # recompute hypotheses from summary.csv only
    python -m triage.experiments.heldout --smoke      # code check on one DEVELOPMENT episode, writes nothing

-> results/heldout/summary.csv (one row per episode x policy), events.json, hypotheses.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.experiments.injected import POLICIES, evaluate
from triage.shifts import build, calibrate
from triage.stream import simulate

OUT = Path("results/heldout")
DEV_DAYS = {"2026-08-01", "2026-09-01", "2026-10-01"}
HELD = ["2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01",
        "2026-05-01", "2026-06-01", "2026-07-01", "2026-11-01"]
SPLICE_PAIRS = list(zip(HELD[:8], HELD[1:9]))  # consecutive months 2025-11 -> ... -> 2026-07
TYPES = ("covariate_splice", "concept_invert", "prior_shift")


def episodes() -> list[dict]:
    eps = [dict(id=f"covariate_splice:{a}>{b}", kind="covariate_splice", day_a=a, day_b=b)
           for a, b in SPLICE_PAIRS]
    for kind in ("concept_invert", "prior_shift"):
        eps += [dict(id=f"{kind}:{d}", kind=kind, day_a=d, day_b=None) for d in HELD]
    assert not any({e["day_a"], e["day_b"]} & DEV_DAYS for e in eps)
    return eps


def run_episode(spec: dict, cfg: dict) -> tuple[list[dict], dict]:
    t = time.perf_counter()
    ep = build(spec["kind"], spec["day_a"], cfg, spec["day_b"])
    b = lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt")
    thr, tau_s, tau_raw, prior, _ = calibrate(ep.champion_day, b, cfg)
    rows, ev = [], {}
    for pn, pol in POLICIES.items():
        champ = Champion(lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt"), train_prior=prior)
        log = simulate(ep.X, ep.y, champ, thr, tau_s if pol.use_surprise else tau_raw, cfg, pol)
        r = evaluate(ep, log, 0.01)[0]
        r["changes_by_level"] = str(r["changes_by_level"])
        r.update(episode=spec["id"], type=spec["kind"], policy=pn)
        rows.append(r)
        if pn in ("triage", "triage_raw_error"):
            ev[pn] = [e for e in log.events if e["kind"] in ("promote", "reject", "fix_started")]
    print(f"{spec['id']:40s} done in {time.perf_counter() - t:.0f}s  "
          f"frozen={rows[0]['extra_ll_post60']:+.4f} triage={rows[3]['extra_ll_post60']:+.4f}", flush=True)
    return rows, {spec["id"]: ev}


# ------------------------------------------------------------------ analysis
def _boot(groups: list[np.ndarray], stat, n=2000, seed=42) -> tuple[float, float]:
    """Percentile CI; resample episodes within each group (stratified)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        vals.append(stat([g[rng.integers(0, len(g), len(g))] for g in groups]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze(s: pd.DataFrame) -> dict:
    s = s.copy()
    s["recover"] = s["recover_s"].fillna(3600.0)
    s["changes"] = s["changes_pre"] + s["changes_post"]
    s["needless"] = s["rejected"] + s["changes_pre"]
    w = {m: s.pivot(index="episode", columns="policy", values=m) for m in
         ("extra_ll_post60", "extra_ll_10min", "recover", "changes", "needless")}
    typ = s.drop_duplicates("episode").set_index("episode")["type"]
    out = {"n_episodes": int(len(typ)), "by_type_n": typ.value_counts().to_dict()}

    def red(col, types):  # H1 reduction, pooled ratio of sums
        idx = [typ.index[typ == t] for t in types]
        g = [np.c_[w[col].loc[i, "triage"], w[col].loc[i, "frozen"]] for i in idx]
        stat = lambda gs: 1 - sum(x[:, 0].sum() for x in gs) / sum(x[:, 1].sum() for x in gs)  # noqa: E731
        return dict(point=round(stat(g), 4), ci95=[round(v, 4) for v in _boot(g, stat)],
                    triage_mean=round(float(np.mean(np.concatenate([x[:, 0] for x in g]))), 4),
                    frozen_mean=round(float(np.mean(np.concatenate([x[:, 1] for x in g]))), 4))

    h1 = {"all_extra60": red("extra_ll_post60", TYPES), "all_extra10": red("extra_ll_10min", TYPES)}
    for t in TYPES:
        h1[f"{t}_extra60"] = red("extra_ll_post60", [t])
        h1[f"{t}_extra10"] = red("extra_ll_10min", [t])
    h1["supported"] = bool(h1["all_extra60"]["point"] >= 0.30 and h1["all_extra60"]["ci95"][0] > 0)
    out["H1"] = h1

    d = (w["recover"]["triage"] - w["recover"]["scheduled"]).to_numpy()
    med_ci = _boot([d], lambda gs: float(np.median(gs[0])))
    ch_t, ch_s = int(w["changes"]["triage"].sum()), int(w["changes"]["scheduled"].sum())
    out["H2"] = dict(median_recover_diff_s=float(np.median(d)), ci95=med_ci,
                     recover_median_s={p: float(w["recover"][p].median()) for p in w["recover"].columns},
                     never_recovered={p: int((s[s.policy == p].recover_s.isna()).sum()) for p in w["recover"].columns},
                     changes_total={p: int(w["changes"][p].sum()) for p in w["changes"].columns},
                     changes_ratio_triage_vs_scheduled=round(ch_t / max(ch_s, 1), 3),
                     supported=bool(np.median(d) <= 0 and ch_t <= 0.5 * ch_s))

    dn = (w["needless"]["triage_raw_error"] - w["needless"]["triage"]).to_numpy().astype(float)
    de = (w["extra_ll_post60"]["triage"] - w["extra_ll_post60"]["triage_raw_error"]).to_numpy()
    ci_n = _boot([dn], lambda gs: float(gs[0].mean()))
    ci_e = _boot([de], lambda gs: float(gs[0].mean()))
    out["H3"] = dict(needless_total={p: int(w["needless"][p].sum()) for p in w["needless"].columns},
                     mean_needless_diff=round(float(dn.mean()), 3), ci95=ci_n,
                     mean_extra60_diff_triage_minus_raw=round(float(de.mean()), 4), extra_ci95=ci_e,
                     supported=bool(dn.mean() > 0 and ci_n[0] > 0 and ci_e[1] <= 0.005))

    out["table"] = {p: dict(extra60=round(float(w["extra_ll_post60"][p].mean()), 4),
                            extra10=round(float(w["extra_ll_10min"][p].mean()), 4),
                            recover_median_s=float(w["recover"][p].median()),
                            changes=int(w["changes"][p].sum()), needless=int(w["needless"][p].sum()),
                            false_model_alarms_pre=int(s[s.policy == p].false_model_alarms_pre.sum()),
                            false_input_alarms_pre=int(s[s.policy == p].false_input_alarms_pre.sum()))
                    for p in POLICIES}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.smoke:
        rows, _ = run_episode(dict(id="smoke", kind="covariate_splice", day_a="2026-08-01",
                                   day_b="2026-09-01"), cfg)
        s = pd.DataFrame(rows)
        s2 = pd.concat([s.assign(episode=f"e{i}", type=t) for i, t in enumerate(TYPES)])
        print(json.dumps(analyze(s2)["H1"]["all_extra60"]))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.analyze:
        t = time.perf_counter()
        rows, events = [], {}
        with ProcessPoolExecutor(a.workers) as pool:
            for r, e in pool.map(run_episode, episodes(), [cfg] * len(episodes())):
                rows += r
                events.update(e)
        pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
        (OUT / "events.json").write_text(json.dumps(events, indent=1, default=float), encoding="utf-8")
        print(f"all episodes in {time.perf_counter() - t:.0f}s")
    res = analyze(pd.read_csv(OUT / "summary.csv"))
    (OUT / "hypotheses.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("H1", "H2", "H3")}, indent=1, default=float))


if __name__ == "__main__":
    main()
