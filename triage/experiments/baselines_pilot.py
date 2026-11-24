"""Baselines + pilot on Tardis free days.

    python -m triage.experiments.baselines_pilot

Per day: chronological train (60%) / validation (20%) / test (20%) with 5-min purges.
  1. Baselines: prior vs logistic vs LightGBM on that day's test block.
  2. Pilot ("does a frozen model really degrade?"): the LightGBM trained on day i
     predicts the test block of every day j. Extra loss = LL(model_i on j) - LL(model_j on j),
     i.e. versus a "fresh" model trained on day j's own earlier data -- the proposal's
     reference. "Skill lost" = extra loss / (LL(prior_j) - LL(model_j on j)).
     Headline pair: the model from the previous free day (~1 month old), with a
     1-minute block-bootstrap CI.
Outputs: results/baselines.csv, results/pilot_matrix.csv, results/pilot_summary.json,
         results/models/lgbm_<day>.txt
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from triage.data import available, block_bootstrap_ci, load_features, time_split, xy
from triage.models import make_model, metrics, row_log_loss

OUT = Path("results")


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    sp = cfg["split"]
    days = available("tardis")
    (OUT / "models").mkdir(parents=True, exist_ok=True)

    tests, priors, lgbms, rows = {}, {}, {}, []
    for d in days:
        df = load_features("tardis", d)
        tr, va, te = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
        Xtr, ytr = xy(tr, sp["train_stride"])
        Xva, yva = xy(va, sp["train_stride"])
        Xte, yte = xy(te)
        tests[d] = (Xte, yte)
        for kind in ("prior", "logistic", "lgbm"):
            m = make_model(kind, cfg)
            t0 = time.perf_counter()
            m.fit(Xtr, ytr, Xva, yva)
            fit_s = time.perf_counter() - t0
            prior_tr = np.bincount(ytr, minlength=3) / len(ytr)
            r = metrics(yte, m.predict_proba(Xte), prior_tr)
            r.update(day=d, model=kind, fit_seconds=round(fit_s, 2), n_train=len(ytr),
                     test_hours=round(len(yte) / 36000, 2),
                     test_share_down=float((yte == 0).mean()), test_share_flat=float((yte == 1).mean()),
                     test_share_up=float((yte == 2).mean()))
            if kind == "lgbm":
                r["trees"] = int(m.booster.best_iteration or m.booster.current_iteration())
                m.booster.save_model(str(OUT / "models" / f"lgbm_{d}.txt"))
                lgbms[d] = m
            if kind == "prior":
                priors[d] = m
            rows.append(r)
            print(f"{d} {kind:8s} LL={r['log_loss']:.4f} macroF1={r['macro_f1']:.3f} "
                  f"fit={fit_s:.1f}s", flush=True)
    base = pd.DataFrame(rows)
    base.to_csv(OUT / "baselines.csv", index=False)

    # ---------------- pilot: cross-day matrix of LightGBM test log loss
    ll = {}
    mat = pd.DataFrame(index=days, columns=days, dtype=float)
    for i in days:
        for j in days:
            Xte, yte = tests[j]
            ll[(i, j)] = row_log_loss(yte, lgbms[i].predict_proba(Xte))
            mat.loc[i, j] = ll[(i, j)].mean()
    mat.index.name = "trained_on"
    mat.to_csv(OUT / "pilot_matrix.csv")

    per_day = []
    for k in range(1, len(days)):
        i, j = days[k - 1], days[k]
        Xte, yte = tests[j]
        prior_ll = row_log_loss(yte, priors[j].predict_proba(Xte)).mean()
        fresh = ll[(j, j)].mean()
        extra, lo, hi = block_bootstrap_ci(ll[(i, j)] - ll[(j, j)], seed=cfg["seed"])
        gain = prior_ll - fresh
        per_day.append(dict(test_day=j, frozen_from=i, fresh_ll=fresh, frozen_ll=fresh + extra,
                            prior_ll=prior_ll, extra_ll=extra, extra_ci95=[lo, hi],
                            extra_pct_of_fresh=100 * extra / fresh,
                            skill_lost_pct=100 * extra / gain if gain > 0 else None))
    off = np.array([mat.loc[i, j] - mat.loc[j, j] for i in days for j in days if i != j])
    summary = dict(
        days=days, n_days=len(days),
        script="python -m triage.experiments.baselines_pilot", config=config,
        model="LightGBM (config models.lgbm), test = last 20% of each day",
        prev_month_frozen=per_day,
        all_pairs_extra_ll=dict(mean=float(off.mean()), median=float(np.median(off)),
                                share_positive=float((off > 0).mean())),
        baselines_mean=base.groupby("model")[["log_loss", "macro_f1", "recall_down",
                                              "recall_flat", "recall_up", "fit_seconds"]].mean().to_dict(),
    )
    (OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary["all_pairs_extra_ll"]))
    for p in per_day:
        print(f"{p['test_day']} frozen({p['frozen_from']}) extra={p['extra_ll']:+.4f} "
              f"CI[{p['extra_ci95'][0]:+.4f},{p['extra_ci95'][1]:+.4f}] "
              f"skill lost={p['skill_lost_pct'] if p['skill_lost_pct'] is None else round(p['skill_lost_pct'],1)}%")


if __name__ == "__main__":
    main()
