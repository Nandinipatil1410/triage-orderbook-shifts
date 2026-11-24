"""Tuning comparison on the 4 DEVELOPMENT episodes only (days 2026-08-01, 09-01, 10-01).
Reproduces the choices recorded in results/RESULTS.md section 5 (concept-shift fix).

    python -m triage.experiments.tune_dev            # -> results/tune_dev.csv

Each variant = config/default.yaml with a few settings overridden; TRIAGE policy only.
"""
from __future__ import annotations

import copy

import lightgbm as lgb
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.experiments.injected import EPISODES, POLICIES, evaluate
from triage.shifts import build, calibrate
from triage.stream import simulate


def variant(base: dict, forget: bool, since: bool, decay) -> dict:
    c = copy.deepcopy(base)
    c["adapt"]["forget_when_recovered"] = forget
    c["adapt"]["fixes"]["since_change"] = since
    c["adapt"]["fixes"]["l2_decay"] = decay
    return c


def main() -> None:
    base = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    variants = {
        "v1 (decay 0.9, fixed windows)": variant(base, False, False, 0.9),
        "+ forget on recovery": variant(base, True, False, 0.9),
        "+ post-change windows": variant(base, True, True, 0.9),
        "+ single decay 0.5": variant(base, True, True, 0.5),
        "+ single decay 0.3": variant(base, True, True, 0.3),
        "+ gate picks decay [0.9, 0.5]": variant(base, True, True, [0.9, 0.5]),
        "+ gate picks decay [0.9, 0.3] (chosen)": variant(base, True, True, [0.9, 0.3]),
    }
    rows = []
    for en, spec in EPISODES.items():
        ep = build(en, cfg=base, **spec)
        b = lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt")
        thr, tau_s, _, prior, _ = calibrate(ep.champion_day, b, base)
        for vn, cfg in variants.items():
            champ = Champion(lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt"), train_prior=prior)
            log = simulate(ep.X, ep.y, champ, thr, tau_s, cfg, POLICIES["triage"])
            r = evaluate(ep, log, 0.01)[0]
            rows.append(dict(episode=en, variant=vn, extra10=round(r["extra_ll_10min"], 4),
                             extra60=round(r["extra_ll_post60"], 4), changes=r["changes_pre"] + r["changes_post"],
                             rejected=r["rejected"]))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/tune_dev.csv", index=False)


if __name__ == "__main__":
    main()
