"""Build the replay dashboard: one self-contained HTML file per episode (no server, no
internet, no extra packages -- open it in any browser).

    python -m triage.dashboard.build            # -> results/dashboard/<episode>.html + index.html

Reads results/injected/<episode>/{triage,frozen}_{seconds.feather,events.json}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.features import FEATURES

SRC = Path("results/injected")
OUT = Path("results/dashboard")
TEMPLATE = Path(__file__).with_name("template.html")

TITLES = {
    "covariate_splice": "Covariate shift: quiet day spliced into a busy day",
    "concept_invert": "Concept shift: up and down swapped",
    "prior_shift": "Prior shift: class mix changes",
    "concept_shuffle": "Unlearnable shift: labels shuffled",
}


def r(a, nd=4):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


def build_episode(ep: str) -> dict:
    d = SRC / ep
    tr = pd.read_feather(d / "triage_seconds.feather")
    fr = pd.read_feather(d / "frozen_seconds.feather")
    ev = json.loads((d / "triage_events.json").read_text())
    t0 = ev["t0_s"]
    roll = lambda s, w: s.rolling(w, min_periods=w // 2).mean()  # noqa: E731
    return dict(
        id=ep, title=TITLES.get(ep, ep), note=ev["note"], t0=t0, warm=ev["warm_s"], n=len(tr),
        tau=ev["tau"], min_features=ev["min_features"], features=FEATURES,
        ks_thresholds=r(ev["ks_thresholds"]), ks_evals=ev["ks_evals"],
        events=ev["events"], versions=ev["versions"],
        s=dict(
            extra_t=r(roll(tr["extra_ll"], 300)), extra_f=r(roll(fr["extra_ll"], 300)),
            ll_t=r(roll(tr["ll"], 120)), ll_f=r(roll(fr["ll"], 120)), ll_o=r(roll(tr["ll_oracle"], 120)),
            surprise=r(tr["minute_mean"]), model_wrong=r(tr["model_wrong"], 0),
            input_alarm=r(tr["input_alarm"], 0), low_trust=r(tr["low_trust"], 2),
            version=r(tr["version"], 0),
            pt=[r(tr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            pf=[r(fr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            y=r(tr["y_last"], 0), mid=r(tr["mid"], 1),
        ),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tpl = TEMPLATE.read_text(encoding="utf-8")
    eps = [p.name for p in sorted(SRC.iterdir()) if (p / "triage_events.json").exists()]
    nav = [dict(id=e, title=TITLES.get(e, e)) for e in eps]
    for e in eps:
        data = build_episode(e)
        data["nav"] = nav
        html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
        (OUT / f"{e}.html").write_text(html, encoding="utf-8")
        print(f"{OUT / (e + '.html')}  ({len(html) / 1e6:.1f} MB)")
    links = "\n".join(f'<li><a href="{e}.html">{TITLES.get(e, e)}</a></li>' for e in eps)
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>TRIAGE replays</title>"
        "<style>body{font:16px system-ui;margin:40px;max-width:640px}</style>"
        f"<h1>TRIAGE replay dashboard</h1><ul>{links}</ul>", encoding="utf-8")


if __name__ == "__main__":
    main()
