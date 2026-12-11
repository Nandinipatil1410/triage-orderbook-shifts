"""Figures from results/*.json -> results/figures/*.png

    python -m triage.experiments.figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"
BLUE = "#2a78d6"
OUT = Path("results/figures")


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pilot_figure() -> Path:
    s = json.loads(Path("results/pilot_summary.json").read_text())
    rows = s["prev_month_frozen"]
    days = [r["test_day"][:7] for r in rows]
    extra = [r["extra_ll"] for r in rows]
    lo = [r["extra_ll"] - r["extra_ci95"][0] for r in rows]
    hi = [r["extra_ci95"][1] - r["extra_ll"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.bar(days, extra, width=0.55, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.errorbar(days, extra, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("extra log loss vs fresh model", color=INK2, fontsize=8)
    ax.set_title("A month-old frozen model loses accuracy vs a fresh one", color=INK,
                 fontsize=9, loc="left", pad=16)
    ax.text(0, 1.02, "Tardis free days; test = last 20% of each day; whiskers = 95% block-bootstrap CI",
            transform=ax.transAxes, color=INK2, fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "pilot_frozen_vs_fresh.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


GRAY = "#898781"
LIGHT = "#c3c2b7"


def shift_figure(episode: str = "covariate_splice") -> Path:
    """Extra log loss vs a model trained on post-shift data, around an injected shift:
    never-updated model vs TRIAGE, with the input alarm and every fix marked."""
    import numpy as np
    import pandas as pd
    d = Path("results/injected", episode)
    fr = pd.read_feather(d / "frozen_seconds.feather")
    tr = pd.read_feather(d / "triage_seconds.feather")
    ev = json.loads((d / "triage_events.json").read_text())
    t0, warm = ev["t0_s"], ev["warm_s"]
    x = (np.arange(len(fr)) - t0) / 60
    sl = slice(warm + 300, None)
    roll = lambda s: s.rolling(300, min_periods=300).mean()  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=200, facecolor=SURFACE)
    style(ax)
    a, b = roll(fr["extra_ll"]), roll(tr["extra_ll"])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(x[sl], a[sl], color=GRAY, lw=1.6)
    ax.plot(x[sl], b[sl], color=BLUE, lw=2)
    ax.axvline(0, color=INK2, lw=0.8)
    marks = []
    fa = next((e for e in ev["events"] if e["kind"] == "input_alarm" and e["second"] >= t0), None)
    fm = next((e for e in ev["events"] if e["kind"] == "model_wrong" and e["second"] >= t0), None)
    if fm:
        marks.append((fm["second"], "surprise"))
    if fa:
        marks.append((fa["second"], "KS"))
    marks += [(e["second"], f"L{e['level']}") for e in ev["events"] if e["kind"] == "promote"]
    marks.sort()
    top = ax.get_ylim()[1]
    for i, (s_, lab) in enumerate(marks):
        xm = (s_ - t0) / 60
        ax.plot([xm, xm], [top * 0.78, top * 0.85], color=BLUE if lab.startswith("L") else INK2, lw=1)
        ax.text(xm, top * (0.88 + 0.055 * (i % 3)), lab, color=INK2, fontsize=6.5, ha="center")
    ax.text(0, top * 0.70, " shift", color=INK2, fontsize=7)
    end = x[sl][-1]
    ax.text(end + 0.6, a.iloc[-1], "never updated", color=INK2, fontsize=7, va="center")
    ax.text(end + 0.6, b.iloc[-1], "TRIAGE", color=INK2, fontsize=7, va="center")
    ax.set_xlim(x[sl][0], end + 12)
    ax.set_ylim(top=top * 1.02)
    ax.set_xlabel("minutes from injected shift", color=INK2, fontsize=8)
    ax.set_ylabel("extra log loss (5-min rolling)", color=INK2, fontsize=8)
    ax.set_title("After an injected shift, TRIAGE's extra error falls toward zero; the frozen model's stays up",
                 color=INK, fontsize=8.5, loc="left", pad=16)
    ax.text(0, 1.02, ev["note"] + "; extra = vs a model trained on post-shift data",
            transform=ax.transAxes, color=INK2, fontsize=6.5)
    fig.tight_layout()
    p = OUT / f"shift_{episode}.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def real_events_figure() -> Path:
    """60-min log-loss change vs never-updated model across the 6 real Binance events."""
    import ast
    import numpy as np
    import pandas as pd
    df = pd.read_csv("results/binance_events/all_events.csv")
    order = ["cpi_2026-11-10", "cpi_2026-12-10", "fomc_2026-12-09",
             "crash_2026-12-03", "crash_2026-12-04", "crash_2026-12-05"]
    labels = ["CPI\n10 Nov", "CPI\n10 Dec", "FOMC\n9 Dec", "Crash\n3 Dec", "Crash\n4 Dec", "Crash\n5 Dec"]
    pols = [
        ("scheduled", "scheduled (30 min)", "#b0afa8"),
        ("retrain_on_alarm", "retrain on alarm", "#e69f55"),
        ("triage", "TRIAGE", BLUE),
    ]
    x = np.arange(len(order))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.axhline(0, color=INK2, lw=0.9)
    for j, (pn, lab, col) in enumerate(pols):
        sub = df[df["policy"] == pn].set_index("event").loc[order]
        vals = sub["diff_vs_frozen_60min"].to_numpy(float)
        cis = [ast.literal_eval(s) if isinstance(s, str) else s for s in sub["diff_vs_frozen_60min_ci95"]]
        lo = [max(0.0, v - c[0]) for v, c in zip(vals, cis)]
        hi = [max(0.0, c[1] - v) for v, c in zip(vals, cis)]
        ax.bar(x + (j - 1) * w, vals, width=w, color=col, edgecolor=SURFACE, lw=0.8, label=lab)
        ax.errorbar(x + (j - 1) * w, vals, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("log-loss change vs frozen (negative = better)", color=INK2, fontsize=8)
    ax.set_title("Across 6 real Binance events, TRIAGE is the only policy better than frozen on all 6",
                 color=INK, fontsize=8.8, loc="left", pad=16)
    ax.text(0, 1.02, "60 min post-t0 vs never-updated lgbm_2026-11-01; whiskers = 95% 1-min block-bootstrap CI",
            transform=ax.transAxes, color=INK2, fontsize=6.8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=3)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "real_events_binance.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def selective_figure() -> Path:
    """Two-panel Risk-Coverage figure: concept shift (silent overconfidence) vs real Binance events."""
    import numpy as np
    curves = json.loads(Path("results/selective/curves.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=200, facecolor=SURFACE)

    # Panel 1: Concept shift (frozen entropy fails, TRIAGE combined succeeds)
    style(ax1)
    ci = curves["concept_invert"]
    for key, lab, col, ls in (
        ("frozen_entropy", "Frozen + entropy gate", GRAY, "--"),
        ("triage_entropy", "TRIAGE + entropy gate", "#6aa4e8", "-."),
        ("triage_combined", "TRIAGE + low-trust & entropy", BLUE, "-"),
    ):
        pts = ci[key]
        ax1.plot([p["coverage"] * 100 for p in pts], [p["log_loss"] for p in pts],
                 marker="o", markersize=3.5, lw=1.8, color=col, ls=ls, label=lab)
    ax1.invert_xaxis()
    ax1.set_xlabel("coverage (% of predictions kept)", color=INK2, fontsize=8)
    ax1.set_ylabel("selective log loss (lower = better)", color=INK2, fontsize=8)
    ax1.set_title("Concept shift: TRIAGE beats Frozen at every coverage", color=INK, fontsize=8.3, loc="left")
    ax1.legend(frameon=False, fontsize=6.8, loc="best")

    # Panel 2: Mean across all 6 real Binance events
    style(ax2)
    reals = [v for v in curves.values() if v["kind"] == "real_binance"]
    for key, lab, col, ls in (
        ("frozen_entropy", "Frozen + entropy gate", GRAY, "--"),
        ("triage_vol", "TRIAGE + vol_30s gate", "#e69f55", ":"),
        ("triage_combined", "TRIAGE + low-trust & entropy", BLUE, "-"),
    ):
        covs = np.mean([[p["coverage"] * 100 for p in r[key]] for r in reals], axis=0)
        lls = np.mean([[p["log_loss"] for p in r[key]] for r in reals], axis=0)
        ax2.plot(covs, lls, marker="o", markersize=3.5, lw=1.8, color=col, ls=ls, label=lab)
    ax2.invert_xaxis()
    ax2.set_xlabel("coverage (% of predictions kept)", color=INK2, fontsize=8)
    ax2.set_ylabel("mean selective log loss (6 real events)", color=INK2, fontsize=8)
    ax2.set_title("6 real Binance shocks: Frozen entropy fails", color=INK, fontsize=8.3, loc="left")
    ax2.legend(frameon=False, fontsize=6.8, loc="best")

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "selective_risk_coverage.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def v3_unseen_figure() -> Path:
    """Head-to-head TRIAGE v2 vs v3 vs baselines strictly on brand-new unseen Binance data."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv("results/v3_unseen/summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=200, facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Panel 1: 3 unseen Tardis 2026-12-01 shifts (extra log loss vs oracle; lower = better)
    style(ax1)
    eps = ["unseen_splice:2026-11>12", "unseen_invert:2026-12-01", "unseen_prior:2026-12-01"]
    labs = ["Covariate splice\n(Nov 1 → Dec 1)", "Concept invert\n(Dec 1)", "Prior shift 3×\n(Dec 1)"]
    pols = [
        ("frozen", "frozen", GRAY),
        ("scheduled", "scheduled", "#b0afa8"),
        ("triage_v2", "TRIAGE v2", "#7ab0ea"),
        ("triage_v3", "TRIAGE v3", BLUE),
    ]
    x = np.arange(len(eps))
    w = 0.19
    for j, (pn, lab, col) in enumerate(pols):
        vals = [float(df[(df["episode"] == e) & (df["policy"] == pn)]["extra_ll_post60"].iloc[0]) for e in eps]
        ax1.bar(x + (j - 1.5) * w, vals, width=w, color=col, edgecolor=SURFACE, lw=0.7, label=lab)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labs, fontsize=7.5)
    ax1.set_ylabel("extra log loss vs oracle (lower = better)", color=INK2, fontsize=8)
    ax1.set_title("Unseen Tardis Dec 1 shifts: v3 beats all", color=INK, fontsize=8.5, loc="left")
    ax1.legend(frameon=False, fontsize=6.8, loc="upper right", ncol=2)

    # Panel 2: Unseen real Binance shock (21 Nov, 5.33% hourly range)
    style(ax2)
    rsub = df[df["episode"] == "unseen_real:move_2026-11-21"].set_index("policy")
    rpols = [("scheduled", "sched.", "#b0afa8"), ("retrain_on_alarm", "retrain", "#e69f55"),
             ("triage_v2", "v2", "#7ab0ea"), ("triage_v3", "v3", BLUE)]
    xr = np.arange(len(rpols))
    ax2.axhline(0, color=INK2, lw=0.8)
    for i, (pn, lab, col) in enumerate(rpols):
        v = float(rsub.loc[pn, "diff_vs_frozen_60min"])
        ax2.bar(i, v, width=0.55, color=col, edgecolor=SURFACE, lw=0.7)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([p[1] for p in rpols], fontsize=7.5)
    ax2.set_ylabel("60-min LL vs frozen", color=INK2, fontsize=8)
    ax2.set_title("Unseen real shock (Nov 21)", color=INK, fontsize=8.5, loc="left")

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v3_unseen_comparison.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(pilot_figure())
    if Path("results/injected/covariate_splice/triage_events.json").exists():
        print(shift_figure())
    if Path("results/binance_events/all_events.csv").exists():
        print(real_events_figure())
    if Path("results/selective/curves.json").exists():
        print(selective_figure())
    if Path("results/v3_unseen/summary.csv").exists():
        print(v3_unseen_figure())
