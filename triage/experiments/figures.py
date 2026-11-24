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


if __name__ == "__main__":
    print(pilot_figure())
    if Path("results/injected/covariate_splice/triage_events.json").exists():
        print(shift_figure())
