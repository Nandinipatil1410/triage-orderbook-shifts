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


if __name__ == "__main__":
    print(pilot_figure())
