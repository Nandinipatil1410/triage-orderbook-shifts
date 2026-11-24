"""Animated replay of one injected episode (for the report / README link).

    python -m triage.experiments.demo_gif [--episode covariate_splice]
    -> results/figures/demo_<episode>.gif

Same saved series as the dashboard (results/injected/<episode>/): extra log loss of TRIAGE vs the
never-updated model, surprise vs tau with the "model wrong" state, input alarms and every fix.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from triage.experiments.figures import BLUE, GRAY, INK, INK2, MUTED, SURFACE, style  # noqa: E402

WRONG = "#f2c4b3"
ALARM = "#e0a43a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="covariate_splice")
    ap.add_argument("--from-min", type=float, default=-10)
    ap.add_argument("--to-min", type=float, default=40)
    ap.add_argument("--step-s", type=int, default=30)
    a = ap.parse_args()
    d = Path("results/injected", a.episode)
    tr = pd.read_feather(d / "triage_seconds.feather")
    fr = pd.read_feather(d / "frozen_seconds.feather")
    ev = json.loads((d / "triage_events.json").read_text(encoding="utf-8"))
    t0 = ev["t0_s"]
    x = (np.arange(len(tr)) - t0) / 60
    roll = lambda s: s.rolling(300, min_periods=150).mean().to_numpy()  # noqa: E731
    ex_t, ex_f = roll(tr["extra_ll"]), roll(fr["extra_ll"])
    sur, tau = tr["minute_mean"].to_numpy(), ev["tau"]
    wrong, alarm = tr["model_wrong"].to_numpy() > 0, tr["input_alarm"].to_numpy() > 0
    lo, hi = int(t0 + a.from_min * 60), int(t0 + a.to_min * 60)
    evs = [e for e in ev["events"] if e["kind"] in ("promote", "reject") and lo <= e["second"] <= hi]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.6), dpi=110, facecolor=SURFACE,
                                   gridspec_kw=dict(height_ratios=[1.4, 1]), sharex=True)
    status = fig.text(0.012, 0.965, "", color=INK, fontsize=9.5, va="top", weight="bold")
    sub = fig.text(0.012, 0.925, "", color=INK2, fontsize=8, va="top")

    def draw(s: int):
        for ax in (ax1, ax2):
            ax.clear()
            style(ax)
            ax.set_xlim(a.from_min, a.to_min)
            ax.axvline(0, color=INK2, lw=0.8, ls="--")
        sl = slice(lo, s + 1)
        ax1.axhline(0, color=MUTED, lw=0.8)
        ax1.plot(x[sl], ex_f[sl], color=GRAY, lw=1.5, label="never updated")
        ax1.plot(x[sl], ex_t[sl], color=BLUE, lw=2, label="TRIAGE")
        top = max(0.16, np.nanmax(ex_f[lo:hi]) * 1.15)
        ax1.set_ylim(-0.03, top * 1.18)  # clear band at the top for fix labels
        ax1.set_ylabel("extra log loss\n(5-min rolling)", color=INK2, fontsize=7.5)
        ax1.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
        ax1.text(0.2, -0.025, "shift", color=INK2, fontsize=7)
        for e in evs:
            if e["second"] <= s:
                xm = (e["second"] - t0) / 60
                ok = e["kind"] == "promote"
                ax1.plot([xm, xm], [top * 1.02, top * 1.1], color=BLUE if ok else MUTED, lw=1.5)
                ax1.text(xm, top * 1.12, f"L{e['level']}" + ("" if ok else " ✗"),
                         color=INK2, fontsize=7, ha="center")
        ax2.fill_between(x[sl], -1, 1, where=wrong[sl], color=WRONG, step="post", lw=0)
        ax2.fill_between(x[sl], 0.42, 0.5, where=alarm[sl], color=ALARM, step="post", lw=0)
        ax2.plot(x[sl], sur[sl], color=BLUE, lw=1.3)
        ax2.axhline(tau, color=INK2, lw=0.8, ls=":")
        ax2.text(a.to_min - 0.3, tau + 0.02, "τ", color=INK2, fontsize=8, ha="right")
        ax2.set_ylim(-0.25, 0.5)
        ax2.set_ylabel("surprise\n(3-min mean)", color=INK2, fontsize=7.5)
        ax2.set_xlabel("minutes from injected shift   ·   shaded = model judged wrong   ·   "
                       "orange bar = input alarm (KS)", color=INK2, fontsize=7.5)
        last = [e for e in ev["events"] if e["second"] <= s and e["kind"] in ("promote", "reject", "shadow_start")]
        ver = tr["version"].to_numpy()[s]
        n_ch = sum(e["kind"] == "promote" for e in ev["events"] if t0 <= e["second"] <= s)
        mm = (s - t0) / 60
        state = "model judged WRONG" if wrong[s] else "model reliable"
        state += " · inputs shifted" if alarm[s] else " · inputs stable"
        status.set_text(f"TRIAGE replay   t = {mm:+.1f} min   ·   {state}")
        act = "nothing to fix"
        if last:
            e = last[-1]
            act = {"promote": f"L{e.get('level')} fix promoted", "reject": f"L{e.get('level')} candidate rejected by gate",
                   "shadow_start": f"L{e.get('level')} candidate in 2-min shadow test"}[e["kind"]]
        sub.set_text(f"model changes since shift: {n_ch}   ·   last action: {act}   ·   {ev['note']}")
        fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.12, hspace=0.12)
        return []

    frames = list(range(lo + 60, hi + 1, a.step_s)) + [hi] * 8  # hold the last frame
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    out = Path("results/figures") / f"demo_{a.episode}.gif"
    anim.save(out, writer=PillowWriter(fps=6))
    print(out, f"{out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames")


if __name__ == "__main__":
    main()
