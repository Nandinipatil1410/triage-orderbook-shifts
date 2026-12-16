"""Publication-grade finals figures for TRIAGE v4 -> results/v4/figures/*.png

    python -m triage.experiments.figures_v4

Never overwrites original v2/v3 figures in results/figures/. Writes strictly to results/v4/figures/.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"
BLUE = "#2a78d6"
ORANGE = "#e07b39"
GREEN = "#0ca30c"
RED = "#c84255"
GRAY = "#898781"
LIGHT = "#b8b7b0"
PURPLE = "#7d5ba6"

OUT = Path("results/v4/figures")


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_latency_concurrent() -> Path:
    """Latency on two hours of our own recording (quiet and FOMC), and single-row model inference."""
    d = json.loads(Path("results/v4/latency_fastpath_v4.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.4), dpi=220, facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1.42, 1.0]})

    # Panel 1: raw message in -> forecast out, p99 (bars) and p50 (white dots)
    style(ax1)
    keys = [
        ("legacy_1model_idle", "old book\n1 model"),
        ("opt_1model_idle", "1 model"),
        ("opt_4head_pre_l2_idle", "4 heads"),
        ("opt_4head_post_l2_idle", "4 heads\nafter L2 fix"),
        ("opt_4head_pre_l2_concurrent_l3", "4 heads\n+ retraining"),
        ("opt_4head_post_l2_concurrent_l3", "after L2 fix\n+ retraining"),
    ]
    x = np.arange(len(keys))
    top = 0.0
    for off, hour, col, lab in ((-0.19, "quiet", BLUE, "quiet hour p99"), (0.19, "fomc", ORANGE, "FOMC hour p99")):
        p99 = [d[hour][k]["fast_path_total"]["p99_ms"] for k, _ in keys]
        p50 = [d[hour][k]["fast_path_total"]["p50_ms"] for k, _ in keys]
        ax1.bar(x + off, p99, width=0.36, color=col, edgecolor=SURFACE, label=lab)
        ax1.plot(x + off, p50, "o", ms=3.4, color="white", mec=INK, mew=0.6, ls="none",
                 label="median" if hour == "fomc" else None)
        for i, v in enumerate(p99):
            ax1.text(i + off, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color=INK)
        top = max(top, *p99)
    ax1.axhline(2.0, color=RED, ls="--", lw=1.1, label="2 ms target")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lab for _, lab in keys], fontsize=6.4)
    ax1.set_ylabel("raw message to forecast (ms)", color=INK2, fontsize=8)
    ax1.set_title("Hot path on our own recordings", color=INK, fontsize=8.5, loc="left")
    ax1.legend(frameon=False, fontsize=6.6, loc="upper left", ncol=4, columnspacing=1.0, handletextpad=0.5)
    ax1.set_ylim(0, top * 1.22)

    # Panel 2: Direct single-row (1x20) inference comparison
    style(ax2)
    sr = d["single_row_inference_comparison"]
    mkeys = [
        ("single_lgbm_champion", "1× LightGBM", BLUE),
        ("bank_4head_pre_l2_shared", "4-head\n(pre-L2)", "#4d94e6"),
        ("online_sgd_adwin", "OnlineSGD\n(Welford)", ORANGE),
        ("bank_4head_post_l2_distinct", "4-head\n(post-L2)", GREEN),
        ("adaptive_forest_adwin_10trees", "ARF-style\n(10 trees)", RED),
    ]
    xm = np.arange(len(mkeys))
    mp99 = [sr[k]["p99_ms"] for k, _, _ in mkeys]
    ax2.bar(xm, mp99, width=0.55, color=[c for _, _, c in mkeys], edgecolor=SURFACE)
    ax2.axhline(2.0, color=RED, ls="--", lw=1.0)
    for i, v in enumerate(mp99):
        ax2.text(i, v + 0.05, f"{v:.2f}ms", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lab for _, lab, _ in mkeys], fontsize=6.8)
    ax2.set_ylabel("single-row inference p99 (ms)", color=INK2, fontsize=8)
    ratio = sr["adaptive_forest_adwin_10trees"]["p99_ms"] / sr["bank_4head_pre_l2_shared"]["p99_ms"]
    ax2.set_title(f"Single-row p99: 4 heads are {ratio:.1f}× faster than ARF", color=INK, fontsize=8.3, loc="left")
    ax2.set_ylim(0, max(mp99) * 1.2)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v4_latency_concurrent.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def fig_real_events_v4() -> Path:
    """All 11 real-event runs (6 Binance 11-01 + 2 fresh Binance 12-01 + 3 Bybit Dec) comparing v4 vs baselines."""
    b6 = pd.read_csv("results/v4/sacred/binance_6events_summary.csv")
    bf = pd.read_csv("results/v4/sacred/binance_fresh_dec_summary.csv")
    by = pd.read_csv("results/v4/sacred/bybit_dec_summary.csv")
    v2_b6 = pd.read_csv("results/binance_events/all_events.csv")
    v2_by = pd.read_csv("results/bybit/dec_events/summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=220, facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel 1: 6 Binance events (39d/9d champ 2026-11-01)
    style(ax1)
    order = ["cpi_2026-11-10", "cpi_2026-12-10", "fomc_2026-12-09",
             "crash_2026-12-03", "crash_2026-12-04", "crash_2026-12-05"]
    labs = ["CPI\n10 Nov", "CPI\n10 Dec", "FOMC\n9 Dec", "Crash\n3 Dec", "Crash\n4 Dec", "Crash\n5 Dec"]
    x = np.arange(len(order))
    w = 0.20

    def get_vals(df, col_ep, pol):
        sub = df[df["policy"] == pol].set_index(col_ep).loc[order]
        return sub["diff_vs_frozen_60min"].to_numpy(float)

    series1 = [
        ("scheduled (30m)", get_vals(b6, "episode", "scheduled"), LIGHT),
        ("TRIAGE v2", get_vals(v2_b6, "event", "triage"), "#86b6ef"),
        ("ARF-style", get_vals(b6, "episode", "adaptive_forest_adwin"), ORANGE),
        ("TRIAGE v4", get_vals(b6, "episode", "triage_v4_combined"), BLUE),
    ]
    ax1.axhline(0, color=INK2, lw=0.9)
    for j, (lab, vals, col) in enumerate(series1):
        ax1.bar(x + (j - 1.5) * w, vals, width=w, color=col, edgecolor=SURFACE, lw=0.6, label=lab)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labs, fontsize=7.2)
    ax1.set_ylabel("60-min log-loss vs frozen (neg = better)", color=INK2, fontsize=8)
    ax1.set_title("6 Real Binance shocks: v4 is #1 on 6/6 (beats scheduled on crashes)", color=INK, fontsize=8.3, loc="left")
    ax1.legend(frameon=False, fontsize=6.8, loc="upper right", ncol=2)

    # Panel 2: Fresh champions (Binance 12-01 age 8-9d + Bybit Dec age 30d/31d/1d)
    style(ax2)
    f_specs = [
        ("Bin FOMC\n(8d)", bf, "fomc_2026-12-09_champ1201", None),
        ("Bin CPI\n(9d)", bf, "cpi_2026-12-10_champ1201", None),
        ("Byb FOMC\n(30d)", by, "bybit_fomc_2026-12-09_age30d", v2_by),
        ("Byb CPI\n(31d)", by, "bybit_cpi_2026-12-10_age31d", v2_by),
        ("Byb CPI\n(1d)", by, "bybit_cpi_2026-12-10_age1d", v2_by),
    ]
    xf = np.arange(len(f_specs))
    wf = 0.25
    sc_v, arf_v, v4_v = [], [], []
    for _, df_, eid, _ in f_specs:
        sub = df_[df_["episode"] == eid].set_index("policy")
        sc_v.append(float(sub.loc["scheduled", "diff_vs_frozen_60min"]))
        arf_v.append(float(sub.loc["adaptive_forest_adwin", "diff_vs_frozen_60min"]))
        v4_v.append(float(sub.loc["triage_v4_combined", "diff_vs_frozen_60min"]))
    ax2.axhline(0, color=INK2, lw=0.9)
    ax2.bar(xf - wf, sc_v, width=wf, color=LIGHT, edgecolor=SURFACE, label="scheduled")
    ax2.bar(xf, arf_v, width=wf, color=ORANGE, edgecolor=SURFACE, label="ARF-style")
    ax2.bar(xf + wf, v4_v, width=wf, color=BLUE, edgecolor=SURFACE, label="TRIAGE v4")
    ax2.set_xticks(xf)
    ax2.set_xticklabels([s[0] for s in f_specs], fontsize=6.8)
    ax2.set_title("Fresh Binance (8-9d) & Bybit Dec: v4 wins 5/5", color=INK, fontsize=8.3, loc="left")
    ax2.legend(frameon=False, fontsize=6.8, loc="lower right")

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v4_real_events_11runs.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def fig_mm_adverse_selection() -> Path:
    """Optiver hero figure: Passive Market-Maker Adverse-Selection Protection across fresh Binance, Bybit & unseen_invert."""
    bf = pd.read_csv("results/v4/sacred/binance_fresh_dec_trading.csv")
    by = pd.read_csv("results/v4/sacred/bybit_dec_trading.csv")
    un = pd.read_csv("results/v4/sacred/v3_unseen_trading.csv")

    cases = [
        ("Bin CPI\n10 Dec (9d)", bf[bf["episode"] == "cpi_2026-12-10_champ1201"]),
        ("Byb FOMC\n9 Dec (30d)", by[by["episode"] == "bybit_fomc_2026-12-09_age30d"]),
        ("Byb CPI\n10 Dec (31d)", by[by["episode"] == "bybit_cpi_2026-12-10_age31d"]),
        ("Byb CPI\n10 Dec (1d)", by[by["episode"] == "bybit_cpi_2026-12-10_age1d"]),
        ("Unseen Inv\n(Dec 1)", un[un["episode"] == "unseen_invert:2026-12-01"]),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=220, facecolor=SURFACE)

    # Panel 1: Adverse-selection bps saved per active quote vs naive always-on quoter
    style(ax1)
    x = np.arange(len(cases))
    w = 0.25
    fr_sv, sc_sv, v4_sv = [], [], []
    fr_tot, sc_tot, v4_tot = [], [], []
    for _, sub in cases:
        s = sub.set_index("policy")
        fr_sv.append(float(s.loc["frozen", "as_bps_saved_per_quote"]))
        sc_sv.append(float(s.loc["scheduled", "as_bps_saved_per_quote"]))
        v4_sv.append(float(s.loc["triage_v4_combined", "as_bps_saved_per_quote"]))
        fr_tot.append(float(s.loc["frozen", "total_toxic_bps_avoided"]))
        sc_tot.append(float(s.loc["scheduled", "total_toxic_bps_avoided"]))
        v4_tot.append(float(s.loc["triage_v4_combined", "total_toxic_bps_avoided"]))

    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.bar(x - w, fr_sv, width=w, color=GRAY, edgecolor=SURFACE, label="Frozen quoter")
    ax1.bar(x, sc_sv, width=w, color=LIGHT, edgecolor=SURFACE, label="Scheduled (30m)")
    ax1.bar(x + w, v4_sv, width=w, color=GREEN, edgecolor=SURFACE, label="TRIAGE v4")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cases], fontsize=6.7)
    ax1.set_ylabel("AS bps saved per active quote (vs naive)", color=INK2, fontsize=8)
    ax1.set_title("Passive MM quote protection: bps saved per active quote", color=INK, fontsize=8.3, loc="left")
    ax1.legend(frameon=False, fontsize=6.8, loc="upper right")

    # Panel 2: Total toxic sweep bps avoided over the post-event hour
    style(ax2)
    ax2.bar(x - w, fr_tot, width=w, color=GRAY, edgecolor=SURFACE, label="Frozen quoter")
    ax2.bar(x, sc_tot, width=w, color=LIGHT, edgecolor=SURFACE, label="Scheduled (30m)")
    ax2.bar(x + w, v4_tot, width=w, color=BLUE, edgecolor=SURFACE, label="TRIAGE v4")
    for i, (fv, vv) in enumerate(zip(fr_tot, v4_tot)):
        diff = vv - fv
        ax2.text(i + w, vv + 120, f"+{diff:.0f}", ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in cases], fontsize=6.7)
    ax2.set_ylabel("total toxic sweep bps avoided (1 hr)", color=INK2, fontsize=8)
    ax2.set_title("Total toxic loss avoided (+bps vs Frozen labeled)", color=INK, fontsize=8.3, loc="left")
    ax2.set_ylim(0, max(v4_tot) * 1.18)
    ax2.legend(frameon=False, fontsize=6.8, loc="upper right")

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v4_mm_adverse_selection.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def fig_heldout_28ep() -> Path | None:
    """28 held-out episodes: Pre-registered v2 vs Post-diagnosis v4 (first 10 min & full 60 min)."""
    hp = Path("results/v4/sacred/heldout_hypotheses.json")
    if not hp.exists():
        return None
    h = json.loads(hp.read_text(encoding="utf-8"))
    tbl = h["table"]
    types = ["covariate_splice", "concept_invert", "prior_shift"]
    labs = ["Covariate splice\n(N = 8)", "Concept invert\n(N = 10)", "Prior shift 3×\n(N = 10)"]
    pols = [
        ("frozen", "Frozen", GRAY),
        ("scheduled", "Scheduled (30m)", LIGHT),
        ("triage_v2", "TRIAGE v2 (pre-reg)", "#86b6ef"),
        ("hedge_only", "Hedge only", ORANGE),
        ("triage_v4_no_hedge", "v4 slow-path only", PURPLE),
        ("triage_v4_combined", "TRIAGE v4 (post-diag)", BLUE),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=220, facecolor=SURFACE)
    x = np.arange(len(types))
    w = 0.13

    for ax, metric, title in (
        (ax1, "by_type_extra10", "First 10 min extra log loss (28 held-out episodes)"),
        (ax2, "by_type_extra60", "Full 60 min extra log loss (28 held-out episodes)"),
    ):
        style(ax)
        ymax = 0.0
        for j, (pn, lab, col) in enumerate(pols):
            vals = [tbl[pn][metric][t] for t in types]
            ymax = max(ymax, max(vals))
            ax.bar(x + (j - 2.5) * w, vals, width=w, color=col, edgecolor=SURFACE, lw=0.5, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=7.5)
        ax.set_ylabel("extra log loss vs oracle (lower = better)", color=INK2, fontsize=8)
        ax.set_title(title, color=INK, fontsize=8.3, loc="left")
        ax.set_ylim(0, ymax * 1.14)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.0, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.995))

    fig.tight_layout(rect=(0, 0, 1, 0.91))
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v4_heldout_28ep.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def main() -> None:
    print(fig_latency_concurrent())
    print(fig_real_events_v4())
    print(fig_mm_adverse_selection())
    p4 = fig_heldout_28ep()
    if p4 is not None:
        print(p4)


if __name__ == "__main__":
    main()
