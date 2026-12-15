"""Downstream Continuous `w_defensive` Quote-Widening & Matched-Uptime Pareto Frontier.

    python -m triage.experiments.quoting_pareto

Consumes ONLY the already-saved, frozen sacred v4 predictions and logs (zero model retraining,
zero hyperparameter re-tuning, zero lookahead) to answer two Optiver market-making questions:
  1. Exchange quoting obligations (solving the fresh Binance FOMC 98.3% binary pause):
     Replaces the binary `low_trust` kill switch with strictly causal continuous uncertainty
     grading `p_side + gamma * w_defensive <= theta_mm` (fixed gamma = 0.20, validation-frozen
     `theta_mm`).
  2. Equal-uptime fairness ("did you win just by pulling more quotes?"):
     Forces Frozen, Scheduled (30m), and TRIAGE v4 (+ w_defensive) to quote the exact same
     uptime (30% to 90%) and compares adverse-selection loss per active quote & efficiency.

Outputs:
  * results/v4/sacred/quoting_pareto_summary.csv
  * results/v4/sacred/quoting_pareto_curves.json
  * results/v4/figures/v4_quoting_pareto.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from triage.experiments.trading_eval import (
    continuous_market_maker_eval,
    market_maker_eval,
    matched_uptime_pareto,
)
from triage.shifts import PRE_S, WARM_S

SACRED_LOGS = Path("results/v4/sacred/binance_logs")
OUT_DIR = Path("results/v4/sacred")
FIG_OUT = Path("results/v4/figures/v4_quoting_pareto.png")

GAMMA_CONT = 0.20
UPTIMES = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
T0_SEC = WARM_S + PRE_S  # 3600 s

EPISODES = [
    ("fomc_2026-12-09_champ1201", "Binance FOMC 9 Dec (fresh 8d)", "results/v4/sacred/binance_fresh_dec_trading.csv"),
    ("cpi_2026-12-10_champ1201", "Binance CPI 10 Dec (fresh 9d)", "results/v4/sacred/binance_fresh_dec_trading.csv"),
    ("fomc_2026-12-09", "Binance FOMC 9 Dec (38d)", "results/v4/sacred/binance_6events_trading.csv"),
    ("cpi_2026-12-10", "Binance CPI 10 Dec (39d)", "results/v4/sacred/binance_6events_trading.csv"),
    ("cpi_2026-11-10", "Binance CPI 10 Nov (9d)", "results/v4/sacred/binance_6events_trading.csv"),
    ("crash_2026-12-03", "Binance Crash 3 Dec (32d, 700 bps)", "results/v4/sacred/binance_6events_trading.csv"),
]


def _load_theta(csv_path: str, episode: str) -> float:
    df = pd.read_csv(csv_path)
    sub = df[df["episode"] == episode]
    if sub.empty:
        raise ValueError(f"Missing theta_mm for {episode} in {csv_path}")
    return float(sub["theta_mm"].iloc[0])


def _extract_post_t0(feather_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_feather(feather_path).iloc[T0_SEC:].reset_index(drop=True)
    P = df[["p_down", "p_flat", "p_up"]].to_numpy(dtype=np.float64)
    lt = df["low_trust"].to_numpy(dtype=np.float64) >= 0.5
    wd = df["w_defensive"].to_numpy(dtype=np.float64) if "w_defensive" in df.columns else np.zeros(len(df))
    fwd = df["fwd_bps"].to_numpy(dtype=np.float64)
    spr = np.maximum(df["spread_bps"].to_numpy(dtype=np.float64), 0.0)
    return P, lt, wd, fwd, spr


def run_quoting_pareto(gamma: float = GAMMA_CONT) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    curves: dict[str, dict] = {}

    for ep_id, label, tr_csv in EPISODES:
        ep_dir = SACRED_LOGS / ep_id
        if not ep_dir.exists():
            continue
        theta_mm = _load_theta(tr_csv, ep_id)
        ep_curves: dict[str, dict] = {"label": label, "theta_mm": theta_mm, "policies": {}}

        for pol_name, fname, mode in (
            ("frozen", "frozen_seconds.feather", "binary"),
            ("scheduled", "scheduled_seconds.feather", "binary"),
            ("triage_v4_binary", "triage_v4_combined_seconds.feather", "binary"),
            ("triage_v4_continuous", "triage_v4_combined_seconds.feather", "continuous"),
        ):
            fpath = ep_dir / fname
            if not fpath.exists():
                continue
            P, lt, wd, fwd, spr = _extract_post_t0(fpath)
            if mode == "binary":
                mm = market_maker_eval(P, lt, fwd, spr, theta_mm=theta_mm, stride=1)
                pareto = matched_uptime_pareto(
                    P, np.zeros_like(wd), fwd, spr, uptimes=UPTIMES, gamma=0.0, stride=1
                )
            else:
                mm = continuous_market_maker_eval(
                    P, wd, fwd, spr, theta_mm=theta_mm, gamma=gamma, stride=1
                )
                pareto = matched_uptime_pareto(
                    P, wd, fwd, spr, uptimes=UPTIMES, gamma=gamma, stride=1
                )

            p50 = next(pt for pt in pareto["points"] if abs(pt["target_uptime"] - 0.50) < 1e-6)
            p70 = next(pt for pt in pareto["points"] if abs(pt["target_uptime"] - 0.70) < 1e-6)
            p80 = next(pt for pt in pareto["points"] if abs(pt["target_uptime"] - 0.80) < 1e-6)

            rows.append({
                "episode": ep_id,
                "label": label,
                "policy": pol_name,
                "theta_mm": round(theta_mm, 4),
                "gamma": gamma if mode == "continuous" else 0.0,
                "causal_uptime": mm["uptime"],
                "naive_as_bps_per_quote": mm["naive_as_bps_per_quote"],
                "causal_as_bps_per_quote": mm["prot_as_bps_per_quote"],
                "causal_total_bps_avoided": mm["total_toxic_bps_avoided"],
                "causal_efficiency": mm["protection_efficiency"],
                "pareto_u50_as_q": p50["prot_as_bps_per_quote"],
                "pareto_u50_eff": p50["protection_efficiency"],
                "pareto_u70_as_q": p70["prot_as_bps_per_quote"],
                "pareto_u70_eff": p70["protection_efficiency"],
                "pareto_u80_as_q": p80["prot_as_bps_per_quote"],
                "pareto_u80_eff": p80["protection_efficiency"],
            })
            ep_curves["policies"][pol_name] = {
                "causal": {k: v for k, v in mm.items() if not k.startswith("_")},
                "pareto": pareto,
            }

        curves[ep_id] = ep_curves

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "quoting_pareto_summary.csv", index=False)
    (OUT_DIR / "quoting_pareto_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")
    return df, curves


def plot_quoting_pareto(df: pd.DataFrame, curves: dict) -> Path:
    """Two-panel Optiver hero figure:
    Left: Equal-Uptime Pareto Frontier on Fresh Binance FOMC 8d & Crash Day 1 (30% to 90% uptime).
    Right: Strictly Causal Fresh Binance FOMC 8d & CPI 9d — Continuous w_def vs Binary vs Baselines.
    """
    INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#4b5563", "#94a3b8", "#e5e7eb", "#fcfcfb"
    TEAL, BLUE, GRAY, LIGHT, RED = "#0d9488", "#2563eb", "#64748b", "#cbd5e1", "#dc2626"

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.2, 3.55), dpi=240, facecolor=SURFACE,
        gridspec_kw={"width_ratios": [1.12, 1.12, 1.05]},
    )

    def style(ax):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)

    # Panel 1 & 2: Matched-Uptime Pareto Frontiers (Fresh FOMC 8d & Crash Day 1)
    for ax, ep_id, title, txt_xy in (
        (ax1, "fomc_2026-12-09_champ1201", "A. Fresh FOMC (8d): Equal-Uptime Pareto", (62, -0.865)),
        (ax2, "crash_2026-12-03", "B. Crash Day 1 (700 bps): Equal-Uptime Pareto", (60, -0.77)),
    ):
        style(ax)
        c = curves[ep_id]["policies"]
        naive = c["frozen"]["pareto"]["naive_as_bps_per_quote"]
        ax.axhline(naive, color=RED, ls=":", lw=1.0, alpha=0.7, label=f"Naive always-on ({naive:.2f})")
        for pname, lab, col, mk, lw in (
            ("scheduled", "Scheduled (30m)", "#94a3b8", "s", 1.5),
            ("frozen", "Frozen champion", "#475569", "^", 1.7),
            ("triage_v4_continuous", "TRIAGE v4 + w_def", TEAL, "o", 2.4),
        ):
            pts = c[pname]["pareto"]["points"]
            xs = [pt["uptime"] * 100 for pt in pts]
            ys = [pt["prot_as_bps_per_quote"] for pt in pts]
            ax.plot(xs, ys, color=col, marker=mk, ms=4.5, lw=lw, label=lab)
        # Highlight 70% uptime advantage
        p70_fr = next(pt for pt in c["frozen"]["pareto"]["points"] if abs(pt["target_uptime"] - 0.70) < 1e-6)
        p70_v4 = next(pt for pt in c["triage_v4_continuous"]["pareto"]["points"] if abs(pt["target_uptime"] - 0.70) < 1e-6)
        gain70 = p70_v4["prot_as_bps_per_quote"] - p70_fr["prot_as_bps_per_quote"]
        ax.annotate(
            f"+{gain70:.2f} bps/q\n({p70_v4['protection_efficiency']:.2f}x @ 70%)",
            xy=(70, p70_v4["prot_as_bps_per_quote"]),
            xytext=txt_xy,
            fontsize=7.2, fontweight="bold", color=TEAL,
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
        )
        ax.set_xlabel("Matched quoting uptime (%)", color=INK2, fontsize=8)
        ax.set_ylabel("AS markout per active quote (bps, higher = better)", color=INK2, fontsize=7.8)
        ax.set_title(title, color=INK, fontsize=8.4, fontweight="bold", loc="left")
        ax.set_xlim(27, 93)
        ax.legend(frameon=False, fontsize=6.9, loc="lower left")

    # Panel 3: Causal Continuous Fix on Fresh FOMC 8d (solves 1.6% -> 32.8% uptime pause!)
    style(ax3)
    sub = df[df["episode"] == "fomc_2026-12-09_champ1201"].set_index("policy")
    bars = [
        ("Scheduled\n(30m)", sub.loc["scheduled", "causal_as_bps_per_quote"], sub.loc["scheduled", "causal_uptime"] * 100, LIGHT),
        ("Frozen\n(8d)", sub.loc["frozen", "causal_as_bps_per_quote"], sub.loc["frozen", "causal_uptime"] * 100, GRAY),
        ("v4 Binary\n(kill switch)", sub.loc["triage_v4_binary", "causal_as_bps_per_quote"], sub.loc["triage_v4_binary", "causal_uptime"] * 100, "#fca5a5"),
        ("v4 Graded\n(w_def, g=0.2)", sub.loc["triage_v4_continuous", "causal_as_bps_per_quote"], sub.loc["triage_v4_continuous", "causal_uptime"] * 100, TEAL),
    ]
    xb = np.arange(len(bars))
    # Plot adverse selection SAVED per active quote vs naive (positive = better) on Fresh FOMC 8d, or AS/q directly
    naive_f = float(sub.loc["frozen", "naive_as_bps_per_quote"])
    saved_vals = [v - naive_f for _, v, _, _ in bars]
    cols = [c for _, _, _, c in bars]
    ax3.axhline(0, color=INK2, lw=0.8)
    ax3.bar(xb, saved_vals, width=0.58, color=cols, edgecolor=SURFACE)
    for i, (lab, asq, up, col) in enumerate(bars):
        sv = saved_vals[i]
        va = "bottom" if sv >= 0 else "top"
        dy = 0.03 if sv >= 0 else -0.04
        ax3.text(i, sv + dy, f"{sv:+.2f} bps/q\n({up:.1f}% up)", ha="center", va=va,
                 fontsize=6.8, fontweight="bold" if i == 3 else "normal",
                 color=TEAL if i == 3 else (RED if sv < 0 else INK2))
    ax3.set_xticks(xb)
    ax3.set_xticklabels([b[0] for b in bars], fontsize=7.0)
    ax3.set_ylabel("AS bps/q saved vs naive (zero lookahead)", color=INK2, fontsize=7.8)
    ax3.set_title("C. Causal FOMC 8d: Graded Fix (1.6% -> 32.8%)", color=INK, fontsize=8.2, fontweight="bold", loc="left")
    ax3.set_ylim(min(saved_vals) - 0.25, max(saved_vals) + 0.16)

    fig.tight_layout(w_pad=1.6)
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, facecolor=SURFACE)
    plt.close(fig)
    return FIG_OUT


def main() -> None:
    df, curves = run_quoting_pareto()
    p = plot_quoting_pareto(df, curves)
    print(f"Wrote {OUT_DIR / 'quoting_pareto_summary.csv'}, curves JSON, and {p}")
    cols = ["episode", "policy", "causal_uptime", "causal_as_bps_per_quote", "causal_total_bps_avoided",
            "pareto_u50_as_q", "pareto_u70_as_q", "pareto_u70_eff", "pareto_u80_eff"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
