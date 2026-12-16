"""Causal economic & microstructure evaluation: Market-Maker Adverse-Selection Protection
and Spread-Adjusted Directional Taker Check.

Every decision threshold (theta_mm, theta_taker) is calibrated STRICTLY on the champion's
validation block (zero test lookahead) and evaluated on non-overlapping 1-second horizons
(stride = 10 rows of the 100 ms grid) to prevent 10x overlapping-horizon double counting.

Two complementary Optiver-relevant evaluations:
  1. Passive Market-Maker Quote Protection (hero metric):
     A passive 1-lot quoter posts at best bid (mid - 0.5 * spread) and best ask
     (mid + 0.5 * spread). When the 1-s forward mid-price sweeps strictly through a quoted
     side, that side suffers an adverse-selection markout loss:
       bid sweep (fwd < -0.5 * spread): loss = +0.5 * spread + fwd  (< 0)
       ask sweep (fwd > +0.5 * spread): loss = +0.5 * spread - fwd  (< 0)
     A TRIAGE-protected quoter pulls the endangered side whenever its directional risk
     exceeds theta_mm (or pulls both sides during low_trust). Reports:
       * quoting uptime (% of side-seconds quoted)
       * adverse-selection loss per quoted side (bps) & bps saved vs naive / frozen
       * toxic sweep rate & protection efficiency = (% toxic bps avoided) / (% quotes pulled)
         (random pulling = 1.0x; skillful protection > 1.0x).

  2. Spread-Adjusted Directional Taker Check:
     Goes long (+1) when (p_up - p_down) > theta_taker and not low_trust, short (-1) when
     (p_down - p_up) > theta_taker and not low_trust. Reports gross 1-s markout (bps),
     net half-spread markout (paying 0.5 * spread), net full-spread round-trip markout
     (paying 1.0 * spread), hit rate, and toxic wrong-sign rate.
"""
from __future__ import annotations

import numpy as np

from triage.data import block_bootstrap_ci
from triage.stream import RPS


def calibrate_trading_thresholds(P_val: np.ndarray, mm_uptime_target: float = 0.80,
                                 taker_active_target: float = 0.10) -> dict[str, float]:
    """Calibrate strictly causal decision thresholds on the champion's validation block.

    * theta_mm: quantile of side directional probabilities (p_down, p_up) targeting
      `mm_uptime_target` quoting uptime on calm validation data.
    * theta_taker: quantile of |p_up - p_down| targeting `taker_active_target` trade rate.
    """
    P_val = np.asarray(P_val, dtype=np.float64)
    side_probs = np.concatenate([P_val[:, 0], P_val[:, 2]])
    theta_mm = float(np.quantile(side_probs, mm_uptime_target))
    edge = np.abs(P_val[:, 2] - P_val[:, 0])
    theta_taker = float(np.quantile(edge, 1.0 - taker_active_target))
    return {
        "theta_mm": max(theta_mm, 1e-4),
        "theta_taker": max(theta_taker, 1e-4),
        "mm_uptime_target": float(mm_uptime_target),
        "taker_active_target": float(taker_active_target),
    }


def market_maker_eval(P: np.ndarray, low_trust: np.ndarray, fwd_bps: np.ndarray,
                      spread_bps: np.ndarray, theta_mm: float,
                      stride: int = RPS, seed: int = 42) -> dict:
    """Evaluate passive two-sided quote protection on non-overlapping 1-second ticks.

    Returns exact bps adverse-selection metrics plus per-second adverse-selection series
    (for paired bootstrap CIs vs frozen / naive).
    """
    P_s = np.asarray(P[::stride], dtype=np.float64)
    lt_s = np.asarray(low_trust[::stride], dtype=bool)
    fwd_s = np.asarray(fwd_bps[::stride], dtype=np.float64)
    spr_s = np.maximum(np.asarray(spread_bps[::stride], dtype=np.float64), 0.0)
    n = min(len(P_s), len(lt_s), len(fwd_s), len(spr_s))
    P_s, lt_s, fwd_s, spr_s = P_s[:n], lt_s[:n], fwd_s[:n], spr_s[:n]
    half_spr = 0.5 * spr_s

    # Raw adverse-selection sweep losses if a side is quoted (always <= 0, in bps)
    bid_swept = fwd_s < -half_spr
    ask_swept = fwd_s > half_spr
    bid_as_loss = np.where(bid_swept, half_spr + fwd_s, 0.0)   # negative bps when swept
    ask_as_loss = np.where(ask_swept, half_spr - fwd_s, 0.0)   # negative bps when swept

    # Naive always-on quoter (100% uptime on both sides)
    naive_as_per_sec = 0.5 * (bid_as_loss + ask_as_loss)       # avg bps per quoted side-second
    naive_total_as = float((bid_as_loss + ask_as_loss).sum())
    naive_sweep_rate = float(0.5 * (bid_swept.mean() + ask_swept.mean()))

    # Protected quoter: pull bid if p_down > theta_mm or low_trust; pull ask if p_up > theta_mm or low_trust
    q_bid = (~lt_s) & (P_s[:, 0] <= theta_mm)
    q_ask = (~lt_s) & (P_s[:, 2] <= theta_mm)
    n_quoted_sides = int(q_bid.sum() + q_ask.sum())
    uptime = float(n_quoted_sides / max(2 * n, 1))
    pulled_frac = 1.0 - uptime

    prot_bid_as = np.where(q_bid, bid_as_loss, 0.0)
    prot_ask_as = np.where(q_ask, ask_as_loss, 0.0)
    prot_total_as = float((prot_bid_as + prot_ask_as).sum())
    prot_sweeps = int((q_bid & bid_swept).sum() + (q_ask & ask_swept).sum())

    # Adverse selection per active quoted side (bps; less negative = better)
    naive_as_per_quote = float(naive_total_as / max(2 * n, 1))
    prot_as_per_quote = float(prot_total_as / max(n_quoted_sides, 1)) if n_quoted_sides > 0 else 0.0
    as_saved_per_quote = prot_as_per_quote - naive_as_per_quote  # positive = bps saved per quoted side

    # Total adverse selection avoided (bps per elapsed second & % of naive toxic loss dodged)
    as_avoided_pct = (1.0 - prot_total_as / naive_total_as) if naive_total_as < -1e-12 else 0.0
    protection_efficiency = (as_avoided_pct / pulled_frac) if pulled_frac > 1e-6 else 1.0
    toxic_sweep_rate = float(prot_sweeps / max(n_quoted_sides, 1)) if n_quoted_sides > 0 else 0.0

    # Per-second saved toxic loss (total across both sides, bps/sec; >= 0) for block bootstrap
    saved_per_sec = (prot_bid_as + prot_ask_as) - (bid_as_loss + ask_as_loss)
    # Block size = 60 non-overlapping 1-s steps (= 1 minute)
    blk = min(60, max(1, n // 5))
    _, lo_sv, hi_sv = block_bootstrap_ci(saved_per_sec, block=blk, n_boot=500, seed=seed)

    return {
        "n_seconds": int(n),
        "uptime": round(uptime, 4),
        "pulled_frac": round(pulled_frac, 4),
        "naive_sweep_rate": round(naive_sweep_rate, 4),
        "toxic_sweep_rate": round(toxic_sweep_rate, 4),
        "naive_as_bps_per_quote": round(naive_as_per_quote, 4),
        "prot_as_bps_per_quote": round(prot_as_per_quote, 4),
        "as_bps_saved_per_quote": round(as_saved_per_quote, 4),
        "as_avoided_pct": round(float(as_avoided_pct), 4),
        "protection_efficiency": round(float(protection_efficiency), 3),
        "total_toxic_bps_avoided": round(float(prot_total_as - naive_total_as), 2),
        "saved_bps_per_sec_ci95": [round(lo_sv, 4), round(hi_sv, 4)],
        "_per_sec_as": (prot_bid_as + prot_ask_as),
    }


def taker_eval(P: np.ndarray, low_trust: np.ndarray, fwd_bps: np.ndarray,
               spread_bps: np.ndarray, theta_taker: float,
               stride: int = RPS, seed: int = 42) -> dict:
    """Evaluate spread-adjusted directional taker rule on non-overlapping 1-second ticks."""
    P_s = np.asarray(P[::stride], dtype=np.float64)
    lt_s = np.asarray(low_trust[::stride], dtype=bool)
    fwd_s = np.asarray(fwd_bps[::stride], dtype=np.float64)
    spr_s = np.maximum(np.asarray(spread_bps[::stride], dtype=np.float64), 0.0)
    n = min(len(P_s), len(lt_s), len(fwd_s), len(spr_s))
    P_s, lt_s, fwd_s, spr_s = P_s[:n], lt_s[:n], fwd_s[:n], spr_s[:n]

    edge = P_s[:, 2] - P_s[:, 0]
    side = np.where(lt_s, 0, np.where(edge > theta_taker, 1, np.where(edge < -theta_taker, -1, 0)))
    active = side != 0
    n_tr = int(active.sum())
    if n_tr == 0:
        return {
            "n_seconds": int(n), "n_trades": 0, "trade_rate": 0.0,
            "gross_bps_per_trade": 0.0, "net_half_spread_bps": 0.0, "net_full_spread_bps": 0.0,
            "cum_net_half_bps": 0.0, "hit_rate": 0.0, "wrong_sign_rate": 0.0,
            "_per_sec_net_half": np.zeros(n, dtype=np.float64),
        }

    gross = side[active] * fwd_s[active]
    net_half = gross - 0.5 * spr_s[active]
    net_full = gross - spr_s[active]
    per_sec_net_half = np.zeros(n, dtype=np.float64)
    per_sec_net_half[active] = net_half

    hit = float((gross > 0).mean())
    wrong_sign = float((gross < 0).mean())
    return {
        "n_seconds": int(n),
        "n_trades": n_tr,
        "trade_rate": round(float(n_tr / n), 4),
        "gross_bps_per_trade": round(float(gross.mean()), 4),
        "net_half_spread_bps": round(float(net_half.mean()), 4),
        "net_full_spread_bps": round(float(net_full.mean()), 4),
        "cum_net_half_bps": round(float(net_half.sum()), 2),
        "hit_rate": round(hit, 4),
        "wrong_sign_rate": round(wrong_sign, 4),
        "_per_sec_net_half": per_sec_net_half,
    }


def continuous_market_maker_eval(
    P: np.ndarray,
    w_defensive: np.ndarray,
    fwd_bps: np.ndarray,
    spread_bps: np.ndarray,
    theta_mm: float,
    gamma: float = 0.20,
    stride: int = RPS,
    seed: int = 42,
) -> dict:
    """Strictly causal continuous uncertainty-graded quoting (zero test lookahead).

    Replaces the binary `low_trust` kill switch with continuous `w_defensive` risk grading:
      quote_bid_t = (p_down_t + gamma * w_defensive_t) <= theta_mm
      quote_ask_t = (p_up_t   + gamma * w_defensive_t) <= theta_mm
    Maintains exchange quoting presence during sustained shocks (e.g. FOMC) while smoothly
    tightening directional protection as Fixed-Share Hedge raises `w_defensive`.
    """
    P_s = np.asarray(P[::stride], dtype=np.float64)
    wd_s = np.asarray(w_defensive[::stride], dtype=np.float64)
    fwd_s = np.asarray(fwd_bps[::stride], dtype=np.float64)
    spr_s = np.maximum(np.asarray(spread_bps[::stride], dtype=np.float64), 0.0)
    n = min(len(P_s), len(wd_s), len(fwd_s), len(spr_s))
    P_s, wd_s, fwd_s, spr_s = P_s[:n], wd_s[:n], fwd_s[:n], spr_s[:n]
    half_spr = 0.5 * spr_s

    bid_swept = fwd_s < -half_spr
    ask_swept = fwd_s > half_spr
    bid_as_loss = np.where(bid_swept, half_spr + fwd_s, 0.0)
    ask_as_loss = np.where(ask_swept, half_spr - fwd_s, 0.0)

    naive_total_as = float((bid_as_loss + ask_as_loss).sum())
    naive_as_per_quote = float(naive_total_as / max(2 * n, 1))
    naive_sweep_rate = float(0.5 * (bid_swept.mean() + ask_swept.mean()))

    q_bid = (P_s[:, 0] + gamma * wd_s) <= theta_mm
    q_ask = (P_s[:, 2] + gamma * wd_s) <= theta_mm
    n_quoted_sides = int(q_bid.sum() + q_ask.sum())
    uptime = float(n_quoted_sides / max(2 * n, 1))
    pulled_frac = 1.0 - uptime

    prot_bid_as = np.where(q_bid, bid_as_loss, 0.0)
    prot_ask_as = np.where(q_ask, ask_as_loss, 0.0)
    prot_total_as = float((prot_bid_as + prot_ask_as).sum())
    prot_sweeps = int((q_bid & bid_swept).sum() + (q_ask & ask_swept).sum())

    prot_as_per_quote = float(prot_total_as / max(n_quoted_sides, 1)) if n_quoted_sides > 0 else 0.0
    as_saved_per_quote = prot_as_per_quote - naive_as_per_quote
    as_avoided_pct = (1.0 - prot_total_as / naive_total_as) if naive_total_as < -1e-12 else 0.0
    protection_efficiency = (as_avoided_pct / pulled_frac) if pulled_frac > 1e-6 else 1.0
    toxic_sweep_rate = float(prot_sweeps / max(n_quoted_sides, 1)) if n_quoted_sides > 0 else 0.0

    saved_per_sec = (prot_bid_as + prot_ask_as) - (bid_as_loss + ask_as_loss)
    blk = min(60, max(1, n // 5))
    _, lo_sv, hi_sv = block_bootstrap_ci(saved_per_sec, block=blk, n_boot=500, seed=seed)

    return {
        "n_seconds": int(n),
        "gamma": float(gamma),
        "uptime": round(uptime, 4),
        "pulled_frac": round(pulled_frac, 4),
        "naive_sweep_rate": round(naive_sweep_rate, 4),
        "toxic_sweep_rate": round(toxic_sweep_rate, 4),
        "naive_as_bps_per_quote": round(naive_as_per_quote, 4),
        "prot_as_bps_per_quote": round(prot_as_per_quote, 4),
        "as_bps_saved_per_quote": round(as_saved_per_quote, 4),
        "as_avoided_pct": round(float(as_avoided_pct), 4),
        "protection_efficiency": round(float(protection_efficiency), 3),
        "total_toxic_bps_avoided": round(float(prot_total_as - naive_total_as), 2),
        "saved_bps_per_sec_ci95": [round(lo_sv, 4), round(hi_sv, 4)],
        "_per_sec_as": (prot_bid_as + prot_ask_as),
    }


def matched_uptime_pareto(
    P: np.ndarray,
    w_defensive: np.ndarray,
    fwd_bps: np.ndarray,
    spread_bps: np.ndarray,
    uptimes: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    gamma: float = 0.20,
    stride: int = RPS,
) -> dict:
    """Equal-uptime adverse-selection Pareto frontier (ranking curve, like AURC/ROC).

    Forces every policy to quote the exact same fraction `u` of side-seconds (keeping the
    lowest-risk side-seconds ranked by `p_side + gamma * w_defensive`), cleanly separating
    signal quality from quoting frequency.
    """
    P_s = np.asarray(P[::stride], dtype=np.float64)
    wd_s = np.asarray(w_defensive[::stride], dtype=np.float64)
    fwd_s = np.asarray(fwd_bps[::stride], dtype=np.float64)
    spr_s = np.maximum(np.asarray(spread_bps[::stride], dtype=np.float64), 0.0)
    n = min(len(P_s), len(wd_s), len(fwd_s), len(spr_s))
    P_s, wd_s, fwd_s, spr_s = P_s[:n], wd_s[:n], fwd_s[:n], spr_s[:n]
    half_spr = 0.5 * spr_s

    bid_as = np.where(fwd_s < -half_spr, half_spr + fwd_s, 0.0)
    ask_as = np.where(fwd_s > half_spr, half_spr - fwd_s, 0.0)
    losses = np.concatenate([bid_as, ask_as])
    scores = np.concatenate([P_s[:, 0] + gamma * wd_s, P_s[:, 2] + gamma * wd_s])

    naive_tot = float(losses.sum())
    naive_per_q = float(naive_tot / max(len(losses), 1))
    order = np.argsort(scores, kind="mergesort")

    points = []
    for u in uptimes:
        k = max(1, min(len(losses), int(round(u * len(losses)))))
        keep = order[:k]
        prot_tot = float(losses[keep].sum())
        as_per_q = float(prot_tot / k)
        pulled = 1.0 - (k / len(losses))
        avoided_pct = (1.0 - prot_tot / naive_tot) if naive_tot < -1e-12 else 0.0
        eff = (avoided_pct / pulled) if pulled > 1e-6 else 1.0
        points.append({
            "uptime": round(float(k / len(losses)), 4),
            "target_uptime": float(u),
            "prot_as_bps_per_quote": round(as_per_q, 4),
            "as_bps_saved_per_quote": round(as_per_q - naive_per_q, 4),
            "as_avoided_pct": round(float(avoided_pct), 4),
            "total_toxic_bps_avoided": round(float(prot_tot - naive_tot), 2),
            "protection_efficiency": round(float(eff), 3),
        })
    return {
        "n_side_seconds": int(len(losses)),
        "naive_as_bps_per_quote": round(naive_per_q, 4),
        "naive_total_as_bps": round(naive_tot, 2),
        "gamma": float(gamma),
        "points": points,
    }


def compare_trading_vs_frozen(pol_mm: dict, fr_mm: dict, pol_tk: dict, fr_tk: dict,
                              seed: int = 42) -> dict:
    """Paired 1-minute block-bootstrap comparison of a policy vs frozen on the same stream."""
    d_mm = pol_mm["_per_sec_as"] - fr_mm["_per_sec_as"]  # positive = fewer toxic bps lost vs frozen
    d_tk = pol_tk["_per_sec_net_half"] - fr_tk["_per_sec_net_half"]
    blk = min(60, max(1, len(d_mm) // 5))
    mm_m, mm_lo, mm_hi = block_bootstrap_ci(d_mm, block=blk, n_boot=500, seed=seed)
    tk_m, tk_lo, tk_hi = block_bootstrap_ci(d_tk, block=blk, n_boot=500, seed=seed)
    return {
        "mm_as_bps_saved_per_quote_vs_frozen": round(
            pol_mm["prot_as_bps_per_quote"] - fr_mm["prot_as_bps_per_quote"], 4),
        "mm_as_bps_per_sec_diff_vs_frozen": round(mm_m, 4),
        "mm_as_bps_per_sec_diff_ci95": [round(mm_lo, 4), round(mm_hi, 4)],
        "tk_net_half_bps_per_sec_diff_vs_frozen": round(tk_m, 4),
        "tk_net_half_bps_per_sec_diff_ci95": [round(tk_lo, 4), round(tk_hi, 4)],
    }
