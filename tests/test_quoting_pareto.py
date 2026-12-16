"""Unit tests for continuous w_defensive quote-widening & matched-uptime Pareto evaluation."""
from __future__ import annotations

import numpy as np

from triage.experiments.trading_eval import (
    continuous_market_maker_eval,
    market_maker_eval,
    matched_uptime_pareto,
)


def test_continuous_mm_matches_binary_when_gamma_zero_and_no_low_trust():
    P = np.array([
        [0.40, 0.50, 0.10],
        [0.10, 0.50, 0.40],
        [0.10, 0.80, 0.10],
        [0.15, 0.70, 0.15],
    ], dtype=np.float64)
    lt = np.zeros(4, dtype=bool)
    wd = np.array([0.05, 0.10, 0.50, 0.80], dtype=np.float64)
    fwd = np.array([-5.0, +4.0, 0.0, -3.0], dtype=np.float64)
    spr = np.full(4, 2.0, dtype=np.float64)

    r_bin = market_maker_eval(P, lt, fwd, spr, theta_mm=0.30, stride=1)
    r_cnt = continuous_market_maker_eval(P, wd, fwd, spr, theta_mm=0.30, gamma=0.0, stride=1)
    assert r_cnt["uptime"] == r_bin["uptime"]
    assert r_cnt["total_toxic_bps_avoided"] == r_bin["total_toxic_bps_avoided"]
    assert r_cnt["prot_as_bps_per_quote"] == r_bin["prot_as_bps_per_quote"]


def test_continuous_mm_pulls_high_w_defensive_smoothly():
    # Row 3 has modest p_down=0.15 but high w_defensive=0.80 -> 0.15 + 0.25*0.80 = 0.35 > 0.30 -> pulled!
    # Row 2 has w_defensive=0.10 -> 0.10 + 0.25*0.10 = 0.125 <= 0.30 -> still quoted!
    P = np.array([
        [0.40, 0.50, 0.10],  # bid pulled, ask quoted
        [0.10, 0.50, 0.40],  # bid quoted, ask pulled
        [0.10, 0.80, 0.10],  # both quoted
        [0.15, 0.70, 0.15],  # both pulled via w_defensive
    ], dtype=np.float64)
    wd = np.array([0.0, 0.0, 0.10, 0.80], dtype=np.float64)
    fwd = np.array([-5.0, +4.0, 0.0, -3.0], dtype=np.float64)
    spr = np.full(4, 2.0, dtype=np.float64)  # half_spread = 1.0 -> sweeps = [-4, -3, 0, -2] = -9.0

    res = continuous_market_maker_eval(P, wd, fwd, spr, theta_mm=0.30, gamma=0.25, stride=1)
    assert res["uptime"] == 0.5
    assert res["total_toxic_bps_avoided"] == 9.0
    assert res["prot_as_bps_per_quote"] == 0.0
    assert res["protection_efficiency"] == 2.0


def test_matched_uptime_pareto_respects_exact_uptimes_and_monotonic_skill():
    # Perfect risk signal: higher score on toxic sweeps -> 100% toxic dodged at 50% uptime!
    P = np.array([
        [0.9, 0.05, 0.05],  # bid swept (-4), ask safe (0)
        [0.05, 0.05, 0.9],  # bid safe (0), ask swept (-3)
        [0.1, 0.8, 0.1],    # both safe
        [0.8, 0.1, 0.1],    # bid swept (-2), ask safe (0)
    ], dtype=np.float64)
    wd = np.zeros(4, dtype=np.float64)
    fwd = np.array([-5.0, +4.0, 0.0, -3.0], dtype=np.float64)
    spr = np.full(4, 2.0, dtype=np.float64)

    par = matched_uptime_pareto(P, wd, fwd, spr, uptimes=(0.50, 0.75, 1.0), gamma=0.0, stride=1)
    pts = {p["target_uptime"]: p for p in par["points"]}
    assert pts[0.50]["uptime"] == 0.5
    assert pts[0.50]["prot_as_bps_per_quote"] == 0.0
    assert pts[0.50]["protection_efficiency"] == 2.0
    assert pts[1.0]["total_toxic_bps_avoided"] == 0.0
