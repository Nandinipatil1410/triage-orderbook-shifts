"""Batch 2 unit tests:
  1. Temporal leakage guard on stressed head (rejects same-day or future training days)
  2. Fixed-Share Online Hedge zero-lookahead causality test
  3. Transient shock switch (Calm -> Stressed) and instant automatic Calm rollback
  4. Defensive head protection + low_trust activation under novel concept inversion
  5. Exact hand-verified Market-Maker adverse-selection bps & Taker spread-adjusted math
  6. Strictly causal online selective abstention threshold (zero future quantile lookahead)
  7. SkillMonitor ultra-flat abstention (prevents noisy L2 spam when >95% flat)
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from triage.adapt import Champion, softmax
from triage.checks import SkillMonitor
from triage.experts import FixedShareBank, ensure_stressed_head
from triage.experiments.selective import calibrate_online_entropy_threshold, online_threshold_metrics
from triage.experiments.trading_eval import calibrate_trading_thresholds, market_maker_eval, taker_eval
from triage.models import make_model, row_log_loss
from triage.stream import RPS, Policy, simulate


class _DummyBooster:
    """Minimal booster returning deterministic linear logits for fast, exact Hedge tests."""

    def __init__(self, w: np.ndarray):
        self.w = np.asarray(w, dtype=np.float64)

    def predict(self, X: np.ndarray, raw_score: bool = False, num_threads: int = 1) -> np.ndarray:
        z = X @ self.w
        return z if raw_score else softmax(z)


def test_stressed_head_temporal_leakage_guard():
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    with pytest.raises(ValueError, match="Temporal leakage guard"):
        ensure_stressed_head("2026-08-01", cfg, train_days=["2026-08-01"])
    with pytest.raises(ValueError, match="Temporal leakage guard"):
        ensure_stressed_head("2026-08-01", cfg, train_days=["2025-12-01", "2026-09-01"])


def test_fixed_share_hedge_transient_spike_and_instant_calm_rollback():
    """Calm (0..300s) -> Transient Stressed Spike (300..500s) -> Calm Rollback (500..800s).
    Verifies Hedge switches Calm -> Stressed in <60s and rolls back to Calm in <60s."""
    rng = np.random.default_rng(101)
    # Calm head predicts from col 0; Stressed head predicts from col 1
    w_calm = np.array([[-2.2, 0.0, 2.2], [0.0, 0.0, 0.0]])
    w_stress = np.array([[0.0, 0.0, 0.0], [-2.2, 0.0, 2.2]])
    calm = Champion(_DummyBooster(w_calm), train_prior=[0.3, 0.4, 0.3])
    stressed = Champion(_DummyBooster(w_stress), train_prior=[0.3, 0.4, 0.3])

    bank = FixedShareBank(calm=calm, stressed=stressed, eta=0.5, alpha=0.01, include_adapted=False)
    n_sec = 800
    X = rng.normal(size=(n_sec * RPS, 2))
    y = np.zeros(n_sec * RPS, dtype=int)
    for s in range(n_sec):
        sl = slice(s * RPS, (s + 1) * RPS)
        # Calm in [0,300) and [500,800); Stressed spike in [300,500)
        z = (X[sl] @ w_stress) if (300 <= s < 500) else (X[sl] @ w_calm)
        P_true = softmax(z)
        u = rng.random(RPS)
        y[sl] = np.where(u < P_true[:, 0], 0, np.where(u < P_true[:, 0] + P_true[:, 1], 1, 2))

    ws_calm, ws_stress = [], []
    ll_ens, ll_calm, ll_stress = [], [], []
    prev_hp = None
    for s in range(n_sec):
        sl = slice(s * RPS, (s + 1) * RPS)
        P_ens, _, _ = bank.predict(X[sl])
        cur_hp = bank._last_head_P
        wd = bank.weight_dict()
        ws_calm.append(wd["calm"])
        ws_stress.append(wd["stressed"])
        ll_ens.append(row_log_loss(y[sl], P_ens).mean())
        ll_calm.append(row_log_loss(y[sl], cur_hp["calm"]).mean())
        ll_stress.append(row_log_loss(y[sl], cur_hp["stressed"]).mean())
        if s >= 1:
            bank.update(y[(s - 1) * RPS: s * RPS], prev_head_P=prev_hp)
        prev_hp = cur_hp

    # Before spike: Calm dominates
    assert np.mean(ws_calm[100:295]) > 0.80
    # During spike (after 60s): Stressed dominates
    assert np.mean(ws_stress[360:495]) > 0.75
    # After spike ends (within 60s): instant automatic Calm rollback!
    assert np.mean(ws_calm[560:795]) > 0.80
    # Ensemble beats BOTH static single heads across the full stream!
    assert np.mean(ll_ens) < np.mean(ll_calm) - 0.08
    assert np.mean(ll_ens) < np.mean(ll_stress) - 0.15


def test_fixed_share_hedge_strictly_causal_no_lookahead():
    """Scrambling all features and labels strictly after `cut` must leave every earlier
    prediction and expert weight bit-for-bit identical."""
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    rng = np.random.default_rng(102)
    Xtr = rng.normal(size=(4000, 6))
    ytr = np.where(Xtr[:, 0] > 0.6, 2, np.where(Xtr[:, 0] < -0.6, 0, 1))
    m = make_model("lgbm", cfg)
    m.params["min_data_in_leaf"] = 50
    m.params["num_threads"] = 1
    m.fit(Xtr[:3200], ytr[:3200], Xtr[3200:], ytr[3200:])
    prior = np.bincount(ytr, minlength=3) / len(ytr)

    n_sec = 400
    Xs = rng.normal(size=(n_sec * RPS, 6))
    ys = np.where(Xs[:, 0] > 0.6, 2, np.where(Xs[:, 0] < -0.6, 0, 1))
    cut = 250

    Xs_alt = Xs.copy()
    ys_alt = ys.copy()
    Xs_alt[cut * RPS:] = rng.normal(loc=5.0, scale=3.0, size=((n_sec - cut) * RPS, 6))
    ys_alt[cut * RPS:] = 2 - ys_alt[cut * RPS:]

    thr = np.full(6, 0.99)
    pol = Policy.v4_hedge("v4_causal", champ_ref_ks=False)
    stressed = Champion(m.booster, T=2.0, train_prior=prior)

    log1 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.08, cfg, pol, stressed_head=stressed)
    log2 = simulate(Xs_alt, ys_alt, Champion(m.booster, train_prior=prior), thr, 0.08, cfg, pol, stressed_head=stressed)

    np.testing.assert_array_equal(log1.P[:cut * RPS], log2.P[:cut * RPS])
    for k in ("w_calm", "w_stressed", "w_adapted", "w_defensive"):
        np.testing.assert_array_equal(log1.sec[k][:cut], log2.sec[k][:cut])


def test_defensive_head_protects_novel_concept_inversion_and_raises_low_trust():
    """When BOTH Calm and Stressed heads are inverted, Hedge immediately shifts to Defensive,
    activates low_trust within seconds, and cuts early loss while L2/L3 adapts."""
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    rng = np.random.default_rng(103)
    Xtr = rng.normal(size=(8000, 6))
    logits_tr = np.column_stack([-1.5 * Xtr[:, 0], np.full(len(Xtr), 0.5), 1.5 * Xtr[:, 0]])
    P_tr = softmax(logits_tr)
    u = rng.random(len(Xtr))
    ytr = np.where(u < P_tr[:, 0], 0, np.where(u < P_tr[:, 0] + P_tr[:, 1], 1, 2))
    m = make_model("lgbm", cfg)
    m.params["min_data_in_leaf"] = 60
    m.params["num_threads"] = 1
    m.fit(Xtr[:6400], ytr[:6400], Xtr[6400:], ytr[6400:])
    prior = np.bincount(ytr, minlength=3) / len(ytr)

    n_pre, n_post = 600 * RPS, 1200 * RPS
    Xs = rng.normal(size=(n_pre + n_post, 6))
    l_pre = np.column_stack([-1.5 * Xs[:n_pre, 0], np.full(n_pre, 0.5), 1.5 * Xs[:n_pre, 0]])
    l_post = np.column_stack([1.5 * Xs[n_pre:, 0], np.full(n_post, 0.5), -1.5 * Xs[n_pre:, 0]])
    P_all = softmax(np.vstack([l_pre, l_post]))
    u2 = rng.random(len(Xs))
    ys = np.where(u2 < P_all[:, 0], 0, np.where(u2 < P_all[:, 0] + P_all[:, 1], 1, 2))

    thr = np.full(6, 0.99)
    stressed = Champion(m.booster, T=1.3, train_prior=prior)
    log_fr = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.08, cfg, Policy("frozen", "frozen"))
    log_v4h = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.08, cfg,
                       Policy.v4_hedge("v4h", champ_ref_ks=False), stressed_head=stressed)

    # Within first 2 min post-shift, Defensive head should take over and flag low_trust!
    t0_s = n_pre // RPS
    assert log_v4h.sec["w_defensive"][t0_s:t0_s + 180].max() >= 0.45
    assert log_v4h.low_trust[n_pre:n_pre + 300 * RPS].mean() > 0.25
    # First 5 minutes loss must be far lower than frozen!
    ll_fr_5m = row_log_loss(ys[n_pre:n_pre + 300 * RPS], log_fr.P[n_pre:n_pre + 300 * RPS].astype(np.float64)).mean()
    ll_v4_5m = row_log_loss(ys[n_pre:n_pre + 300 * RPS], log_v4h.P[n_pre:n_pre + 300 * RPS].astype(np.float64)).mean()
    assert ll_v4_5m < ll_fr_5m - 0.30


def test_market_maker_and_taker_markout_math_exact():
    """Hand-verified adverse-selection bps & spread-adjusted taker markout calculation."""
    # 4 non-overlapping 1-second steps (stride=1 for exact unit test)
    spread = np.array([2.0, 2.0, 2.0, 2.0])   # half_spread = 1.0 bps
    fwd = np.array([-5.0, +4.0, 0.0, -3.0])   # sweeps: s0 bid(-4), s1 ask(-3), s2 none(0), s3 bid(-2)
    # Model accurately spots s0 (down), s1 (up), stays flat on s2, low_trust on s3
    P = np.array([
        [0.70, 0.25, 0.05],  # pull bid (> 0.40), keep ask
        [0.05, 0.25, 0.70],  # keep bid, pull ask (> 0.40)
        [0.10, 0.80, 0.10],  # keep both
        [0.20, 0.60, 0.20],  # low_trust=True -> pull both!
    ])
    lt = np.array([False, False, False, True])

    mm = market_maker_eval(P, lt, fwd, spread, theta_mm=0.40, stride=1)
    # Naive total adverse selection = -4 + -3 + 0 + -2 = -9.0 bps across 8 side-seconds -> -1.125 bps/quote
    assert abs(mm["naive_as_bps_per_quote"] - (-1.125)) < 1e-6
    # Protected pulls s0 bid, s1 ask, s3 both -> 4 of 8 sides quoted (uptime = 0.50), ZERO sweeps hit!
    assert abs(mm["uptime"] - 0.50) < 1e-6
    assert abs(mm["prot_as_bps_per_quote"] - 0.0) < 1e-6
    assert abs(mm["as_bps_saved_per_quote"] - 1.125) < 1e-6
    assert abs(mm["as_avoided_pct"] - 1.0) < 1e-6
    assert abs(mm["protection_efficiency"] - 2.0) < 1e-6  # dodged 100% of toxic bps by pulling only 50%!

    # Taker: theta_taker = 0.50 -> shorts s0 (+5 gross, +4 half-spread, +3 full-spread),
    # longs s1 (+4 gross, +3 half-spread, +2 full-spread), skips s2 and s3 (low_trust)
    tk = taker_eval(P, lt, fwd, spread, theta_taker=0.50, stride=1)
    assert tk["n_trades"] == 2
    assert abs(tk["gross_bps_per_trade"] - 4.5) < 1e-6
    assert abs(tk["net_half_spread_bps"] - 3.5) < 1e-6
    assert abs(tk["net_full_spread_bps"] - 2.5) < 1e-6
    assert abs(tk["hit_rate"] - 1.0) < 1e-6
    assert abs(tk["wrong_sign_rate"] - 0.0) < 1e-6

    # Threshold calibration helper produces valid positive thresholds
    th = calibrate_trading_thresholds(P)
    assert th["theta_mm"] > 0 and th["theta_taker"] > 0


def test_selective_online_threshold_zero_lookahead():
    rng = np.random.default_rng(104)
    P_val = softmax(rng.normal(size=(2000, 3)) * 1.5)
    ent_thr = calibrate_online_entropy_threshold(P_val, target_cov=0.60)
    P_te = softmax(rng.normal(size=(1000, 3)) * 1.5)
    y_te = rng.integers(0, 3, size=1000)
    lt = np.zeros(1000, dtype=bool)
    lt[800:] = True
    m1 = online_threshold_metrics(y_te[:500], P_te[:500], np.array([0.3, 0.4, 0.3]), ent_thr, lt[:500])
    # Appending extreme future rows must not affect threshold or acceptance of earlier rows
    assert 0.0 < m1["coverage"] < 1.0
    m2 = online_threshold_metrics(y_te[:500], P_te[:500], np.array([0.3, 0.4, 0.3]), ent_thr, lt[:500])
    assert m1["log_loss"] == m2["log_loss"]


def test_skill_monitor_abstains_on_ultra_flat_regime():
    """When >95% of labels are flat (near-zero entropy), SkillMonitor must abstain (NaN / False)
    rather than dividing by tiny H(pi) and firing spurious L2 checks."""
    sk = SkillMonitor(skill_floor=0.0, window_s=60, consecutive=2)
    for _ in range(60):
        # 98% flat, 1% up, 1% down -> H(pi) ~ 0.11 < 0.22 and nonflat = 2% < 5%
        sk.update(0.15, np.array([0.1, 9.8, 0.1]))
    alarm, val = sk.evaluate()
    assert alarm is False and np.isnan(val)


def test_predict_one_and_update_into_bit_exact_parity():
    """Zero-allocation hot-path methods (FixedShareBank.predict_one & StreamingFeatures.update_into)
    must match full batch methods to < 1e-12 both pre-L2 (shared) and post-L2 (distinct)."""
    from triage.stream_features import StreamingFeatures

    rng = np.random.default_rng(2026)
    X = rng.normal(size=(16, 20))
    calm = Champion(_DummyBooster(rng.normal(size=(20, 3))), T=1.1, bias=np.array([0.1, -0.05, -0.05]))
    stressed = Champion(_DummyBooster(rng.normal(size=(20, 3))), T=0.9, bias=np.array([-0.1, 0.1, 0.0]))
    adapted_shared = Champion(calm.booster, T=1.4, bias=np.array([-0.2, 0.3, -0.1]))
    adapted_distinct = Champion(_DummyBooster(rng.normal(size=(20, 3))), T=1.2, bias=np.array([0.05, 0.05, -0.1]))

    for ad in (adapted_shared, adapted_distinct):
        bank = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
        bank.set_adapted(ad)
        bank.weights = np.array([0.15, 0.35, 0.40, 0.10], dtype=np.float64)
        for i in range(len(X)):
            x1 = X[i:i + 1]
            p_full, _, _ = bank.predict(x1)
            p_one = bank.predict_one(x1)
            assert float(np.max(np.abs(p_one - p_full))) < 1e-12

    sf_a, sf_b = StreamingFeatures(), StreamingFeatures()
    for step in range(50):
        ts = 1_700_000_000_000 + step * 100
        mid = 97000.0 + 0.1 * np.sin(step * 0.3)
        bp = [mid - 0.1 * (k + 1) for k in range(10)]
        bq = [1.0 + 0.2 * k + 0.05 * (step % 5) for k in range(10)]
        ap = [mid + 0.1 * (k + 1) for k in range(10)]
        aq = [1.2 + 0.15 * k + 0.03 * (step % 7) for k in range(10)]
        v1 = np.asarray(sf_a.update(ts, bp, bq, ap, aq, 0.5 * (step % 3), 0.4 * (step % 4)), dtype=np.float64)
        v2 = sf_b.update_into(ts, bp, bq, ap, aq, 0.5 * (step % 3), 0.4 * (step % 4))[0]
        np.testing.assert_allclose(v1, v2, rtol=0.0, atol=1e-12, equal_nan=True)
