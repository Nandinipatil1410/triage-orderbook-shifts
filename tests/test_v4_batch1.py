"""Batch 1 unit tests for TRIAGE v4 fixes:
  1. L1 self-anesthesia killed (raw surprise + skill + T>1.8 escalation catches concept_invert)
  2. Two-sided surprise catches shifts toward 'flat' cleanly without KS or PriorMonitor
  3. Fair shadow gate promotes strong L2/L3 candidates under shifted class priors & small support,
     while still blocking degenerate class-collapsing candidates
  4. Causal split-window L1 guard rejects calm noise and accepts true calibration shifts
  5. ADWIN [0, 1] rescaling + Murphy SkillMonitor immunity to L1 temperature inflation
  6. Champion-reference orthogonal-family KS avoids collinear false alarms & catches gradual drift
  7. OnlineSGDADWIN running Welford mean/variance update is exact and causal
"""
from __future__ import annotations

import numpy as np
import yaml

from triage.adapt import Champion, fit_temperature, gate, guard_l1_fit, softmax
from triage.checks import ChampionRefKSMonitor, SkillMonitor, SurpriseMonitor
from triage.models import make_model, row_entropy, row_log_loss
from triage.online_baselines import OnlineSGDADWIN
from triage.stream import RPS, Policy, simulate


def _sample_noisy_labels(rng: np.random.Generator, x0: np.ndarray, slope: float = 1.6,
                         flat_bias: float = 0.5) -> np.ndarray:
    logits = np.column_stack([-slope * x0, np.full_like(x0, flat_bias), slope * x0])
    P = softmax(logits)
    u = rng.random(len(x0))
    return np.where(u < P[:, 0], 0, np.where(u < P[:, 0] + P[:, 1], 1, 2))


def _synthetic_noisy_lgbm(cfg: dict, seed: int = 11, n_tr: int = 10_000,
                          slope: float = 1.6, flat_bias: float = 0.5):
    rng = np.random.default_rng(seed)
    Xtr = rng.normal(size=(n_tr, 6))
    ytr = _sample_noisy_labels(rng, Xtr[:, 0], slope=slope, flat_bias=flat_bias)
    m = make_model("lgbm", cfg)
    m.params["min_data_in_leaf"] = 80
    m.params["num_threads"] = 1
    m.fit(Xtr[:8000], ytr[:8000], Xtr[8000:], ytr[8000:])
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    return m, prior


def test_l1_cannot_mask_concept_invert():
    """When inputs shift AND up/down invert on a realistic noisy stream, KS fires L1 first.
    Under v2, L1 inflates T -> 20 and blinds calibrated surprise permanently.
    Under v4, T > 1.8 anesthesia detection + raw surprise/skill collapse escalates to L2/L3."""
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    m, prior = _synthetic_noisy_lgbm(cfg, seed=21, slope=1.3, flat_bias=0.8)
    rng = np.random.default_rng(22)

    n_pre, n_post = 1200 * RPS, 2400 * RPS
    X_pre = rng.normal(size=(n_pre, 6))
    y_pre = _sample_noisy_labels(rng, X_pre[:, 0], slope=1.3, flat_bias=0.8)

    # Post-shift: covariate shift on cols 1..5 (so KS fires L1 quickly) + inverted labels on col 0
    X_post = rng.normal(size=(n_post, 6))
    X_post[:, 1:] += 1.5
    y_post = _sample_noisy_labels(rng, -X_post[:, 0], slope=1.3, flat_bias=0.8)

    Xs = np.vstack([X_pre, X_post])
    ys = np.r_[y_pre, y_post]

    # Low KS threshold so KS alarms on cols 1..5 first and invokes L1
    thr = np.full(6, 0.25)
    pol_v2 = Policy("triage_v2", "triage")
    pol_v4 = Policy.v4("triage_v4", champ_ref_ks=False)

    log_v2 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.12, cfg, pol_v2)
    log_v4 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.12, cfg, pol_v4,
                      v4_calib={"tau_down": -0.12, "val_skill": 0.12})

    # Verify v4 escalated to L2/L3 and turned low_trust on despite L1 running
    v4_tree_promos = [e for e in log_v4.events if e["kind"] == "promote" and e["level"] >= 2]
    assert len(v4_tree_promos) >= 1, f"v4 failed to escalate past L1: {log_v4.events}"
    assert log_v4.low_trust[n_pre:].mean() > 0.02

    # Late post-shift loss: v4 beats both frozen and v2 decisively
    sl = slice(n_pre + 1200 * RPS, len(ys))
    ll_fr = row_log_loss(ys[sl], m.booster.predict(Xs[sl])).mean()
    ll_v2 = row_log_loss(ys[sl], log_v2.P[sl].astype(np.float64)).mean()
    ll_v4 = row_log_loss(ys[sl], log_v4.P[sl].astype(np.float64)).mean()
    assert ll_v4 < ll_fr - 0.40
    assert ll_v4 < ll_v2 - 0.10


def test_two_sided_surprise_catches_flat_shift_without_ks():
    """Noisy probabilistic LOB regime shifting to lower-entropy 'flat' (H(p) < H(q)),
    with KS disabled and PriorMonitor disabled: v4 two-sided surprise catches the negative
    surprise shift and fixes it via guarded L1+ affine with 0 tree retrains."""
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    m, prior = _synthetic_noisy_lgbm(cfg, seed=31, slope=1.2, flat_bias=1.2)
    rng = np.random.default_rng(32)

    n_pre, n_post = 1200 * RPS, 1800 * RPS
    Xs = rng.normal(size=(n_pre + n_post, 6))
    y_pre = _sample_noisy_labels(rng, Xs[:n_pre, 0], slope=1.2, flat_bias=1.2)
    # Post-shift: flat jumps from ~65% to ~95% (H(p) < H(q) -> surprise drops sharply negative!)
    y_post = _sample_noisy_labels(rng, Xs[n_pre:, 0], slope=1.2, flat_bias=3.5)
    ys = np.r_[y_pre, y_post]

    thr = np.full(6, 0.99)  # KS disabled
    pol_v2 = Policy("triage_v2", "triage")
    pol_v4 = Policy.v4("triage_v4", champ_ref_ks=False, prior_check=False)

    log_v2 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.06, cfg, pol_v2)
    log_v4 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.06, cfg, pol_v4,
                      v4_calib={"tau_down": -0.06, "val_skill": 0.12})

    assert any(e["kind"] == "underconfident" for e in log_v4.events), f"events: {log_v4.events}"
    assert any(e["kind"] == "promote" and e["level"] == 1 for e in log_v4.events)
    assert not any(e["kind"] == "promote" and e["level"] >= 2 for e in log_v4.events)

    sl = slice(n_pre + 600 * RPS, len(ys))
    ll_v2 = row_log_loss(ys[sl], log_v2.P[sl].astype(np.float64)).mean()
    ll_v4 = row_log_loss(ys[sl], log_v4.P[sl].astype(np.float64)).mean()
    assert ll_v4 < ll_v2 - 0.05


def test_fair_shadow_gate_promotes_strong_candidate_and_blocks_collapse():
    """Reproduces the stale-prior rejection bug from crash_2026-12-03:
    old champion trained on 92%-flat calm day, new candidate calibrated to 40%-flat crash."""
    rng = np.random.default_rng(41)
    n = 1200  # 2-minute shadow block
    y = rng.choice(3, size=n, p=[0.30, 0.40, 0.30])
    stale_prior = np.array([0.04, 0.92, 0.04])
    new_prior = np.array([0.30, 0.40, 0.30])

    # Stale champion outputs probabilities near its calm 92%-flat training prior
    champ_p = np.tile([0.04, 0.92, 0.04], (n, 1))
    champ_p[np.arange(n), y] += 0.03
    champ_p /= champ_p.sum(1, keepdims=True)

    # Strong candidate calibrated to the crash regime: much better log loss & balanced recall
    cand_p = np.tile([0.22, 0.32, 0.22], (n, 1))
    cand_p[np.arange(n), y] += 0.24
    cand_p /= cand_p.sum(1, keepdims=True)

    # Legacy gate applies stale_prior to cand_p -> candidate never predicts flat -> falsely rejects!
    ok_old, info_old = gate(champ_p, cand_p, y, stale_prior, margin=0.01, recall_tol=0.05, fair_prior=False)
    assert ok_old is False and info_old["ll_candidate"] < info_old["ll_champion"] - 0.30

    # Fair gate evaluates each model with its own prior -> promotes!
    ok_new, info_new = gate(champ_p, cand_p, y, stale_prior, margin=0.01, recall_tol=0.05,
                            fair_prior=True, cand_prior=new_prior)
    assert ok_new is True and info_new["collapsed"] is False

    # Degenerate candidate collapsing minority classes onto flat -> rejected!
    degen_p = np.tile([0.01, 0.98, 0.01], (n, 1))
    ok_bad, _ = gate(champ_p, degen_p, y, stale_prior, margin=0.01, recall_tol=0.05,
                     fair_prior=True, cand_prior=new_prior)
    assert ok_bad is False


def test_l1_guard_rejects_calm_noise_and_accepts_real_shift():
    rng = np.random.default_rng(51)
    z = rng.normal(size=(4000, 3)) * 1.5
    # Calm: already calibrated (T=1, b=0) -> guard should reject
    p_calm = softmax(z)
    y_calm = np.array([rng.choice(3, p=p) for p in p_calm])
    ok_calm, _, _, _ = guard_l1_fit(z, y_calm, champ_T=1.0, affine=True, margin=0.01)
    assert ok_calm is False

    # Shifted: T=2.5 and strong prior shift -> guard should accept
    true_b = np.array([-0.5, 1.0, -0.5])
    p_shift = softmax(z / 2.5 + true_b[None, :])
    y_shift = np.array([rng.choice(3, p=p) for p in p_shift])
    ok_sh, T_sh, b_sh, _ = guard_l1_fit(z, y_shift, champ_T=1.0, affine=True, margin=0.01)
    assert ok_sh is True
    assert abs(T_sh - 2.5) < 0.35
    assert b_sh[1] > b_sh[0] + 0.8


def test_adwin_rescaling_and_skill_monitor_immune_to_l1():
    sm = SurpriseMonitor(tau=0.05, rescale_bounds=(-0.6, 0.9), two_sided=True, tau_down=-0.05)
    for x in (-100.0, -0.6, 0.0, 0.5, 0.9, 50.0):
        u = sm._to_adwin(x)
        assert 0.0 <= u <= 1.0

    # Algebraically prove L1 self-anesthesia on degraded logits + SkillMonitor immunity
    rng = np.random.default_rng(61)
    z_true = rng.normal(size=(1800, 3)) * 2.0
    p_true = softmax(z_true)
    y = np.array([rng.choice(3, p=p) for p in p_true])
    # Broken/weak logits (mostly noise): fit_temperature pushes T high and forces mean surprise -> 0!
    z_broken = 0.05 * z_true + rng.normal(size=(1800, 3)) * 1.5
    T_opt = fit_temperature(z_broken, y)
    assert T_opt > 3.0
    p_l1 = softmax(z_broken / T_opt)
    cal_surp = float((row_log_loss(y, p_l1) - row_entropy(p_l1)).mean())
    assert abs(cal_surp) < 0.01  # L1 drove calibrated surprise to ~0!

    sk = SkillMonitor(skill_floor=0.02, window_s=60, consecutive=2)
    for s in range(60):
        sl = slice(s * 10, (s + 1) * 10)
        sk.update(float(row_log_loss(y[sl], p_l1[sl]).mean()), np.bincount(y[sl], minlength=3))
    assert sk.skill < 0.02  # SkillMonitor exposes the broken booster!


def test_champion_ref_ks_family_grouping_and_gradual_drift():
    rng = np.random.default_rng(71)
    tr = rng.normal(size=(3600, 20))
    va = rng.normal(size=(1800, 20))
    mon = ChampionRefKSMonitor(20, recent_s=120, min_families=2, consecutive=2, quantile=0.95)
    mon.calibrate(tr, va, step_s=30)

    # Collinear shift ONLY inside the 3 OFI features (cols 7, 8, 9 -> 1 family): must NOT alarm!
    for _ in range(120):
        x = rng.normal(size=20)
        x[7:10] += 3.0
        mon.push(x)
    assert mon.evaluate()[0] is False
    assert mon.evaluate()[0] is False

    # Shift across 2 orthogonal families (OFI cols 7:10 + activity col 19) -> alarms cleanly
    for _ in range(120):
        x = rng.normal(size=20)
        x[7:10] += 3.0
        x[19] += 3.0
        mon.push(x)
    assert mon.evaluate()[0] is False  # persistence = 2
    ok, n_fam, _ = mon.evaluate()
    assert ok is True and n_fam >= 2


def test_online_sgd_welford_updates_causally():
    rng = np.random.default_rng(81)
    Xtr = rng.normal(loc=1.0, scale=2.0, size=(500, 4))
    ytr = rng.integers(0, 3, size=500)
    Xst = rng.normal(loc=4.0, scale=3.0, size=(300, 4))
    yst = rng.integers(0, 3, size=300)

    sgd = OnlineSGDADWIN(4, seed=42, adwin_delta=1e-12).warm_start(Xtr, ytr)
    sgd.simulate_stream(Xst, yst)
    Xall = np.vstack([Xtr, Xst])
    assert sgd.count == len(Xall)
    assert np.allclose(sgd.mean, np.mean(Xall, axis=0), atol=1e-10)
    assert np.allclose(sgd.var, np.var(Xall, axis=0) + 1e-8, atol=1e-10)
