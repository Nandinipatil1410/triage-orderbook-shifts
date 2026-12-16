import lightgbm as lgb
import numpy as np
import yaml

from triage.adapt import Champion
from triage.models import make_model, row_log_loss
from triage.stream import RPS, Policy, simulate


def test_v3_prior_check_and_affine_l1_fix_flat_shift():
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    rng = np.random.default_rng(19)
    n_tr = 6000
    Xtr = rng.normal(size=(n_tr, 6))
    # Balanced-ish training regime (~30% down, 40% flat, 30% up)
    ytr = np.where(Xtr[:, 0] > 0.55, 2, np.where(Xtr[:, 0] < -0.55, 0, 1))
    m = make_model("lgbm", cfg)
    m.params["min_data_in_leaf"] = 50
    m.params["num_threads"] = 1
    m.fit(Xtr[:4800], ytr[:4800], Xtr[4800:], ytr[4800:])
    prior = np.bincount(ytr, minlength=3) / len(ytr)

    # Stream: 20 min pre-shift matching train, then 30 min where 92% are flat
    n_pre, n_post = 1200 * RPS, 1800 * RPS
    Xs = rng.normal(size=(n_pre + n_post, 6))
    y_pre = np.where(Xs[:n_pre, 0] > 0.55, 2, np.where(Xs[:n_pre, 0] < -0.55, 0, 1))
    y_post = np.where(Xs[n_pre:, 0] > 1.75, 2, np.where(Xs[n_pre:, 0] < -1.75, 0, 1))
    ys = np.r_[y_pre, y_post]

    # Very high KS threshold so KS does not fire (isolates PriorMonitor + affine L1)
    thr = np.full(6, 0.99)
    pol_v2 = Policy("triage_v2", "triage")
    pol_v3 = Policy("triage_v3", "triage", affine_l1=True, prior_check=True, ks_escalate=True)
    log_v2 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.08, cfg, pol_v2, prior_tau=0.08)
    log_v3 = simulate(Xs, ys, Champion(m.booster, train_prior=prior), thr, 0.08, cfg, pol_v3, prior_tau=0.08)

    assert any(e["kind"] == "prior_alarm" for e in log_v3.events)
    assert any(e["kind"] == "promote" and e.get("level") == 1 for e in log_v3.events)
    # After L1 affine promotion, v3 beats v2 substantially on the flat-shifted post-shift block
    sl = slice(n_pre + 600 * RPS, len(ys))
    ll_v2 = row_log_loss(ys[sl], log_v2.P[sl].astype(np.float64)).mean()
    ll_v3 = row_log_loss(ys[sl], log_v3.P[sl].astype(np.float64)).mean()
    assert ll_v3 < ll_v2 - 0.05
