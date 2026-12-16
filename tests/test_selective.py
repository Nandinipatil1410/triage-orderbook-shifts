import numpy as np

from triage.experiments.selective import risk_coverage_curve, selective_metrics


def test_risk_coverage_monotonic_for_calibrated_entropy():
    rng = np.random.default_rng(11)
    # Mix confident correct rows and uncertain noisy rows
    n = 4000
    P_conf = np.tile([0.02, 0.96, 0.02], (n // 2, 1))
    y_conf = np.ones(n // 2, dtype=int)
    P_noisy = np.tile([0.33, 0.34, 0.33], (n // 2, 1))
    y_noisy = rng.integers(0, 3, size=n // 2)
    P = np.vstack([P_conf, P_noisy])
    y = np.r_[y_conf, y_noisy]
    ent = -(P * np.log(P)).sum(1)
    prior = np.array([0.2, 0.6, 0.2])

    pts, aurc = risk_coverage_curve(y, P, prior, ent)
    ll_100 = next(p["log_loss"] for p in pts if p["target_cov"] == 1.0)
    ll_50 = next(p["log_loss"] for p in pts if p["target_cov"] == 0.5)
    assert ll_50 < ll_100 * 0.25
    assert aurc < ll_100

    m = selective_metrics(y, P, prior, np.ones(n, bool))
    assert abs(m["coverage"] - 1.0) < 1e-9
