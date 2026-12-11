import numpy as np
from scipy.stats import ks_2samp

from triage.adapt import fit_affine_l1, fit_temperature, softmax
from triage.checks import KSMonitor, PriorMonitor, SurpriseMonitor, ks_stat
from triage.models import row_entropy, row_log_loss


def test_ks_stat_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=500), rng.normal(0.3, 1.2, size=300)
    assert abs(ks_stat(a, b) - ks_2samp(a, b).statistic) < 1e-12


def test_ks_monitor_alarms_on_shift_not_on_noise():
    rng = np.random.default_rng(1)
    mon = KSMonitor(5, ref_s=100, recent_s=50, min_features=3, consecutive=2)
    mon.calibrate(rng.normal(size=(3000, 5)), step_s=10)
    for _ in range(150):
        mon.push(rng.normal(size=5))
    assert not any(mon.evaluate()[0] for _ in range(3))
    for _ in range(50):
        mon.push(rng.normal(2.0, 1.0, size=5))  # all features shift
    assert mon.evaluate()[0] is False  # first shifted evaluation: persistence rule waits
    assert mon.evaluate()[0] is True


def test_surprise_is_zero_on_average_for_a_calibrated_model():
    rng = np.random.default_rng(2)
    P = softmax(rng.normal(size=(200_000, 3)))
    y = np.array([rng.choice(3, p=p) for p in P[:20_000]])
    s = row_log_loss(y, P[:20_000]) - row_entropy(P[:20_000])
    assert abs(s.mean()) < 0.02


def test_surprise_monitor_flags_only_upward_sustained_change():
    rng = np.random.default_rng(3)
    sm = SurpriseMonitor(tau=0.05, window_s=60)
    for _ in range(600):
        sm.update(rng.normal(0.0, 0.05))
    assert not sm.model_wrong()
    for _ in range(300):
        sm.update(rng.normal(0.2, 0.05))
    assert sm.model_wrong()
    sm.reset_after_fix()
    for _ in range(120):
        sm.update(rng.normal(0.0, 0.05))
    assert not sm.model_wrong()


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(20_000, 3)) * 2
    y = np.array([rng.choice(3, p=p) for p in softmax(z / 2.0)])  # true T = 2
    assert abs(fit_temperature(z, y) - 2.0) < 0.15


def test_affine_l1_recovers_prior_shift():
    rng = np.random.default_rng(6)
    z = rng.normal(size=(20_000, 3))
    true_b = np.array([-0.6, 1.2, -0.6])
    p_true = softmax(z / 1.5 + true_b[None, :])
    y = np.array([rng.choice(3, p=p) for p in p_true])
    T, b = fit_affine_l1(z, y)
    assert abs(T - 1.5) < 0.15
    assert np.allclose(b, true_b - true_b.mean(), atol=0.12)


def test_surprise_monitor_estimates_change_point():
    rng = np.random.default_rng(5)
    sm = SurpriseMonitor(tau=0.05, window_s=60)
    for _ in range(900):
        sm.update(rng.normal(0.0, 0.05))
    assert sm.change_t is None
    for _ in range(300):
        sm.update(rng.normal(0.2, 0.05))
    assert sm.model_wrong()
    assert abs(sm.change_t - 900) <= 60  # change began at second 900


def test_prior_monitor_catches_flat_shift():
    pm = PriorMonitor(threshold=0.08, window_s=60, consecutive=2)
    p_pred = np.array([0.2, 0.6, 0.2])
    for _ in range(60):
        pm.update(p_pred, np.array([0.2, 0.6, 0.2]))
    assert pm.evaluate()[0] is False
    # Shift to 90% flat (TV = 0.30 > 0.08)
    for _ in range(60):
        pm.update(p_pred, np.array([0.05, 0.90, 0.05]))
    assert pm.evaluate()[0] is False  # persistence = 2
    ok, tv = pm.evaluate()
    assert ok is True and tv > 0.25
