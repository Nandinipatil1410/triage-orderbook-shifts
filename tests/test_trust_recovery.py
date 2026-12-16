"""Temperature-only recovery, with delayed outcomes and independent alarm vetoes."""
import numpy as np
import pytest

from triage.adapt import Champion
from triage.checks import TrustRecovery
from triage.demo_assets import load_config
from triage.stream import Policy, RPS, simulate


def good(recovery, **overrides):
    args = dict(high_temperature=True, blocked=False, defensive_weight=.29, skill=.01)
    return recovery.update(**{**args, **overrides})


@pytest.mark.parametrize("failure", [
    dict(skill=0.), dict(skill=-.01), dict(skill=np.nan), dict(skill=np.inf),
    dict(blocked=True), dict(defensive_weight=.4), dict(defensive_weight=np.nan),
    dict(high_temperature=False),
])
def test_fault_revokes_recovery_and_restarts_counter(failure):
    recovery = TrustRecovery(120, .30, .40)
    for _ in range(119):
        assert not good(recovery)
    assert good(recovery)
    assert good(recovery, defensive_weight=.35)
    assert not good(recovery, **failure)
    assert recovery.clear_s == 0
    assert not good(recovery)


def test_near_threshold_oscillation_cannot_unlock_recovery():
    recovery = TrustRecovery(120, .30, .40)
    for weight in [.29, .30] * 180:
        assert not good(recovery, defensive_weight=weight)
    assert recovery.clear_s == 0
    for _ in range(120):
        good(recovery)
    assert recovery.recovered
    recovery.reset()  # a newly promoted model needs its own evidence
    assert not good(recovery)


@pytest.mark.parametrize("duration,resume", [(0, .3), (120, .4), (120, -.1)])
def test_invalid_recovery_configuration(duration, resume):
    with pytest.raises(ValueError):
        TrustRecovery(duration, resume, .4)


class ConfidentBooster:
    def predict(self, x, **kwargs):
        return x[:, :3]


def run_fixture(y, recovery=True):
    x = np.zeros((len(y), 20))
    x[np.arange(len(y)), np.arange(len(y)) % 3] = 8.
    model = Champion(ConfidentBooster(), T=2.)
    policy = Policy.hardened(kind="frozen", recover_trust=recovery)
    return simulate(x, y, model, np.ones(20), .5, load_config(), policy)


def test_stable_forecaster_can_recover_despite_high_temperature():
    y = np.arange(360 * RPS) % 3
    old = run_fixture(y, False)
    new = run_fixture(y)
    assert old.low_trust.all()
    assert np.all(new.sec["temperature"] == 2.)
    # At second 181 the previous 180 matured blocks are available at prediction time.
    assert np.isnan(new.sec["trust_skill"][:181]).all()
    assert new.sec["trust_clear_s"][181] == 1
    assert new.low_trust[:300*RPS].all()
    assert not new.low_trust[300*RPS:].any()
    np.testing.assert_array_equal(old.P, new.P)
    np.testing.assert_array_equal(old.version_idx, new.version_idx)
    assert old.events == new.events
    assert not Policy.v4_hedge().recover_trust


def test_unseen_outcomes_cannot_influence_recovery_and_new_failure_rearms():
    y = np.arange(400 * RPS) % 3
    good_log = run_fixture(y)
    y[310*RPS:] = (y[310*RPS:] + 1) % 3
    bad_log = run_fixture(y)
    # Second 310's outcomes are processed after second 311's forecast.
    np.testing.assert_array_equal(good_log.low_trust[:312*RPS], bad_log.low_trust[:312*RPS])
    assert not bad_log.low_trust[310*RPS]
    assert bad_log.low_trust[-1]
    assert not good_log.low_trust[-1]


def test_flat_only_stream_cannot_authorize_recovery():
    assert run_fixture(np.ones(360*RPS, int)).low_trust.all()
