"""Our plain-Python ADWIN (triage/adwin.py) against river 0.27.0's own documented results.
(River's compiled ADWIN was blocked by Windows Smart App Control in Dec 2026; re-running the
Bybit CPI and the four injected tests with our copy reproduced every saved number exactly.)"""
import random

from triage.adwin import ADWIN, _AdaptiveWindowing


def test_river_docstring_example():
    # river.drift.ADWIN docstring: "Change detected at index 1023, input value: 4"
    rng = random.Random(12345)
    data = rng.choices([0, 1], k=1000) + rng.choices(range(4, 8), k=1000)
    a = ADWIN()
    hits = []
    for i, v in enumerate(data):
        a.update(v)
        if a.drift_detected:
            hits.append((i, v))
    assert hits[0] == (1023, 4)


def test_river_rust_unit_tests():
    aw = _AdaptiveWindowing(0.002, 32, 5, 5, 10)
    assert not aw.update(1.0) and aw.width == 1.0 and aw.total == 1.0 and aw.variance == 0.0
    aw = _AdaptiveWindowing(0.002, 32, 5, 5, 10)
    for i in range(1, 101):
        aw.update(1.0)
        assert aw.width == i
    aw = _AdaptiveWindowing(0.002, 32, 5, 5, 10)
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        aw.update(v)
    assert aw.total == 15.0 and aw.width == 5.0 and abs(aw.variance - 10.0) < 1e-9
    aw = _AdaptiveWindowing(0.002, 32, 5, 5, 10)
    assert not any(aw.update(1.0) for _ in range(5000)) and aw.n_detections == 0
    aw = _AdaptiveWindowing(0.01, 32, 5, 5, 10)
    for _ in range(200):
        aw.update(0.0)
    assert any(aw.update(100.0) for _ in range(200))


def test_resets_after_a_detection_like_river():
    a = ADWIN(delta=0.002, clock=4)
    for _ in range(300):
        a.update(0.0)
    while not a.drift_detected:
        a.update(5.0)
    a.update(5.0)  # river starts a fresh window on the update after a detection
    assert a.width == 1.0 and a.estimation == 5.0
