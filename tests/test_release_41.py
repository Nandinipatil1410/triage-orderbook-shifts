"""Regression tests for the 4.1 live path. No market connections or holdout scoring."""
import asyncio
import io
import queue
import time
from types import SimpleNamespace

import numpy as np
import pytest

from triage import adapt, recorder
from triage.adapt import Champion, fit_affine_l1, gate, softmax
from triage.adwin import ADWIN
from triage.book import GAP, OK, OrderBook
from triage.checks import ChampionRefKSMonitor, SurpriseMonitor
from triage.demo_assets import load_config
from triage.execution import Ledger, queue_ahead
from triage.experts import FixedShareBank
from triage.live_engine import LiveGrid
from triage.live_feed import FeedError, LiveFeed, _Feed, _QueueWriter
from triage.stream import Policy, refresh_ks, simulate
from triage.stream_features import StreamingFeatures

SNAP = dict(lastUpdateId=10, bids=[[99, 2], [98, 3]], asks=[[101, 2]])
FIRST = dict(U=10, u=11, pu=9, b=[[98, 0]], a=[])


@pytest.mark.parametrize("hot", [None, 5.0])
@pytest.mark.parametrize("bad", ["nan", "inf", -1, "invalid", None, True])
def test_bad_levels_are_atomic_and_recover(hot, bad):
    book = OrderBook(hot_bps=hot)
    book.load_snapshot(SNAP)
    assert book.apply({**FIRST, "a": [[101, bad]]}) == GAP
    assert not book.synced and book.bids[98] == 3
    book.load_snapshot({**SNAP, "bids": [[bad, 1]]})
    assert not book.synced
    book.load_snapshot(SNAP)
    assert book.apply(FIRST) == OK
    assert 98 not in book.bids and book.synced


def test_bad_trade_and_depth_are_not_features():
    grid = LiveGrid()
    list(grid.ticks([("snap", SNAP), ("trade", dict(T=100, q="NaN", m=False)),
                     ("depth", "{"), ("trade", dict(T=100, q="2", m=True))]))
    assert grid.n["gaps"] == grid.n["dropped_trades"] == 1
    assert grid.trades[1] == [0., 2.]
    sf = StreamingFeatures()
    for bad in [0, np.nan, np.inf, -1]:
        with pytest.raises(ValueError):
            sf.update(100, [99]*10, [1]*10, [101]*10, [bad]*10, 0, 0)
        assert sf.last_ts is None
    sf.update(100, [99]*10, [1]*10, [101]*10, [2]*10, 0, 0)
    assert sf.last_ts == 100


def test_finite_guard_before_mutation():
    bank = FixedShareBank(Champion(None, train_prior=np.ones(3)/3))
    heads = {name: np.ones((2, 3))/3 for name in bank.active_names}
    before, prior = bank.weights.copy(), bank.defensive.ewma.copy()
    heads["calm"][1, 0] = np.nan
    with pytest.raises(ValueError):
        bank.update(np.array([0, 2]), heads)
    heads["calm"][1, 0] = 1/3
    with pytest.raises(ValueError):
        bank.update(np.array([0, -1]), heads)
    np.testing.assert_array_equal(bank.weights, before)
    np.testing.assert_array_equal(bank.defensive.ewma, prior)
    for _ in range(600):
        bank.update(np.array([0, 2]), heads)
    assert np.isfinite(bank.weights).all()
    for detector in [ADWIN(), SurpriseMonitor(0.5)]:
        with pytest.raises(ValueError):
            detector.update(np.nan)
        detector.update(0.1)


def test_shadow_refuses_missing_directions_but_replay_keeps_v4_rule():
    y = np.ones(1200, int)
    a, b = np.tile([.2, .6, .2], (1200, 1)), np.tile([.05, .9, .05], (1200, 1))
    args = (a, b, y, np.ones(3)/3, .01, .05)
    assert gate(*args, fair_prior=True, require_directions=False)[0]
    passed, info = gate(*args, fair_prior=True)
    assert not passed and info["class_counts"] == [0, 1200, 0]
    assert info["reason"] == "insufficient_directional_support"
    y[:14], y[-15:] = 0, 2
    assert gate(*args, fair_prior=True)[1]["reason"] == "insufficient_directional_support"
    y[14] = 0
    assert gate(*args, fair_prior=True)[0]


def test_inverted_logits_optimize_bias_on_temperature_boundary():
    z = np.tile([[3., 0., -3.], [-3., 0., 3.], [1., 0., -1.]], (400, 1))
    y = np.tile([2, 0, 1], 400)
    y[:600] = 1
    t, b = fit_affine_l1(z, y)
    assert t == pytest.approx(20)
    assert softmax(z/t + b)[:, 1].mean() == pytest.approx((y == 1).mean(), abs=.002)


def test_l3_training_ends_one_horizon_before_validation(monkeypatch):
    seen = {}
    class Model:
        params = dict(min_data_in_leaf=100)
        booster = None

        def fit(self, x, y, xv, yv):
            seen["edges"] = x[-1], xv[0]
    monkeypatch.setattr(adapt, "make_model", lambda *_: Model())
    adapt.l3_retrain(Champion(None), np.arange(1000), np.arange(1000) % 3, load_config())
    assert seen["edges"] == (789, 800)


def test_reference_and_thresholds_stay_paired():
    ks = ChampionRefKSMonitor(2, recent_s=10, quantile=.95)
    x = np.arange(200.).reshape(-1, 2)
    ks.calibrate(x[:50], x[50:])
    old = ks.ref_sorted, ks.feat_scales, ks.family_thresholds
    assert refresh_ks(ks, x[:40]).startswith("previous")
    assert all(a is b for a, b in zip(old, (ks.ref_sorted, ks.feat_scales, ks.family_thresholds)))
    assert refresh_ks(ks, x).startswith("reference")
    assert ks.ref_sorted[0][-1] == x[78, 0] and ks.calib_windows == 1
    assert ks.feat_scales is not old[1] and ks.family_thresholds is not old[2]


def test_live_does_not_consult_disk_quota(monkeypatch):
    async def check():
        cfg = dict(load_config()["recorder"], status_every_seconds=0, flush_seconds=1000)
        feed = _Feed(cfg, queue.Queue())
        calls = []

        async def stop_after_iteration(_):
            feed.stop.set()

        monkeypatch.setattr(recorder.shutil, "disk_usage", lambda _: calls.append(1))
        monkeypatch.setattr(recorder.asyncio, "sleep", stop_after_iteration)
        await feed.housekeeping()
        assert not calls and recorder.Recorder.writes_to_disk
    asyncio.run(check())


def test_reconnect_spam_and_old_queue_do_not_keep_stream_alive():
    feed = LiveFeed({})
    feed._thread = SimpleNamespace(is_alive=lambda: True)
    feed._feed = SimpleNamespace(valid_depth_at=time.monotonic() - 5)
    feed.q.put((time.monotonic(), "meta", "{}"))
    with pytest.raises(FeedError, match="synchronized depth"):
        next(feed.records(1))
    feed._feed.valid_depth_at = time.monotonic()
    feed.q.get_nowait()
    feed.q.put((time.monotonic() - 4, "depth", "{}"))
    with pytest.raises(FeedError, match="queued data"):
        next(feed.records(1))
    feed._thread = SimpleNamespace(is_alive=lambda: False)
    with pytest.raises(FeedError, match="thread stopped"):
        next(feed.records(1))


def test_overflow_stops_without_blocking():
    stop = asyncio.Event()
    writer = _QueueWriter(queue.Queue(maxsize=1), stop)
    writer.meta("first")
    writer.meta("second")
    assert stop.is_set() and writer.overflow


def test_partial_fill_cancel_and_unknown_depth():
    ledger = Ledger(size=1., cap=1)
    order, buy = ledger.execute([100., .2, 0.], 1, [(100., .5)], 101., 100.5)
    assert buy == pytest.approx(.3)
    assert order[2] == pytest.approx(.3)
    # Cancel the balance. A new quote has only 0.7 capacity.
    _, buy = ledger.execute([99., 0., 0.], 1, [(98., 5.)], 101., 100.)
    assert buy == pytest.approx(.7)
    assert ledger.cash == pytest.approx(-99.3)
    assert ledger.inventory == pytest.approx(1.)
    order, sell = ledger.execute([101., queue_ahead(None, True), 0.], -1, [(101., 5.)], 100., 100.5)
    assert sell == 0
    _, sell = ledger.execute(order, -1, [(102., 1.)], 100., 100.5)
    assert sell == -1 and ledger.inventory == pytest.approx(0.)
    assert ledger.cash == pytest.approx(1.7)
    assert ledger.notional == pytest.approx(200.3)


def test_hardened_path_ignores_immature_labels():
    class Booster:
        def predict(self, x, **kwargs):
            return np.zeros((len(x), 3))

    x = np.ones((100, 20))
    y = np.arange(100) % 3
    def run():
        return simulate(x, y, Champion(Booster(), train_prior=np.ones(3)/3),
                        np.ones(20), .5, load_config(), Policy.hardened())
    a = run()
    y[-10:] = -1
    b = run()
    np.testing.assert_array_equal(a.P, b.P)
    y[-11] = -1
    with pytest.raises(ValueError, match="matured"):
        run()


def test_startup_interrupt_cleans_up(monkeypatch):
    from triage import live_demo

    stopped = []
    monkeypatch.setattr(LiveFeed, "start", lambda self: self)
    monkeypatch.setattr(LiveFeed, "stop", lambda self: stopped.append(True))

    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(LiveFeed, "wait_until_synced", interrupt)
    with pytest.raises(KeyboardInterrupt):
        live_demo.run_live("2026-12-01", out=io.StringIO())
    assert stopped == [True]


def test_memory_feed_can_be_cancelled_during_setup(monkeypatch):
    async def wait_for_stop(self):
        await self.stop.wait()

    monkeypatch.setattr(_Feed, "run", wait_for_stop)
    feed = LiveFeed(load_config()["recorder"]).start()
    feed.stop()
    assert not feed._thread.is_alive()


def test_recording_keeps_low_disk_protection(monkeypatch):
    async def check():
        cfg = dict(load_config()["recorder"], status_every_seconds=0, flush_seconds=1000)
        disk = recorder.Recorder(cfg)
        events = []
        disk.write_status = lambda now: None
        disk.writer = SimpleNamespace(meta=lambda event, **kw: events.append(event))

        async def fast_sleep(_):
            # Terminate this fixture even if the guard is accidentally removed.
            if events:
                raise AssertionError("expected the recorder to stop")
            events.append("check")

        monkeypatch.setattr(recorder.asyncio, "sleep", fast_sleep)
        monkeypatch.setattr(recorder.shutil, "disk_usage", lambda _: SimpleNamespace(free=1_800_000_000))
        await disk.housekeeping()
        assert disk.stop.is_set() and "stop_low_disk" in events
    asyncio.run(check())


def test_feed_error_is_not_a_silent_replay(monkeypatch, capsys):
    from triage import live_demo

    def failed(*args):
        raise FeedError("no synchronized depth")

    monkeypatch.setattr(live_demo, "run_live", failed)
    monkeypatch.setattr(live_demo, "fomc", lambda *a, **kw: pytest.fail("unexpected replay"))
    assert live_demo.main(["--live"]) == 1
    assert "no synchronized depth" in capsys.readouterr().out
