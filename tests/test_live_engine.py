"""The live demo must show the evaluated system. These tests compare the live engine with the
offline pipeline that produced the results, message for message."""
from __future__ import annotations

import gzip
import io
import json
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from triage.book import OrderBook
from triage.live_engine import UNKNOWN, WARMUP_TICKS, LiveGrid, LiveSession, RawSource, recorded
from triage.preflight import same_events
from triage.stream import H, RPS, Policy, simulate

T0 = 1_700_000_000_000


# ------------------------------------------------------------------ a made-up recording
def make_recording(seconds: int, seed: int = 0, silent: tuple[int, int] | None = None) -> list[tuple[str, dict]]:
    """Depth and trade messages with uneven timing: sometimes three updates inside one 100 ms tick,
    sometimes none for several ticks. `silent` = (from_s, to_s) without any depth message."""
    R = random.Random(seed)
    px = lambda i: f"{i / 10:.1f}"  # noqa: E731
    mid, t, u, trade_id = 900_000, T0, 100, 0
    live = {"b": set(range(mid - 60, mid)), "a": set(range(mid + 1, mid + 61))}
    out: list[tuple[str, dict]] = [("snap", dict(lastUpdateId=u, bids=[[px(i), "1"] for i in live["b"]],
                                                 asks=[[px(i), "1"] for i in live["a"]]))]
    while t < T0 + seconds * 1000:
        t += R.choice([7, 31, 60, 100, 100, 100, 104, 130, 250, 420])
        if silent and silent[0] * 1000 <= t - T0 < silent[1] * 1000:
            continue
        new = mid + R.choice([0, 0, 0, 1, -1, 2, -2, 5, -5])
        b = {i: 0.0 for i in live["b"] if i >= new} | {new - i: R.randint(1, 900) / 100 for i in range(1, 30)}
        a = {i: 0.0 for i in live["a"] if i <= new} | {new + i: R.randint(1, 900) / 100 for i in range(1, 30)}
        for side, chg in (("b", b), ("a", a)):
            live[side] = (live[side] | set(chg)) - {i for i, q in chg.items() if q == 0}
        mid = new
        for _ in range(R.choice([0, 1, 3])):               # these trades arrive before their tick closes
            trade_id += 1
            out.append(("trade", dict(a=trade_id, T=t - R.randint(0, 5), q=f"{R.randint(1, 50) / 10}",
                                      p=px(new), m=R.random() < 0.5)))
        out.append(("depth", dict(T=t, U=u, u=u + 1, pu=u, b=[[px(i), str(q)] for i, q in b.items()],
                                  a=[[px(i), str(q)] for i, q in a.items()])))
        u += 1
    # in exchange-time order, so every trade is in time for its own tick
    return out[:1] + sorted(out[1:], key=lambda r: (r[1]["T"], r[0] == "depth"))


class Bank:
    """Stands in for the forecasters when only the features and labels are under test."""

    def predict_one(self, x):
        return np.full((1, 3), 1 / 3)


def run_session(records, **kw) -> LiveSession:
    ses = LiveSession(RawSource(iter(records)), 0.5, max_seconds=600, **kw)
    s = 0
    while ses.begin_second(s, Bank(), None):
        s += 1
    return ses


# ------------------------------------------------------------------ same numbers as the offline pipeline
def test_live_features_and_labels_equal_the_batch_pipeline(tmp_path):
    pytest.importorskip("pandas")
    from triage.features import FEATURES, add_labels, compute_features
    from triage.replay import replay_session

    recs = make_recording(seconds=400, seed=3)
    part = tmp_path / "20261215T000000Z_p0000.jsonl.gz"
    with gzip.open(part, "wb") as fh:
        for i, (c, d) in enumerate(recs):
            fh.write(f'{{"t":{(T0 + i) * 1_000_000},"c":"{c}","d":{json.dumps(d, separators=(",", ":"))}}}\n'.encode())

    grid, stats = replay_session([part])
    batch = add_labels(compute_features(grid), horizon=H, label_k=0.5)
    ses = run_session(recorded([part]))
    n = ses.rows
    assert n > 800 and stats["trades"] > 3000
    b = batch.set_index("ts").loc[ses.ts[:n]]
    assert (np.diff(ses.ts[:n]) == 100).all()
    np.testing.assert_allclose(ses.X[:n], b[FEATURES].to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ses.mid[:n], b["mid"].to_numpy(), rtol=1e-12)
    np.testing.assert_array_equal(ses.y[:n - H], b["y"].to_numpy()[:n - H].astype(int))
    assert (ses.y[n - H:n] == UNKNOWN).all()          # outcomes that have not happened yet
    assert len(set(ses.y[:n - H])) == 3


def test_one_tick_per_100ms_however_messages_arrive():
    """The old demo made one row per message, so its windows kept resetting. Rows must be 100 ms apart."""
    recs = make_recording(seconds=60, seed=1)
    ts = [t[0] for t in LiveGrid().ticks(iter(recs))]
    n_depth = sum(c == "depth" for c, _ in recs)
    assert n_depth != len(ts) and len({-(-d["T"] // 100) for c, d in recs if c == "depth"}) < n_depth
    assert (np.diff(ts) == 100).all()


def test_tick_holds_the_book_after_every_update_up_to_its_time():
    recs = make_recording(seconds=60, seed=2)
    ticks = {t[0]: t for t in LiveGrid().ticks(iter(recs))}
    full, i = OrderBook(hot_bps=None, prune_bps=None), 1
    full.load_snapshot(recs[0][1])
    depth = [d for c, d in recs if c == "depth"]
    i = 0
    for ts, tick in sorted(ticks.items()):
        while i < len(depth) and depth[i]["T"] <= ts:
            full.apply(depth[i])
            i += 1
        assert tick[1:5] == tuple(full.top_split(10))
        own = [d for c, d in recs if c == "trade" and ts - 100 < d["T"] <= ts]
        assert tick[5] == pytest.approx(sum(float(d["q"]) for d in own if not d["m"]))
        assert tick[6] == pytest.approx(sum(float(d["q"]) for d in own if d["m"]))


def test_late_trade_goes_to_the_next_tick_and_old_ones_are_dropped():
    recs = make_recording(seconds=5, seed=4)
    recs = [r for r in recs if r[0] != "trade"]
    cut = len(recs) // 2
    now = recs[cut - 1][1]["T"]
    late = ("trade", dict(T=now - 400, q="2", p="1", m=False))
    ancient = ("trade", dict(T=now - 4000, q="50", p="1", m=False))
    g = LiveGrid()
    buys = [t[5] for t in g.ticks(iter(recs[:cut] + [late, ancient] + recs[cut:]))]
    assert sum(buys) == 2.0
    assert (g.n["late_trades"], g.n["dropped_trades"]) == (1, 1)


def test_stream_gap_ends_the_session_and_the_windows_refill():
    recs = make_recording(seconds=700, seed=5, silent=(320, 330))
    src = RawSource(iter(recs))
    first = LiveSession(src, 0.5, max_seconds=600)
    s = 0
    while first.begin_second(s, Bank(), None):
        s += 1
    assert first.ended == "gap" and first.rows > 0
    second = LiveSession(src, 0.5, max_seconds=600)
    s = 0
    while second.begin_second(s, Bank(), None):
        s += 1
    assert second.ended == "end" and second.rows > 0
    assert second.ts[0] - first.ts[first.rows - 1] > WARMUP_TICKS * 100     # 5 full minutes again
    assert second.warm_ticks >= WARMUP_TICKS - 1


# ------------------------------------------------------------------ the simulator run live
class Arriving:
    """Feeds rows to `simulate` one second at a time; later labels hold an impossible class."""

    def __init__(self, X, y):
        self.full_X, self.full_y = X, y
        self.X, self.y = np.full_like(X, np.nan), np.full(len(y), UNKNOWN)
        self.P = np.zeros((len(y), 3))

    def begin_second(self, s, bank, champ):
        a, b = s * RPS, (s + 1) * RPS
        if b > len(self.full_y):
            return False
        self.X[a:b] = self.full_X[a:b]
        self.y[:max(b - H, 0)] = self.full_y[:max(b - H, 0)]
        for r in range(a, b):
            self.P[r] = bank.predict_one(self.X[r:r + 1])[0]
        return True

    def end_second(self, s, log, bank, champ):
        pass


def test_simulate_gives_the_same_run_on_a_stream_that_is_still_arriving():
    from tests.test_v4_batch1 import _sample_noisy_labels, _synthetic_noisy_lgbm
    from triage.adapt import Champion
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    m, prior = _synthetic_noisy_lgbm(cfg, seed=21, slope=1.3, flat_bias=0.8)
    stressed, _ = _synthetic_noisy_lgbm(cfg, seed=5, slope=0.6, flat_bias=0.0)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1500 * RPS, 6))
    X[700 * RPS:, 1:] += 1.5
    sign = np.where(np.arange(len(X)) < 700 * RPS, 1.0, -1.0)          # then up and down swap
    y = _sample_noisy_labels(rng, sign * X[:, 0], slope=1.3, flat_bias=0.8)
    thr, tau = np.full(6, 0.15), 1.0

    def run(X_, y_, hooks=None):
        return simulate(X_, y_, Champion(m.booster, train_prior=prior), thr, tau, cfg, Policy.v4_hedge(),
                        stressed_head=Champion(stressed.booster, train_prior=prior), hooks=hooks)
    offline, hooks = run(X, y), Arriving(X, y)
    live = run(hooks.X, hooks.y, hooks)
    assert any(e["kind"] == "fix_started" for e in offline.events)
    assert json.dumps(live.events, default=str) == json.dumps(offline.events, default=str)
    np.testing.assert_allclose(live.P, offline.P, atol=1e-7)
    np.testing.assert_allclose(hooks.P, offline.P, atol=1e-6)           # the per-tick hot path


# ------------------------------------------------------------------ order book
@pytest.mark.parametrize("hot,prune,max_jump", [(5.0, 200.0, 900), (5.0, 200.0, 13_500), (5.0, None, 13_500)])
def test_fast_book_equals_full_book_through_price_jumps(hot, prune, max_jump):
    R = random.Random(max_jump)
    px = lambda i: f"{i / 10:.1f}"  # noqa: E731
    mid = 900_000
    snap = dict(lastUpdateId=10, bids=[[px(mid - 1 - 2 * i), "1"] for i in range(1500)],
                asks=[[px(mid + 1 + 2 * i), "1"] for i in range(1500)])
    fast, full = OrderBook(hot, prune), OrderBook(None, None)
    fast.load_snapshot(snap), full.load_snapshot(snap)
    u, live = 10, {"b": {float(p) for p, _ in snap["bids"]}, "a": {float(p) for p, _ in snap["asks"]}}
    for _ in range(400):
        new = mid + (R.randint(-max_jump, max_jump) if R.random() < 0.05 else R.randint(-40, 40))
        b = [[f"{p:.1f}", "0"] for p in live["b"] if p >= new / 10]
        a = [[f"{p:.1f}", "0"] for p in live["a"] if p <= new / 10]
        for _ in range(40):
            b.append([px(new - 1 - int(R.expovariate(1 / 150))), R.choice(["0", "1", "2.5"])])
            a.append([px(new + 1 + int(R.expovariate(1 / 150))), R.choice(["0", "1", "2.5"])])
        b += [[px(new - i), "1"] for i in range(1, 25)]
        a += [[px(new + i), "1"] for i in range(1, 25)]
        for side, lv in (("b", b), ("a", a)):
            for p, q in lv:
                (live[side].discard if q == "0" else live[side].add)(float(p))
        ev = dict(U=u, u=u + 1, pu=u, b=b, a=a)
        u, mid = u + 1, new
        fast.apply(ev), full.apply(ev)
        assert fast.top(10) == full.top(10)


# ------------------------------------------------------------------ what the audience sees
def test_preflight_notices_any_changed_decision():
    saved = [dict(second=5, kind="reject", ll_candidate=0.955), dict(second=9, kind="promote", level=3)]
    assert same_events([dict(saved[0], recall_champion=[0.6, 0, 0.5])], saved)
    assert not same_events([dict(saved[0], ll_candidate=0.956)], saved)
    assert not same_events([saved[0], dict(saved[1], level=2)], saved)
    assert not same_events(saved + saved, saved)


@pytest.mark.skipif(not Path("data/demo/story_cpi.npz").exists(), reason="needs python -m triage.demo_assets")
def test_cpi_story_shows_the_gate_refusing_a_better_scoring_model():
    from triage.demo_assets import EVENT_LOGS, STORIES
    from triage.live_demo import run_story
    out = io.StringIO()
    ev = run_story("cpi", speed=0, minutes=7, out=out)["events"]
    saved = json.loads((EVENT_LOGS / STORIES["cpi"].saved_run / "triage_v4_combined_events.json")
                       .read_text("utf-8"))["events"]
    text = out.getvalue()
    assert same_events(ev, saved)
    assert "US CPI RELEASE" in text
    assert "REFUSED. Log loss 1.023 -> 0.955 (6.6% better), but it catches 0% of down moves (old model 62%)." in text
    assert text.isascii()


QUIET_NIGHT = Path("data/raw/BTCUSDT/2026-12-08/20261208T170501Z_p0005.jsonl.gz")


@pytest.mark.skipif(not QUIET_NIGHT.exists(), reason="needs our own recording")
def test_raw_recording_runs_through_the_whole_loop():
    from triage.demo_assets import load_config, load_setup, utc_ms
    cfg, setup = load_config(), load_setup("2026-12-01")
    src = RawSource(recorded([QUIET_NIGHT], utc_ms("2026-12-08 21:59:55"), utc_ms("2026-12-08 22:07:00")))
    ses = LiveSession(src, cfg["labels"]["k"], max_seconds=600)
    log = simulate(ses.X, ses.y, setup.champion(), setup.thr, setup.tau, cfg, Policy.v4_hedge(),
                   v4_calib=setup.v4_calib, stressed_head=setup.stressed(), hooks=ses)
    n = ses.seconds * RPS
    assert n > 900 and np.isfinite(ses.X[:n]).all()             # no empty features, unlike the old demo
    np.testing.assert_allclose(ses.P_live[:n], log.P[:n], atol=1e-6)
    share = np.bincount(ses.y[:n - H], minlength=3) / (n - H)
    assert share[1] < 0.95                                      # labels are not all "flat"
