"""Preflight can exercise a real replay or verify the network independently."""
import asyncio
import io
import queue
import socket
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from triage import live_demo, preflight, recorder
from triage.demo_assets import load_config
from triage.live_feed import FeedError, LiveFeed, _QueueWriter


@pytest.mark.parametrize("receipt", [{}, {"events": []}, {"events": [{"second": 1}], "stream_seconds": 2}])
def test_missing_or_partial_replay_is_an_explicit_failure(monkeypatch, receipt):
    monkeypatch.setattr(live_demo, "run_story", lambda *a, **kw: receipt)
    report = preflight.Report(io.StringIO())
    preflight.check_decisions(report)
    assert "replay incomplete" in report.fails[0]


def test_interrupted_silent_replay_does_not_return_partial_log(monkeypatch):
    monkeypatch.setattr(live_demo, "quiet_gc", lambda: None)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(live_demo, "simulate", interrupted)
    session = SimpleNamespace(X=[], y=[], view=SimpleNamespace(quiet=True, shown_s=3))
    setup = SimpleNamespace(champion=lambda: None, stressed=lambda: None, thr=[], tau=0, v4_calib={})
    with pytest.raises(KeyboardInterrupt):
        live_demo._simulate(session, setup, {})


def test_preflight_interrupt_is_clean(monkeypatch, capsys):
    def interrupted(report):
        raise KeyboardInterrupt

    monkeypatch.setattr(preflight, "check_libraries", lambda r: True)
    monkeypatch.setattr(preflight, "check_files", lambda r: True)
    monkeypatch.setattr(preflight, "check_machine", lambda r: None)
    monkeypatch.setattr(preflight, "check_decisions", interrupted)
    assert preflight.main(["--live"]) == 130
    assert "stopped before completion" in capsys.readouterr().out


def test_missing_speed_sample(monkeypatch):
    monkeypatch.setattr(live_demo, "bench", lambda **kwargs: {})
    report = preflight.Report(io.StringIO())
    preflight.check_speed(report)
    assert "Speed check incomplete" in report.fails[0]


@pytest.mark.parametrize("available", [False, True])
def test_connection_only_mode_reports_result_and_closes(monkeypatch, capsys, available):
    stopped = []
    monkeypatch.setattr(preflight, "check_decisions", lambda r: pytest.fail("unexpected replay"))
    monkeypatch.setattr(LiveFeed, "start", lambda self: self)
    monkeypatch.setattr(LiveFeed, "stop", lambda self: stopped.append(True))

    def sync(self):
        if not available:
            raise FeedError("timed out during opening handshake")

    monkeypatch.setattr(LiveFeed, "wait_until_synced", sync)
    assert preflight.main(["--live-only"]) == (0 if available else 1)
    output = capsys.readouterr().out
    assert ("Binance connection verified" in output) == available
    assert ("timed out during opening handshake" in output) != available
    assert stopped == [True]


def test_live_startup_requires_both_streams_and_reports_timeout():
    feed = LiveFeed({"stale_seconds": 10})
    writer = _QueueWriter(queue.Queue(), asyncio.Event())
    feed._thread = SimpleNamespace(is_alive=lambda: True)
    feed._feed = SimpleNamespace(stats={"depth": 10}, valid_depth_at=time.monotonic(),
                                 book=SimpleNamespace(synced=True), writer=writer)
    writer.write_raw(0, "tradebf", "{}")
    with pytest.raises(FeedError, match="waiting for Binance trades"):
        feed.wait_until_synced(.01)
    writer.write_raw(0, "trade", "{}")
    feed.wait_until_synced(.5)
    writer.meta("disconnect", stream="trade", error="opening handshake timed out")
    with pytest.raises(FeedError, match="opening handshake timed out"):
        feed.wait_until_synced(.01)


def test_live_network_failure_cannot_report_ready(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "check_libraries", lambda r: True)
    monkeypatch.setattr(preflight, "check_files", lambda r: True)
    for function in ("check_machine", "check_decisions", "check_speed"):
        monkeypatch.setattr(preflight, function, lambda r: None)
    monkeypatch.setattr(preflight, "check_live", lambda r: r.fail("No connection"))
    assert preflight.main(["--live"]) == 1
    assert "Offline checks passed" in capsys.readouterr().out


def test_stalled_open_tries_each_family_and_resets_on_success(monkeypatch):
    attempts = []

    @asynccontextmanager
    async def connect(url, **kwargs):
        attempts.append(kwargs.get("family", socket.AF_UNSPEC))
        if len(attempts) <= 2:
            raise TimeoutError("opening handshake")
        yield object()

    async def run():
        feed = recorder.Recorder(load_config()["recorder"])
        for expected in ("IPv4", "IPv6"):
            with pytest.raises(TimeoutError, match=f"next attempt {expected}"):
                async with feed._connect("depth", 1024):
                    pytest.fail("unreachable")
        async with feed._connect("trade", 1024):
            pass
        with pytest.raises(TimeoutError, match="read timed out"):
            async with feed._connect("depth", 1024):
                raise TimeoutError("read timed out")
        async with feed._connect("depth", 1024):
            pass

    monkeypatch.setattr(recorder.websockets, "connect", connect)
    asyncio.run(run())
    assert attempts == [socket.AF_UNSPEC, socket.AF_INET, socket.AF_UNSPEC,
                        socket.AF_INET6, socket.AF_UNSPEC]
