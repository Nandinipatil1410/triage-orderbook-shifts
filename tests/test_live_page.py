"""The dashboard page: its server, its controls and the words it shows."""
from __future__ import annotations

import http.client
import json
import threading

import pytest

from triage import live_page as lp
from triage.live_worker import REPLAYS, Control, plain
from triage.paths import asset


class FakeWorker:
    def __init__(self) -> None:
        self.calls = []

    def start(self, *a) -> None:
        self.calls.append(("start", *a))

    def send(self, text: str) -> None:
        self.calls.append(("send", text))

    def stop(self) -> None:
        self.calls.append(("stop",))


@pytest.fixture
def dash():
    d = lp.Dashboard(with_live=False)
    d.live, d.replay = FakeWorker(), FakeWorker()
    server = lp.Server(("127.0.0.1", 0), lp.make_handler(d))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    d.port = server.server_address[1]
    yield d
    server.shutdown()
    server.server_close()


def ask(dash, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=5)
    c.request(method, path, body=body, headers=headers)
    r = c.getresponse()
    return r.status, (r if path == "/stream" else r.read())


def test_the_page_is_plain_and_needs_no_internet():
    html = asset(lp.PAGE).read_text(encoding="utf-8")
    assert chr(0x2013) not in html and chr(0x2014) not in html       # no long dashes in our texts
    assert "http://" not in html and "https://" not in html    # nothing is loaded from elsewhere
    for name in lp.REPLAY_NAMES:
        assert f'<option value="{name}">{REPLAYS[name][0]}</option>' in html
    assert set(lp.REPLAY_NAMES) == set(REPLAYS)


def test_the_server_answers_only_its_own_page(dash):
    assert ask(dash, "GET", "/")[0] == ask(dash, "GET", "/?x=1")[0] == 200
    assert ask(dash, "GET", "/../config/default.yaml")[0] == 404
    assert ask(dash, "GET", "/", Host="evil.example")[0] == 403
    play = json.dumps(dict(action="play"))
    assert ask(dash, "POST", "/replay", play, Origin="http://evil.example")[0] == 403
    assert dash.replay.calls == []
    assert ask(dash, "POST", "/replay", play, Origin=f"http://127.0.0.1:{dash.port}")[0] == 204
    assert dash.replay.calls == [("send", "play")]


def test_only_known_replays_and_speeds_start_anything(dash):
    good = dict(action="load", name="cpi", speed=20)
    for bad in (dict(good, name="../x"), dict(good, speed=10**9), dict(action="run"), [], "play", None):
        assert ask(dash, "POST", "/replay", json.dumps(bad))[0] == 400
    assert dash.replay.calls == []
    assert ask(dash, "POST", "/replay", json.dumps(good))[0] == 204
    assert dash.replay.calls == [("start", "replay", "cpi", "20")]
    assert dash.live.calls == []                               # a replay never touches the live engine


def test_a_page_that_opens_late_gets_the_whole_picture(dash):
    dash.hub.publish("live", dict(type="status", state="warming", done=7, of=300))
    dash.hub.publish("live", dict(type="tick", ts=1, mid=2.0))
    _, r = ask(dash, "GET", "/stream")
    lines = iter(r.readline, b"")
    snap = json.loads(next(x for x in lines if x.startswith(b"data: "))[6:])
    assert snap["live"]["status"]["done"] == 7 and len(snap["live"]["ticks"]) == 1
    dash.hub.publish("replay", dict(type="tick", ts=5, mid=6.0))
    assert json.loads(next(x for x in lines if x.startswith(b"data: "))[6:]) == dict(ch="replay", type="tick", ts=5, mid=6.0)


def test_decisions_are_worded_plainly():
    d = plain("DIAGNOSIS", "inputs changed + model is wrong -> train a new model (L3), computed in 0.11 s", "yellow")
    assert d["text"] == "Inputs changed and model is wrong, so train a new model."
    d = plain("GATE", "REFUSED. Log loss 1.116 -> 1.113 (0.3% better), but it catches 2% of flat moves (old model 19%).", "red")
    assert d["title"] == "Refused" and d["text"].startswith("Log loss 1.116 to 1.113 (0.3% better), but")


def test_a_replay_waits_for_play():
    said = []
    c = Control(said.append, 1000.0)
    t = threading.Thread(target=c.wait, args=(0,), daemon=True)
    t.start()
    t.join(0.2)
    assert t.is_alive() and said[-1]["state"] == "ready"
    c.command("play")
    t.join(2)
    assert not t.is_alive() and said[-1]["state"] == "playing"


def test_accepting_a_model_is_worded_plainly():
    d = plain("GATE", "ACCEPTED, model v1.0 is live. Log loss 1.024 -> 0.670 (34.5% better).", "green")
    assert d == dict(title="Accepted", tone="good", text="Log loss 1.024 to 0.670 (34.5% better).")


def test_a_second_start_opens_the_dashboard_that_is_already_running(dash, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(lp.webbrowser, "open", lambda url: opened.append(url) or True)
    assert lp.main(["--port", str(dash.port)]) == 0
    assert opened == [f"http://127.0.0.1:{dash.port}"] and "already running" in capsys.readouterr().out
