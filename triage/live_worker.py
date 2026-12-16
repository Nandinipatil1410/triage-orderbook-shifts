"""Runs one engine for the dashboard and reports every second of it as one JSON line.

    python -m triage.live_worker live                 # Binance right now, until it is stopped
    python -m triage.live_worker replay fomc 20       # a recorded event at 20x, waits for "play"

Started by `triage.live_page`, one process per mode. A replay can then be stopped or restarted at any
moment without touching the live order book or its five-minute warm-up.

The engine is the one the terminal demo uses (`LiveSession`, `StorySession`, `simulate`), with the same
policies: the evaluated v4 for recordings, 4.1 for the live feed. Only the printing is replaced.

Commands arrive on stdin, one per line: play, pause, speed N. When stdin closes the process ends.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import traceback
from collections import deque
from typing import Callable

if __name__ == "__main__":
    # LightGBM loads these two when they are installed. The engine never uses them, and loading takes seconds.
    sys.modules["pandas"] = sys.modules["sklearn"] = None

from triage.demo_assets import MODEL_DAYS, STORIES, load_config, load_setup, load_story, recording_path, utc_ms
from triage.live_demo import HEADS, View, _simulate
from triage.live_engine import (
    WARMUP_TICKS,
    LiveSession,
    RawSource,
    StorySession,
    percentiles_ms,
    recorded,
)
from triage.models import row_log_loss
from triage.stream import RPS

ERROR_WINDOW_S = 300        # the forecast error on the page covers the last five minutes
SPEED_MESSAGES = 600        # the speed on the page covers the last 600 order book messages (one minute)
LEAD_IN_S = 60              # a replay starts this long before the release
CONNECT_S = 30               # then the page says there is no connection, and it tries again
RETRY_S = 5

Emit = Callable[[dict], None]


class Control:
    """Play, pause and speed of a replay. `wait` keeps stream time and wall time in step."""

    def __init__(self, emit: Emit, speed: float) -> None:
        self.emit, self.speed = emit, speed
        self.playing = threading.Event()
        self.anchor: tuple[float, int] | None = None     # wall time and stream time of the same moment
        self.started = False

    def command(self, line: str) -> None:
        word, _, value = line.strip().partition(" ")
        if word == "play":
            self.playing.set()
        elif word == "pause":
            self.playing.clear()
        elif word == "speed":
            self.speed = max(float(value), 0.1)
            self.anchor = None

    def wait(self, ts: int) -> None:
        while True:
            if not self.playing.is_set():
                self.emit(dict(type="status", state="paused" if self.started else "ready"))
                self.playing.wait()
                self.anchor = None
            if not self.started or self.anchor is None:
                self.started = True
                self.emit(dict(type="status", state="playing", speed=self.speed))
            anchor = self.anchor
            if anchor is None:
                self.anchor = (time.perf_counter(), ts)
                return
            due = anchor[0] + (ts - anchor[1]) / 1000 / self.speed - time.perf_counter()
            if due <= 0:
                return
            time.sleep(min(due, 0.05))


TITLES = {  # (tag, colour) used by the terminal view -> (title, tone) on the page
    ("SHIELD", "cyan"): ("Trust moves", "shield"), ("TRUST", "red"): ("Low trust", "bad"),
    ("TRUST", "green"): ("Trusted again", "good"), ("ALARM", "red"): ("Alarm", "warn"),
    ("DIAGNOSIS", "yellow"): ("Repair chosen", "warn"), ("SHADOW", "yellow"): ("Testing the repair", "test"),
    ("GATE", "red"): ("Refused", "bad"), ("GATE", "green"): ("Accepted", "good"),
    ("FIX", "green"): ("Recalibrated", "good"), ("CHECK", "dim"): ("No change", "quiet"),
}
TRUST_TEXT = {"red": "do not lean on the forecast now", "green": "30 seconds without a warning"}


def plain(tag: str, text: str, color: str) -> dict:
    """The terminal's one-line decision, worded for someone who has not read the code."""
    title, tone = TITLES.get((tag, color), (tag.capitalize(), "quiet"))
    if tag == "TRUST":
        text = TRUST_TEXT[color]
    text = re.sub(r"^(REFUSED\.|ACCEPTED, model \S+ is live\.|KS) ", "", text)
    text = re.sub(r" \(L\d\)|, computed in [\d.]+ s", "", text)
    if tag == "DIAGNOSIS":
        why, _, fix = text.partition(" -> ")
        text = f"{why.replace(' + ', ' and ')}, so {fix}"
    text = text.replace(" -> ", " to ").rstrip(".")
    return dict(title=title, tone=tone, text=text[:1].upper() + text[1:] + ".")


class PageView(View):
    """The terminal demo's view, with its decisions sent to the page in place of the terminal."""

    def __init__(self, theta_mm: float, emit: Emit, control: Control | None = None, raw: RawSource | None = None,
                 prep_from: int | None = None, **kw) -> None:
        super().__init__(theta_mm, speed=0, **kw)          # pacing is done by `control`
        self.emit, self.control, self.raw, self.prep_from = emit, control, raw, prep_from
        self.errors: deque = deque(maxlen=ERROR_WINDOW_S)
        self.speed_ms: list[float] | None = None
        self.prep_shown = -1

    def line(self, text: str = "", color: str | None = None) -> None:
        pass

    def status(self, text: str) -> None:
        pass

    def new_session(self) -> None:
        """A live stream broke and the windows refill: rows are counted from zero again."""
        self.ev_i, self.calm_P, self.leader, self.candidate = 0, [], None, None
        self.on = dict(input=False, wrong=False, trust=False)
        self.errors.clear()

    def preparing(self, ts: int) -> None:
        if self.prep_from is None or self.show_from is None:
            return
        pct = int(100 * (ts - self.prep_from) / max(self.show_from - self.prep_from, 1))
        if pct >= self.prep_shown + 2:
            self.prep_shown = pct
            self.emit(dict(type="status", state="preparing", pct=min(max(pct, 0), 99)))

    def event(self, ts: int, tag: str, text: str, color: str) -> None:
        self.emit(dict(type="event", ts=ts, **plain(tag, text, color)))

    def second(self, s: int, ses, log, bank, champ) -> None:
        r = (s + 1) * RPS - 1
        ts = int(ses.ts[r])
        visible = self.show_from is None or ts >= self.show_from
        if not visible:
            self.preparing(ts)
        elif self.control is not None:
            self.control.wait(ts)
        super().second(s, ses, log, bank, champ)
        if s:                                              # the outcome of the previous second is known now
            a, b = (s - 1) * RPS, s * RPS
            y = ses.y[a:b]
            self.errors.append((float(row_log_loss(y, self.calm_P[s - 1]).mean()),
                                float(row_log_loss(y, log.P[a:b].astype(float)).mean())))
        if not visible:
            return
        if self.raw is not None and s % 5 == 0 and len(self.raw.grid.t_message) > ses.first_message + 50:
            p = percentiles_ms(self.raw.grid.t_message[ses.first_message:][-SPEED_MESSAGES:])
            self.speed_ms = [round(p["p50_ms"], 2), round(p["p99_ms"], 2)]
        w = bank.weight_dict()
        err = None
        if len(self.errors) == ERROR_WINDOW_S:
            err = [round(sum(e[i] for e in self.errors) / ERROR_WINDOW_S, 4) for i in (0, 1)]
        self.emit(dict(type="tick", ts=ts, mid=round(float(ses.mid[r]), 2),
                       p=[round(float(v), 3) for v in log.P[r]], w=[round(w[h], 4) for h in HEADS],
                       low=bool(log.low_trust[r]), err=err, ms=self.speed_ms))


# ---------------------------------------------------------------------- replay
REPLAYS = {  # name -> (title on the page, what happened, release time in UTC)
    "fomc": ("Fed decision, 9 December", "Fed decision", "2026-12-09 19:00:00"),
    "cpi-nov": ("US inflation report, 10 November", "Inflation report", STORIES["cpi-nov"].t0_utc),
    "cpi": ("US inflation report, 10 December", "Inflation report", STORIES["cpi"].t0_utc),
}
FOMC_START, FOMC_STOP = "2026-12-09 18:37:50", "2026-12-09 19:13:51"     # our recording is unbroken here


def replay(name: str, emit: Emit, control: Control) -> None:
    title, short, t0_utc = REPLAYS[name]
    t0 = utc_ms(t0_utc)
    cfg = load_config()
    raw_mode = name == "fomc"                              # the raw messages, as in `triage demo`
    end_s = (utc_ms(FOMC_STOP) - t0) // 1000 if raw_mode else STORIES[name].show[1]
    setup = load_setup(MODEL_DAYS[-1] if raw_mode else STORIES[name].model_day)
    emit(dict(type="scene", title=title, short=short, t0=t0, start=t0 - LEAD_IN_S * 1000, end=t0 + end_s * 1000))
    emit(dict(type="status", state="preparing", pct=0))
    view = PageView(setup.theta_mm, emit, control, show_from=t0 - LEAD_IN_S * 1000, t0=t0)
    if raw_mode:
        start, stop = utc_ms(FOMC_START), utc_ms(FOMC_STOP)
        path = recording_path("fomc")
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m triage.demo_assets")
        raw = view.raw = RawSource(recorded([path], start, stop))
        view.prep_from = start
        ses = LiveSession(raw, cfg["labels"]["k"], max_seconds=(stop - start) // 1000 + 60, view=view,
                          on_warmup=lambda n, ts, mid: view.preparing(ts))
    else:
        raw = None
        ses = StorySession(load_story(name), stop_s=3600 + end_s, view=view)
        view.prep_from = t0 - 3600_000
    log = _simulate(ses, setup, cfg)
    res = view.receipt(ses, log, raw, setup) if log is not None else {}
    emit(dict(type="done", frozen=res.get("ll_frozen"), triage=res.get("ll_triage"), minutes=res.get("minutes")))


# ---------------------------------------------------------------------- live
def live_once(emit: Emit, cfg: dict, setup) -> None:
    from triage.live_feed import FeedError, LiveFeed
    emit(dict(type="status", state="connecting"))
    feed = LiveFeed(cfg["recorder"]).start()
    try:
        feed.wait_until_synced(CONNECT_S)
        raw = RawSource(feed.records(silence_s=cfg["recorder"]["stale_seconds"]))
        view = PageView(setup.theta_mm, emit, raw=raw)

        def warm(n: int, ts: int, mid: float) -> None:
            emit(dict(type="tick", ts=ts, mid=round(float(mid), 2)))
            emit(dict(type="status", state="warming", done=n // RPS, of=WARMUP_TICKS // RPS))

        while True:
            view.new_session()
            ses = LiveSession(raw, cfg["labels"]["k"], view=view, on_warmup=warm)
            _simulate(ses, setup, cfg, live=True)
            if ses.ended in ("end", "stopped"):
                raise FeedError("the live feed ended")
            if ses.ended == "gap":
                emit(dict(type="gap"))
    finally:
        feed.stop()


def live(emit: Emit) -> None:
    from triage.live_feed import FeedError
    cfg, setup = load_config(), load_setup(MODEL_DAYS[-1])
    while True:
        try:
            live_once(emit, cfg, setup)
        except (FeedError, OSError, ValueError) as e:
            emit(dict(type="status", state="offline", detail=str(e)[:300]))
        time.sleep(RETRY_S)


# ---------------------------------------------------------------------- process
def main(argv: list[str]) -> int:
    # LightGBM and other libraries may print. Their text goes to stderr, stdout carries only JSON lines.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(msg: dict) -> None:
        out.write(json.dumps(msg, separators=(",", ":")) + "\n")
        out.flush()

    control = Control(emit, float(argv[2]) if len(argv) > 2 else 20.0)

    def listen() -> None:
        for line in sys.stdin:
            try:
                control.command(line)
            except ValueError:
                pass
        os._exit(0)                                        # the dashboard has closed

    threading.Thread(target=listen, daemon=True).start()
    code = 0
    try:
        if argv[0] == "live":
            live(emit)
        else:
            replay(argv[1], emit, control)
    except Exception as e:  # noqa: BLE001  the page has to say why it stopped
        traceback.print_exc()
        emit(dict(type="status", state="failed", detail=f"{type(e).__name__}: {e}"[:300]))
        code = 1
    out.flush()
    os._exit(code)                                         # the stdin thread cannot be joined


if __name__ == "__main__":
    main(sys.argv[1:])
