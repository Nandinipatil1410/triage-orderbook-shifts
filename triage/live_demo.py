"""Run TRIAGE live in the terminal. Offline by default; every model fix is computed while you watch.

    python -m triage check                         # do this first: checks files, power and speed

    python -m triage demo                          # FOMC decision, from our own raw recording
    python -m triage demo --story cpi              # US CPI of 10 Dec: the gate refuses a "better" model
    python -m triage demo --story cpi-nov          # US CPI of 10 Nov: the gate accepts a new model
    python -m triage demo --calm                   # a quiet night, from our own raw recording
    python -m triage demo --flip                   # the quiet night, then up and down swap meaning
    python -m triage demo --bench                  # 10 minutes of messages at full speed, then the timings
    python -m triage live                          # Binance right now (needs internet, 5 min warm-up)

Once the package is installed, plain `triage check`, `triage demo` and so on work from any folder.

Options: --speed 20 (stream seconds per real second, 0 = as fast as possible), --minutes N.

Recordings use the evaluated v4 policy. The Binance live feed uses the 4.1 policy.
  FOMC, calm, flip, bench, live   raw exchange messages -> order book -> 100 ms ticks -> 20 features
                                  -> forecast -> checks -> diagnosis -> fix -> gate
  --story                         the same loop on the evaluated 100 ms rows of that event (the CPI
                                  minute is missing from our own recording; the rows come from
                                  CryptoHFTData's Binance files)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from triage.demo_assets import STORIES, load_config, load_setup, load_story, recording_path, utc_ms
from triage.live_engine import (
    WARMUP_TICKS,
    LiveSession,
    RawSource,
    StorySession,
    percentiles_ms,
    quiet_gc,
    recorded,
)
from triage.models import row_log_loss
from triage.stream import RPS, Policy, simulate

FOMC_PARTS = [recording_path("fomc")]      # 18:38 to 19:13:51 UTC, cut from our hourly files
CALM_PARTS = [recording_path("quiet")]     # 22:00 to 22:40 UTC
GAMMA = 0.20          # graded quoting: pull a side when p(side) + 0.20 * Defensive weight > theta_mm
HEADS = ("calm", "stressed", "adapted", "defensive")
FIX_NAME = {1: "recalibrate the model (L1)", 2: "refit the tree leaves (L2)", 3: "train a new model (L3)"}
BUDGET_MS = 2.0


def hms(ms: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(ms / 1000))


class View:
    """Prints one status line that updates in place, and one line per decision."""

    COLORS = dict(red="31", green="32", yellow="33", cyan="36", dim="90", bold="1")

    def __init__(self, theta_mm: float, show_from: int | None = None, t0: int | None = None,
                 t0_name: str = "RELEASE", speed: float = 20.0, quiet: bool = False,
                 flip_at: int | None = None, out=None) -> None:
        self.theta, self.show_from, self.t0, self.t0_name = theta_mm, show_from, t0, t0_name
        self.speed, self.quiet, self.flip_at = speed, quiet, flip_at
        self.stop_wall: float | None = None     # live mode: end the run at this clock time
        self.out = out or sys.stdout
        self.tty = bool(getattr(self.out, "isatty", lambda: False)())
        if self.tty and os.name == "nt":
            os.system("")                       # switch on ANSI colours in Windows terminals
        self.ev_i = 0
        self.on = dict(input=False, wrong=False, trust=False)
        self.leader = self.candidate = None
        self.candidate_s = self.trusted_s = 0
        self.last_skip = None                   # last repeated "nothing to do" message
        self.wall0 = self.ts0 = None
        self.calm_P: list[np.ndarray] = []
        self.shown_s = 0
        self.shown_t0 = False
        self.counts = dict(alarms=0, accepted=0, refused=0, recalibrated=0)
        self.log = None                         # the running simulator's log, kept for Ctrl+C

    # ------------------------------------------------------------ printing
    def paint(self, text: str, color: str) -> str:
        return f"\x1b[{self.COLORS[color]}m{text}\x1b[0m" if self.tty else text

    def line(self, text: str = "", color: str | None = None) -> None:
        if self.quiet:
            return
        head = "\r\x1b[K" if self.tty else ""
        self.out.write(head + (self.paint(text, color) if color else text) + "\n")
        self.out.flush()

    def status(self, text: str) -> None:
        if self.quiet or not self.tty:
            return
        self.out.write("\r\x1b[K" + text[: shutil.get_terminal_size((120, 30)).columns - 1])
        self.out.flush()

    def event(self, ts: int, tag: str, text: str, color: str) -> None:
        self.line(f"{self.clock(ts)}  {tag:<9} {text}", color)

    def clock(self, ts: int) -> str:
        if self.t0 is None:
            return hms(ts)
        d = round((ts - self.t0) / 1000)
        return f"T{'-' if d < 0 else '+'}{abs(d) // 60:02d}:{abs(d) % 60:02d}"

    # ------------------------------------------------------------ one second of stream
    def second(self, s: int, ses, log, bank, champ) -> None:
        if self.stop_wall is not None and time.time() > self.stop_wall:
            raise KeyboardInterrupt
        r = (s + 1) * RPS - 1
        ts = int(ses.ts[r])
        self.log = log
        self.calm_P.append(bank._last_head_P["calm"])
        new = log.events[self.ev_i:]
        self.ev_i = len(log.events)
        visible = self.show_from is None or ts >= self.show_from
        if not visible:
            self._track(s, log, bank)
            if s % 30 == 0:
                self.status(f"reading the history before the event: {hms(ts)} UTC")
            return
        if self.wall0 is None:
            self.wall0, self.ts0 = time.perf_counter(), ts
            self.line()
        if self.speed > 0:                      # keep stream time and wall time in step
            wait = self.wall0 + (ts - self.ts0) / 1000.0 / self.speed - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self.shown_s += 1
        if self.t0 is not None and not self.shown_t0 and ts >= self.t0:
            self.shown_t0 = True
            self.line()
            self.line(f"======== {hms(self.t0)} UTC  {self.t0_name} ========", "bold")
        if self.flip_at is not None and ts >= self.flip_at > ts - 1000:
            self.line()
            self.line(f"======== {hms(ts)} UTC  UP AND DOWN NOW SWAP MEANING ========", "bold")
        self._decisions(ts, s, ses, log, bank, new)
        text = self._status_text(ts, log.P[r], bank, bool(log.low_trust[r]))
        self.status(text)
        if self.shown_s % 60 == 1:              # a permanent line every minute of stream
            self.line(text, "dim")

    def _status_text(self, ts, P, bank, low) -> str:
        w = bank.weight_dict()
        gd = GAMMA * w["defensive"]
        bid = "quote" if P[0] + gd <= self.theta else "pull "
        ask = "quote" if P[2] + gd <= self.theta else "pull "
        return (f"{self.clock(ts)}  down {P[0] * 100:2.0f}% flat {P[1] * 100:2.0f}% up {P[2] * 100:2.0f}%"
                f" | Calm {w['calm'] * 100:2.0f} Stressed {w['stressed'] * 100:2.0f}"
                f" Adapted {w['adapted'] * 100:2.0f} Defensive {w['defensive'] * 100:2.0f}"
                f" | bid {bid} ask {ask} | {'LOW TRUST' if low else 'trusted'}")

    def _track(self, s, log, bank) -> None:
        """Follow the state silently so the first shown line does not report old alarms as new."""
        self.on["input"] = bool(log.sec["input_alarm"][s])
        self.on["wrong"] = bool(log.sec["model_wrong"][s])
        self.on["trust"] = bool(log.low_trust[s * RPS])
        w = bank.weight_dict()
        self.leader = self.candidate = max(HEADS, key=w.get)

    def _decisions(self, ts, s, ses, log, bank, new) -> None:
        ia, mw, lt = (bool(log.sec["input_alarm"][s]), bool(log.sec["model_wrong"][s]),
                      bool(log.low_trust[s * RPS]))
        w = bank.weight_dict()
        # Which forecaster leads: announced once it has led for 5 s. Calm and Adapted share the same
        # trees until a fix is accepted, so a swap between those two is not news.
        top = max(HEADS, key=w.get)
        self.candidate_s = self.candidate_s + 1 if top == self.candidate else 1
        self.candidate = top
        if top != self.leader and self.candidate_s >= 5:
            if {top, self.leader} != {"calm", "adapted"}:
                self.event(ts, "SHIELD", f"the {top.capitalize()} forecaster takes the lead"
                           f" ({w[top] * 100:.0f}% weight)", "cyan")
            self.leader = top
        # Low trust: ON is announced at once, OFF only after 30 clear seconds (the status line is live).
        self.trusted_s = 0 if lt else self.trusted_s + 1
        if lt and not self.on["trust"]:
            self.on["trust"] = True
            self.event(ts, "TRUST", "low-trust flag ON: do not lean on the forecast now", "red")
        elif self.on["trust"] and self.trusted_s >= 30:
            self.on["trust"] = False
            self.event(ts, "TRUST", "low-trust flag off for the last 30 s", "green")
        if ia and not self.on["input"]:
            n = next((e["n_features"] for e in new if e["kind"] == "input_alarm"), 0)
            self.counts["alarms"] += 1
            self.event(ts, "ALARM", f"KS inputs have changed ({n} of 5 feature groups)", "red")
        if mw and not self.on["wrong"]:
            self.counts["alarms"] += 1
            self.event(ts, "ALARM", "the model is more wrong than its own probabilities allow", "red")
        self.on["input"], self.on["wrong"] = ia, mw
        for e in new:
            self._one(ts, e, ses)

    def _skip(self, ts, key, text) -> None:
        if self.last_skip != key:               # the same verdict every 2 minutes is shown once
            self.last_skip = key
            self.event(ts, "CHECK", text, "dim")

    def _one(self, ts, e, ses) -> None:
        kind, lv = e["kind"], e.get("level")
        if kind == "fix_started":
            why = [t for k, t in (("input_alarm", "inputs changed"), ("model_wrong", "model is wrong"),
                                  ("underconf_alarm", "model is too unsure"),
                                  ("l1_anesthesia", "recalibrating was not enough")) if e.get(k)]
            took = f", computed in {ses.slow_s:.2f} s" if lv >= 2 else ""
            self.last_skip = None
            self.event(ts, "DIAGNOSIS", f"{' + '.join(why)} -> {FIX_NAME[lv]}{took}", "yellow")
        elif kind == "shadow_start":
            self.event(ts, "SHADOW", "the candidate now forecasts 2 unseen minutes without being used", "yellow")
        elif kind == "reject":
            self.counts["refused"] += 1
            self.event(ts, "GATE", f"REFUSED. {self._gate_text(e)}", "red")
        elif kind == "promote" and lv >= 2:
            self.counts["accepted"] += 1
            self.event(ts, "GATE", f"ACCEPTED, model {e['version']} is live. {self._gate_text(e)}", "green")
        elif kind == "promote":
            self.counts["recalibrated"] += 1
            self.event(ts, "FIX", f"recalibrated in place (temperature {e['T']:.2f})", "green")
        elif kind == "l1_reject":
            self._skip(ts, "l1", "recalibrating would not help on held-out rows, so nothing changes")
        elif kind == "l3_budget_exhausted":
            self._skip(ts, "budget", "6 new models tried this hour, the limit. The shield stays in charge")

    def _gate_text(self, e) -> str:
        a, b = e["ll_champion"], e["ll_candidate"]
        if e.get("reason") == "insufficient_directional_support":
            return f"Too few observations in one direction. Down, flat, up counts {e['class_counts']}."
        ch = (a - b) / max(a, 1e-15) * 100
        out = f"Log loss {a:.3f} -> {b:.3f} ({abs(ch):.1f}% {'better' if ch >= 0 else 'worse'})"
        old, new = e.get("recall_champion"), e.get("recall_candidate")
        if e["kind"] == "reject" and old:
            drop = max(range(3), key=lambda k: old[k] - new[k])
            if e.get("collapsed") or e.get("macro_recall_drop", 0) > 0.05:
                out += (f", but it catches {new[drop] * 100:.0f}% of {('down', 'flat', 'up')[drop]} moves"
                        f" (old model {old[drop] * 100:.0f}%)")
        return out + "."

    # ------------------------------------------------------------ closing summary
    def receipt(self, ses, log, raw: RawSource | None, setup) -> dict:
        n = max(ses.seconds - 2, 0) * RPS       # the last second has no outcome yet
        ts, y = ses.ts[:n], ses.y[:n]
        first = self.t0 if self.t0 is not None else (self.flip_at or self.show_from or 0)
        m = (ts >= first) if first else np.ones(n, bool)
        res: dict = dict(stream_seconds=ses.seconds, **self.counts)
        self.quiet, was = False, self.quiet
        self.line()
        self.line("-" * 78)
        if m.sum() >= 600 and self.calm_P:
            yy = y[m]
            calm = np.vstack(self.calm_P)[:n][m]
            lf, lt = row_log_loss(yy, calm).mean(), row_log_loss(yy, log.P[:n][m].astype(np.float64)).mean()
            f = np.bincount(yy, minlength=3) / len(yy)
            h = float(-(f[f > 0] * np.log(f[f > 0])).sum())
            since = ("the release" if self.t0 is not None else "the flip" if self.flip_at else "the start")
            res.update(ll_frozen=float(lf), ll_triage=float(lt), ll_base_rate=h, minutes=float(m.sum() / 600))
            self.line(f"Forecast quality, {m.sum() / 600:.0f} min from {since} (log loss, lower is better)")
            self.line(f"   never-updated model {lf:.4f}   TRIAGE {lt:.4f}   class mix known in hindsight {h:.4f}")
        self.line(f"Decisions shown: {self.counts['alarms']} alarms, {self.counts['recalibrated']} recalibrations,"
                  f" {self.counts['accepted']} new models accepted, {self.counts['refused']} refused")
        if raw is not None and ses.t_tick:
            msg = percentiles_ms(raw.grid.t_message[ses.first_message:])
            tick = percentiles_ms(ses.t_tick)
            res.update(message=msg, tick=tick, grid=dict(raw.grid.n))
            self.line(f"Speed on this computer, raw message to forecast, {msg['n']:,} order book messages")
            under = 100 * float(np.mean(np.asarray(raw.grid.t_message[ses.first_message:]) * 1e3 <= BUDGET_MS))
            res["under_2ms_pct"] = under
            self.line(f"   p50 {msg['p50_ms']:.2f} ms   p99 {msg['p99_ms']:.2f} ms   slowest {msg['max_ms']:.1f} ms"
                      f"   {under:.1f}% within {BUDGET_MS:.0f} ms")
            self.line(f"   of which features + 4 forecasters: p50 {tick['p50_ms']:.2f} ms   p99 {tick['p99_ms']:.2f} ms")
            g = raw.grid.n
            self.line(f"Order book: {g['depth']:,} updates, {g['trades']:,} trades, {g['gaps']} sequence gaps")
        self.line("-" * 78)
        self.quiet = was
        return res


# ---------------------------------------------------------------------- running
def _simulate(ses, setup, cfg, *, live=False):
    """Run the evaluated simulator. Ctrl+C ends it early and returns what has been shown so far."""
    quiet_gc()
    try:
        return simulate(ses.X, ses.y, setup.champion(), setup.thr, setup.tau, cfg,
                        (Policy.hardened() if live else Policy.v4_hedge(name="triage_v4_combined")),
                        v4_calib=setup.v4_calib,
                        stressed_head=setup.stressed(), hooks=ses)
    except KeyboardInterrupt:
        # A silent preflight needs the complete replay. Propagate cancellation
        # instead of returning an empty receipt or a plausible partial log.
        if ses.view.quiet and not live:
            raise
        ses.ended = "stopped"
        ses.view.line()
        ses.view.line("stopped")
        return ses.view.log if ses.view.shown_s else None


def _banner(view: View, lines: list[str]) -> None:
    view.line("=" * 78)
    for t in lines:
        view.line(" " + t)
    view.line("=" * 78)


def run_raw(parts: list[Path], start: str, show_from: str, stop: str, model_day: str, title: str,
            t0: str | None = None, speed: float = 20.0, quiet: bool = False,
            flip_at: str | None = None, out=None) -> dict:
    """The full loop on our own recording. All times are UTC 'YYYY-MM-DD HH:MM:SS'."""
    missing = [p for p in parts if not p.exists()]
    if missing:
        raise FileNotFoundError(f"recording not found: {missing[0]}")
    cfg, setup = load_config(), load_setup(model_day)
    flip = utc_ms(flip_at) if flip_at else None
    view = View(setup.theta_mm, utc_ms(show_from), utc_ms(t0) if t0 else None, title.split(",")[0].upper(),
                speed=speed, quiet=quiet, flip_at=flip, out=out)
    _banner(view, [f"TRIAGE v4  {title}", "Input: raw Binance messages recorded by us. Nothing is precomputed.",
                   f"Model trained on {model_day}. Stressed forecaster trained on 2025-12-01 and 2026-02-01."])
    raw = RawSource(recorded(parts, utc_ms(start), utc_ms(stop)))
    ses = LiveSession(raw, cfg["labels"]["k"], max_seconds=(utc_ms(stop) - utc_ms(start)) // 1000 + 60,
                      view=view, flip_from_ms=flip,
                      on_warmup=lambda n, ts, mid: view.status(f"filling the 5-minute windows: {hms(ts)} UTC"))
    log = _simulate(ses, setup, cfg)
    if log is None:
        return {}
    return view.receipt(ses, log, raw, setup)


def run_story(name: str, speed: float = 20.0, minutes: float | None = None, quiet: bool = False, out=None) -> dict:
    """The full loop on the evaluated 100 ms rows of a real event."""
    s = STORIES[name]
    cfg, setup, story = load_config(), load_setup(s.model_day), load_story(name)
    t0 = utc_ms(s.t0_utc)
    lo, hi = s.show
    if minutes is not None:
        hi = int(minutes * 60)
    view = View(setup.theta_mm, t0 + lo * 1000, t0, s.title.split(",")[0].upper(), speed=speed, quiet=quiet, out=out)
    _banner(view, [f"TRIAGE v4  {s.title}",
                   "Input: the evaluated 100 ms rows. Checks, fixes and the gate run now, on this computer.",
                   f"Model trained on {s.model_day}. Stressed forecaster trained on 2025-12-01 and 2026-02-01."])
    ses = StorySession(story, stop_s=3600 + hi, view=view)
    log = _simulate(ses, setup, cfg)
    if log is None:
        return {}
    res = view.receipt(ses, log, None, setup)
    res["events"] = log.events
    return res


def run_live(model_day: str, minutes: float | None = None, out=None) -> dict:
    """The full loop on Binance messages as they arrive."""
    from triage.live_feed import FeedError, LiveFeed
    cfg, setup = load_config(), load_setup(model_day)
    view = View(setup.theta_mm, speed=0, out=out)
    _banner(view, ["TRIAGE v4.1  LIVE, Binance BTCUSDT perpetual (public market data)",
                   f"Model trained on {model_day}. The 5-minute windows fill first, then forecasts start.",
                   "Press Ctrl+C to stop."])
    feed = LiveFeed(cfg["recorder"]).start()
    view.line("Connecting to Binance depth, trades and REST snapshot (up to 60 s) ...")
    try:
        feed.wait_until_synced()
    except BaseException:
        feed.stop()
        raise
    view.line("Binance order book synchronized and trades received. Warming up for 300 s.")
    view.stop_wall = time.time() + minutes * 60 if minutes else None
    raw = RawSource(feed.records(silence_s=cfg["recorder"]["stale_seconds"]))

    def warm(n, ts, mid):
        message = (f"{hms(ts)} UTC  mid {mid:,.1f}  filling the 5-minute windows:"
                   f" {n // RPS} of {WARMUP_TICKS // RPS} s")
        if not view.tty and n % (30 * RPS) == 0:
            view.line(message)
        else:
            view.status(message)
        if view.stop_wall is not None and time.time() > view.stop_wall:
            raise KeyboardInterrupt

    ses = None
    total_s = 0
    slow_samples = []
    started = time.monotonic()
    try:
        while True:
            view.ev_i, view.calm_P = 0, []
            ses = LiveSession(raw, cfg["labels"]["k"], view=view, on_warmup=warm)
            try:
                _simulate(ses, setup, cfg, live=True)
            finally:
                total_s += ses.seconds
                slow_samples.extend(ses.slow_samples)
            if ses.ended == "stopped":
                break
            if ses.ended == "end":
                raise FeedError("live feed ended")
            view.line("stream gap, waiting for a synchronized book and five continuous minutes", "yellow")
    finally:
        feed.stop()
        elapsed = time.monotonic() - started
        view.line(f"{total_s} forecast seconds in {elapsed:.1f} wall seconds including warm-up and gaps.")
        if slow_samples:
            slow = percentiles_ms(slow_samples)
            view.line(f"Inline work per second including fits, p99 {slow['p99_ms']:.2f} ms, max {slow['max_ms']:.2f} ms.")
        view.line(f"Peak queue wait {feed.max_delay_s * 1000:.1f} ms, {feed.backlog} messages pending at stop.")
    if ses is not None and ses.t_tick and len(raw.grid.t_message) > ses.first_message:
        msg = percentiles_ms(raw.grid.t_message[ses.first_message:])
        res = dict(message=msg, tick=percentiles_ms(ses.t_tick), grid=dict(raw.grid.n), seconds=ses.seconds)
        view.line()
        view.line(f"Last segment: {ses.seconds} s of forecasts, internal processing p50 {msg['p50_ms']:.2f} ms, "
                  f"p99 {msg['p99_ms']:.2f} ms, {raw.grid.n['gaps']} sequence gaps")
    else:
        view.line()
        view.line("stopped before the 5-minute windows were full")
        res = dict(grid=dict(raw.grid.n), seconds=0)
    return res


def fomc(speed: float, minutes: float | None = None, quiet: bool = False, model_day: str = "2026-12-01",
         out=None) -> dict:
    """FOMC decision, 9 Dec 2026 19:00 UTC. Our recording is unbroken from 18:38 to 19:13:51."""
    end = utc_ms("2026-12-09 19:13:51")
    if minutes is not None:
        end = min(end, utc_ms("2026-12-09 19:00:00") + int(minutes * 60_000))
    return run_raw(FOMC_PARTS, "2026-12-09 18:37:50", "2026-12-09 18:57:00",
                   time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(end / 1000)), model_day,
                   "FOMC decision, 9 Dec 2026", t0="2026-12-09 19:00:00", speed=speed, quiet=quiet, out=out)


def calm(speed: float, minutes: float | None = None, quiet: bool = False, flip: bool = False, out=None) -> dict:
    """A quiet stretch of our own recording: night of 8 Dec 2026, 22:00 UTC, model 7 days old."""
    start = utc_ms("2026-12-08 22:00:00")
    f = lambda ms: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ms / 1000))  # noqa: E731
    show = start + 20 * 60_000
    stop = show + int((minutes if minutes is not None else (15 if flip else 5)) * 60_000)
    return run_raw(CALM_PARTS, f(start - 5000), f(show), f(stop), "2026-12-01",
                   "Quiet night, 8 Dec 2026" + (", then up and down swap" if flip else ""),
                   speed=speed, quiet=quiet, flip_at=f(show + 60_000) if flip else None, out=out)


def bench(minutes: float = 10, out=None) -> dict:
    """Real messages at full speed, `minutes` of stream after the 5-minute warm-up."""
    start = utc_ms("2026-12-08 22:00:00")
    f = lambda ms: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ms / 1000))  # noqa: E731
    end = start + 300_000 + int(minutes * 60_000)
    return run_raw(CALM_PARTS, f(start - 5000), f(start + 300_000), f(end), "2026-12-01",
                   "Speed test on raw messages", speed=0, quiet=True, out=out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="triage demo", description="Run TRIAGE live in the terminal (offline by default).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fomc", action="store_true", help="FOMC decision from our own raw recording (default)")
    g.add_argument("--story", choices=sorted(STORIES), help="a real event from the evaluated 100 ms rows")
    g.add_argument("--calm", action="store_true", help="a quiet night from our own raw recording")
    g.add_argument("--flip", "--inject-invert", action="store_true", dest="flip",
                   help="the quiet night, then up and down swap meaning")
    g.add_argument("--bench", action="store_true", help="speed test only")
    g.add_argument("--live", action="store_true", help="Binance right now (needs internet)")
    ap.add_argument("--speed", type=float, default=20.0, help="stream seconds per real second, 0 = no pacing")
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop after this many minutes of stream (after the release, if there is one)")
    ap.add_argument("--model-day", default="2026-12-01", choices=["2026-11-01", "2026-12-01"],
                    help="training day of the model, for the FOMC recording and --live")
    a = ap.parse_args(argv)
    try:
        if a.live:
            try:
                from triage.live_feed import FeedError
            except ImportError as e:
                print(f"Live feed dependency unavailable ({e}). Run triage check.")
                return 1
            try:
                run_live(a.model_day, a.minutes)
            except FeedError as e:
                print(f"Live feed stopped ({e}). For the recorded FOMC replay run triage demo.")
                return 1
        elif a.story:
            run_story(a.story, a.speed, a.minutes)
        elif a.calm or a.flip:
            calm(a.speed, a.minutes, flip=a.flip)
        elif a.bench:
            bench(a.minutes or 10)
        else:
            fomc(a.speed, a.minutes, model_day=a.model_day)
    except KeyboardInterrupt:
        print("Stopped.")
        return 130
    except ValueError as e:
        print(f"Processing stopped ({e}).")
        return 1
    except FileNotFoundError as e:
        print(f"\n{e}\nRun: python -m triage check")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
