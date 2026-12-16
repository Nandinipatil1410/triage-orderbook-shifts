"""The dashboard: one page that switches between Binance live and replays of recorded events.

    python -m triage dashboard                    # starts it and opens the browser
    python -m triage dashboard --port 9000        # another port
    python -m triage dashboard --no-browser       # print the address only
    python -m triage dashboard --saved            # the older saved pages, no engine running

Live starts to warm up the moment the dashboard starts and keeps running while a replay is shown, so
switching back is immediate. Replay works without internet. The page is served to this computer only.

Every recorded event is prepared in the background and waits for "play", so choosing one is immediate too.

    browser  <- server-sent events -  this server  <- JSON lines -  triage.live_worker (one per engine)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from triage.paths import PACKAGE, asset

PAGE = "results/dashboard/live.html"
REPLAY_NAMES = ("fomc", "cpi-nov", "cpi")          # same names as triage.live_worker.REPLAYS
SPEEDS = (10, 20, 40)
KEEP_TICKS, KEEP_EVENTS = 1000, 60                 # what a newly opened page receives


class Channel:
    """Everything a page needs to draw one engine, kept so a page can open or reload at any time."""

    def __init__(self) -> None:
        self.scene: dict | None = None
        self.status: dict = dict(state="starting")
        self.done: dict | None = None
        self.ticks: deque = deque(maxlen=KEEP_TICKS)
        self.events: deque = deque(maxlen=KEEP_EVENTS)

    def add(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "tick":
            self.ticks.append(msg)
        elif kind == "event":
            self.events.append(msg)
        elif kind == "status":
            self.status = msg
        elif kind == "scene":
            self.scene = msg
        elif kind == "done":
            self.done = msg

    def snapshot(self) -> dict:
        return dict(scene=self.scene, status=self.status, done=self.done,
                    ticks=list(self.ticks), events=list(self.events))

    def messages(self) -> list[dict]:
        """The same as messages, for a page that is already open."""
        once = [self.scene, dict(self.status, type="status"), self.done]
        return [m for m in once if m] + list(self.ticks) + list(self.events)


class Hub:
    """Keeps what every engine says and passes on the two channels that are on the page."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.shown = dict(live=Channel(), replay=Channel())
        self.pages: set[queue.Queue] = set()

    def publish(self, channel: Channel, msg: dict) -> None:
        with self.lock:
            channel.add(msg)
            for name, c in self.shown.items():
                if c is channel:
                    self._send(dict(ch=name, **msg))

    def show(self, name: str, channel: Channel) -> None:
        with self.lock:
            self.shown[name] = channel
            self._send(dict(ch=name, type="reset"))
            for msg in channel.messages():
                self._send(dict(ch=name, **msg))

    def _send(self, msg: dict) -> None:
        text = json.dumps(msg, separators=(",", ":"))
        for q in list(self.pages):
            try:
                q.put_nowait(text)
            except queue.Full:                     # a page that stopped reading reconnects by itself
                self.pages.discard(q)
                q.closed = True

    def join(self) -> tuple[queue.Queue, str]:
        q: queue.Queue = queue.Queue(maxsize=5000)
        q.closed = False
        with self.lock:
            snap = dict(type="snapshot", **{n: c.snapshot() for n, c in self.shown.items()})
            self.pages.add(q)
        return q, json.dumps(snap, separators=(",", ":"))

    def leave(self, q: queue.Queue) -> None:
        with self.lock:
            self.pages.discard(q)


class Worker:
    """One engine process and what it has said. Starting it again replaces the old process."""

    def __init__(self, hub: Hub, name: str, restart_after: float | None = None) -> None:
        self.hub, self.name, self.restart_after = hub, name, restart_after
        self.proc: subprocess.Popen | None = None
        self.channel = Channel()
        self.settled = threading.Event()           # it is ready to play, or it has ended
        self.played = False
        self.lock = threading.RLock()
        self.args: list[str] = []

    def start(self, *args: str) -> None:
        with self.lock:
            self.stop()
            self.args = list(args)
            self.channel = Channel()
            self.settled.clear()
            if self.name == "live":
                self.hub.show("live", self.channel)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PACKAGE.parent), env.get("PYTHONPATH")) if p)
            env.setdefault("OPENBLAS_NUM_THREADS", "1")        # else each engine reserves 1 GB it never uses
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "triage.live_worker", *args], env=env, text=True, encoding="utf-8",
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))     # Ctrl+C reaches only the server
            threading.Thread(target=self._read, args=(self.proc, self.channel), daemon=True).start()

    def usable(self) -> bool:
        with self.lock:
            return self.proc is not None and self.proc.poll() is None and self.channel.status["state"] != "failed"

    def _read(self, proc: subprocess.Popen, channel: Channel) -> None:
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            with self.lock:
                if self.proc is not proc:          # replaced: drop what is still in the pipe
                    return
                self.hub.publish(channel, msg)
                if msg.get("state") in ("ready", "failed"):
                    self.settled.set()
        code = proc.wait()
        with self.lock:
            if self.proc is proc:
                self.settled.set()
                if code or self.restart_after is not None:
                    print(f"{time.strftime('%H:%M:%S')} The {self.name} engine stopped (code {code}): "
                          f"{channel.status.get('detail', 'no reason given')}", file=sys.stderr, flush=True)
        if self.restart_after is None:
            return
        time.sleep(self.restart_after)
        with self.lock:
            if self.proc is proc:
                self.start(*self.args)

    def send(self, text: str) -> None:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write(text + "\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass                           # it ended in this moment

    def stop(self) -> None:
        with self.lock:
            proc, self.proc = self.proc, None
            self.settled.set()
            if proc is None:
                return
            try:
                proc.stdin.close()                 # the worker ends when its stdin closes
            except OSError:
                pass
            try:
                proc.wait(timeout=0.3)     # nothing to save, so one that is still loading is ended
            except subprocess.TimeoutExpired:
                proc.kill()


class Dashboard:
    def __init__(self, with_live: bool = True) -> None:
        self.hub = Hub()
        self.live = Worker(self.hub, "live", restart_after=5)
        self.replay: Worker | None = None          # the event on the page
        self.waiting: dict[str, Worker] = {}       # the other events, prepared and paused before their first second
        self.with_live, self.stopped = with_live, False
        self.lock = threading.RLock()
        self.wake = threading.Event()

    def engine(self, name: str) -> Worker:
        w = Worker(self.hub, name)
        w.start("replay", name, "20")
        return w

    def start(self) -> None:
        if self.with_live:
            self.live.start("live")
        self.load(REPLAY_NAMES[0], 20)
        threading.Thread(target=self._prepare, daemon=True).start()

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            workers = [*self.waiting.values(), self.replay, self.live]
        for w in workers:
            if w is not None:
                w.stop()

    def load(self, name: str, speed: int) -> None:
        """Put an event on the page. It is prepared already, except in the first half minute."""
        with self.lock:
            if self.stopped:
                return
            old = self.replay
            if old is not None and old.name == name and not old.played and old.usable():
                old.send(f"speed {speed}")                 # it is on the page already
                return
            new = self.waiting.pop(name, None)
            if new is None or not new.usable():
                new = self.engine(name)
            new.send(f"speed {speed}")
            self.replay = new
            self.hub.show("replay", new.channel)
            if old is not None and not old.played and old.name not in self.waiting and old.usable():
                self.waiting[old.name], old = old, None            # nobody pressed play: keep it for later
        if old is not None:
            old.stop()
        self.wake.set()

    def play(self) -> None:
        with self.lock:
            self.replay.played = True
            self.replay.send("play")
        self.wake.set()

    def prepare_next(self) -> Worker | None:
        """Start the next event that is not waiting yet. The one on the page counts until it is played."""
        with self.lock:
            here = self.replay
            for name in REPLAY_NAMES:
                if not self.stopped and name not in self.waiting and (here.name != name or here.played):
                    self.waiting[name] = self.engine(name)
                    return self.waiting[name]
        return None

    def _prepare(self) -> None:
        """One event at a time, so the live engine keeps its speed."""
        while not self.stopped:
            self.wake.wait()
            self.wake.clear()
            w = self.replay
            while w is not None:
                w.settled.wait(120)
                w = self.prepare_next()

    def command(self, d: dict) -> bool:
        """A button on the page. Returns False for anything that is not one of them."""
        action = d.get("action")
        if action == "play":
            self.play()
        elif action == "pause":
            self.replay.send("pause")
        elif action == "speed" and d.get("speed") in SPEEDS:
            self.replay.send(f"speed {d['speed']}")
        elif action == "load" and d.get("name") in REPLAY_NAMES and d.get("speed") in SPEEDS:
            self.load(d["name"], d["speed"])
        else:
            return False
        return True


def make_handler(dash: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def _reply(self, code: int, body: bytes = b"", kind: str = "text/plain; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _ours(self) -> bool:
            """Only this computer's own page may talk to the server, not another site in the browser."""
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return (host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost")
                    and origin in (None, f"http://{host}"))

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            if not self._ours():
                self._reply(403)
            elif path in ("/", "/index.html"):
                self._reply(200, asset(PAGE).read_bytes(), "text/html; charset=utf-8")
            elif path == "/stream":
                self._stream()
            else:
                self._reply(404, b"There is only one page here. Open the address without anything after it.")

        def do_POST(self) -> None:
            try:
                size = int(self.headers.get("Content-Length", 0))
                d = json.loads(self.rfile.read(size)) if 0 < size <= 1000 else None
            except ValueError:
                d = None
            if not self._ours():
                self._reply(403)
            elif self.path != "/replay" or not isinstance(d, dict) or not dash.command(d):
                self._reply(400)
            else:
                self._reply(204)

        def _stream(self) -> None:
            q, snap = dash.hub.join()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(f"retry: 1000\ndata: {snap}\n\n".encode())
                self.wfile.flush()
                while not q.closed:
                    try:
                        parts = [q.get(timeout=10)]
                    except queue.Empty:
                        self.wfile.write(b": still here\n\n")       # notices a closed page
                        self.wfile.flush()
                        continue
                    while len(parts) < 200 and not q.empty():
                        parts.append(q.get_nowait())
                    self.wfile.write("".join(f"data: {p}\n\n" for p in parts).encode())
                    self.wfile.flush()
            except OSError:
                pass                                                # the page was closed
            finally:
                dash.hub.leave(q)

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"          # on Windows it would share a port that is in use


def serve(port: int = 8787, with_live: bool = True) -> tuple[Server, Dashboard]:
    """Bind first, then start the engines, so a taken port fails before anything runs."""
    dash = Dashboard(with_live)
    server = Server(("127.0.0.1", port), make_handler(dash))
    dash.start()
    return server, dash


def already_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return b"<title>TRIAGE</title>" in r.read(1000)
    except (OSError, ValueError):
        return False


def open_saved() -> int:
    page = asset("results/dashboard/index.html")
    if not page.exists():
        print(f"{page} is missing. Build it with: python -m triage.dashboard.build")
        return 1
    print(f"Saved pages: {page}")
    if not webbrowser.open(page.as_uri()):
        print("No browser could be started. Open the file above by hand.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="triage dashboard", description="Live Binance and replays on one page.")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--no-browser", action="store_true", help="print the address and do not open it")
    ap.add_argument("--no-live", action="store_true", help="replays only, no connection to Binance")
    ap.add_argument("--saved", action="store_true", help="open the older saved pages instead")
    a = ap.parse_args(argv)
    if a.saved:
        return open_saved()
    try:
        server, dash = serve(a.port, not a.no_live)
    except OSError as e:
        url = f"http://127.0.0.1:{a.port}"
        if already_running(url):
            print(f"The dashboard is already running: {url}")
            if not a.no_browser:
                webbrowser.open(url)
            return 0
        print(f"Port {a.port} is not free ({e}).")
        print(f"Use another one: python -m triage dashboard --port {a.port + 1}")
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Dashboard: {url}", flush=True)
    print("Live needs about 5 minutes to warm up. Keep this window open. Press Ctrl+C to stop.", flush=True)
    if not a.no_browser and not webbrowser.open(url):
        print("No browser could be started. Open the address above by hand.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        dash.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
