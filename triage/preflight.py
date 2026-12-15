"""One command before a demo: is this laptop ready to run TRIAGE?

    python -m triage check            # about 15 seconds
    python -m triage check --live     # also tries the Binance connection (up to a minute)

It loads the libraries, models, calibration and recordings the demo uses, checks power, disk and
memory, replays the CPI release and compares every event with the saved evaluation, and times real
messages for a few seconds. It ends with READY or with the list of things to fix.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from triage.paths import INSTALLED

P99_TARGET_MS = 2.0
NEEDED = ("numpy", "lightgbm", "yaml", "sortedcontainers")
FOR_LIVE = ("aiohttp", "websockets")


class Report:
    def __init__(self, out=None) -> None:
        self.out, self.fails, self.warns = out or sys.stdout, [], []

    def _line(self, tag: str, text: str) -> None:
        self.out.write(f"  {tag:<5} {text}\n")
        self.out.flush()

    def ok(self, text: str) -> None:
        self._line("ok", text)

    def warn(self, text: str) -> None:
        self.warns.append(text)
        self._line("WARN", text)

    def fail(self, text: str) -> None:
        self.fails.append(text)
        self._line("FAIL", text)


def check_libraries(r: Report) -> bool:
    good = True
    for name in NEEDED + FOR_LIVE:
        try:
            importlib.import_module(name)
        except (ImportError, OSError) as e:    # OSError: a system library is missing or blocked
            hint = " (blocked by Windows Smart App Control)" if "policy" in str(e).lower() else ""
            if name == "lightgbm" and "omp" in str(e).lower():
                hint = (" (run: brew install libomp)" if sys.platform == "darwin"
                        else " (run: sudo apt install libgomp1)")
            if name in NEEDED:
                good = False
                r.fail(f"library {name} does not load{hint}: {e}")
            else:
                r.warn(f"library {name} does not load{hint}; only --live needs it")
    if good:
        r.ok("libraries load")
    return good


def check_files(r: Report) -> bool:
    from triage.demo_assets import MODEL_DAYS, STORIES, load_setup, load_story
    from triage.live_demo import CALM_PARTS, FOMC_PARTS
    good = True
    for day in MODEL_DAYS:
        try:
            s = load_setup(day)
            s.champion(), s.stressed()
            r.ok(f"model and calibration of {day}")
        except Exception as e:  # noqa: BLE001
            good = False
            r.fail(f"model of {day}: {e}")
    for name in STORIES:
        try:
            load_story(name)
            r.ok(f"event data '{name}'")
        except Exception as e:  # noqa: BLE001
            good = False
            r.fail(f"event data '{name}': {e}")
    for label, parts in (("FOMC", FOMC_PARTS), ("quiet night", CALM_PARTS)):
        gone = [p for p in parts if not Path(p).exists()]
        if gone:
            good = False
            r.fail(f"{label} recording: {gone[0]} is missing")
        else:
            r.ok(f"{label} recording ({sum(Path(p).stat().st_size for p in parts) / 1e6:.0f} MB)")
    return good


def power_status() -> tuple[bool, int] | None:
    """(on mains, battery percent) on Windows, None elsewhere."""
    if os.name != "nt":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                    ("reserved", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    st = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)) or st.ac > 1:
        return None
    return st.ac == 1, int(st.percent)


def free_memory_gb() -> float | None:
    if os.name != "nt":
        return None

    class Mem(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "pt", "pf", "vt", "vf", "ve")]
    m = Mem()
    m.size = ctypes.sizeof(Mem)
    return m.free / 1e9 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def busy_cpu_percent(seconds: float = 2.0) -> float | None:
    """CPU used by every other program while we sleep, in percent of one core."""
    if os.name != "nt":
        return None

    def read() -> tuple[int, int]:
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        total = kernel.value + user.value      # kernel time includes idle time
        return total - idle.value, total
    busy0, total0 = read()
    time.sleep(seconds)
    busy1, total1 = read()
    return round(100.0 * (busy1 - busy0) / max(total1 - total0, 1) * (os.cpu_count() or 1), 0)


def check_machine(r: Report) -> None:
    p = power_status()
    if p is not None:
        if p[0]:
            r.ok(f"on mains power (battery {p[1]}%)")
        else:
            r.warn(f"on battery ({p[1]}%): plug in, forecasts take about twice as long on battery")
    cpu = busy_cpu_percent()
    if cpu is not None:
        (r.ok if cpu < 100 else r.warn)(f"other programs use {cpu:.0f}% of one CPU core"
                                        + ("" if cpu < 100 else ": close what you do not need"))
    gb = shutil.disk_usage(".").free / 1e9
    (r.ok if gb > 2 else r.warn)(f"{gb:.1f} GB of disk free")
    mem = free_memory_gb()
    if mem is not None:
        (r.ok if mem > 1.5 else r.warn)(f"{mem:.1f} GB of memory free"
                                        + ("" if mem > 1.5 else ": close other programs"))


def same_events(new: list[dict], saved: list[dict]) -> bool:
    """Every event of `new` matches the saved evaluation log (extra keys in `new` are allowed)."""
    def same(a, b) -> bool:
        if isinstance(b, float) or isinstance(a, float):
            return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))
        return a == b
    return len(new) <= len(saved) and all(
        k in e and same(e[k], v) for e, old in zip(new, saved) for k, v in old.items())


def check_decisions(r: Report, name: str = "cpi") -> None:
    """Replay a real release; every alarm, fix and gate decision must equal the saved evaluation."""
    from triage.demo_assets import EVENT_LOGS, STORIES
    from triage.live_demo import run_story
    t = time.perf_counter()
    with open(os.devnull, "w") as null:
        ev = run_story(name, speed=0, quiet=True, out=null)["events"]
    log_file = EVENT_LOGS / STORIES[name].saved_run / "triage_v4_combined_events.json"
    saved = json.loads(log_file.read_text("utf-8"))["events"]
    end = ev[-1]["second"] if ev else 0
    if ev and same_events(ev, saved) and len(ev) >= sum(e["second"] < end for e in saved):
        r.ok(f"'{name}' replay: all {len(ev)} events equal the saved evaluation ({time.perf_counter() - t:.0f} s)")
    elif platform.machine().lower() in ("amd64", "x86_64"):
        r.fail(f"'{name}' replay differs from the saved evaluation")
    else:                                      # other chips round differently in the last digits
        r.warn(f"'{name}' replay differs from the saved evaluation, which ran on an x86-64 chip")


def check_speed(r: Report) -> None:
    from triage.live_demo import bench
    with open(os.devnull, "w") as null:
        res = bench(minutes=3, out=null)
    m = res["message"]
    text = f"speed: raw message to forecast p50 {m['p50_ms']:.2f} ms, p99 {m['p99_ms']:.2f} ms"
    if m["p99_ms"] <= P99_TARGET_MS:
        r.ok(text)
    else:
        r.warn(text + f", over the {P99_TARGET_MS:.0f} ms target: plug in and close other programs")


def check_live(r: Report) -> None:
    from triage.demo_assets import load_config
    from triage.live_feed import FeedError, LiveFeed
    feed = LiveFeed(load_config()["recorder"]).start()
    t = time.perf_counter()
    try:
        feed.wait_until_synced()
        r.ok(f"Binance order book in sync after {time.perf_counter() - t:.0f} s")
    except FeedError as e:
        r.warn(f"Binance: {e}. Use the recorded demos")
    finally:
        feed.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="triage check", description="Check that the demo will run on this laptop.")
    ap.add_argument("--live", action="store_true", help="also try the Binance connection")
    a = ap.parse_args(argv)
    r = Report()
    print("TRIAGE preflight")
    if check_libraries(r):
        files = check_files(r)
        check_machine(r)
        if files:
            check_decisions(r)
            check_speed(r)
        if a.live:
            check_live(r)
    print()
    if r.fails:
        print(f"NOT READY. {len(r.fails)} thing{'s' if len(r.fails) > 1 else ''} to fix:")
        for t in r.fails:
            print(f"  {t}")
        if not INSTALLED:
            print("Missing demo files are built by: python -m triage.demo_assets")
        return 1
    print("READY" + (f", with {len(r.warns)} warning{'s' if len(r.warns) > 1 else ''} above" if r.warns else "")
          + ". Start with: python -m triage demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
