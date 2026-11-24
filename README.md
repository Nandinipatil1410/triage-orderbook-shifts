# TRIAGE — order book forecasting under regime shifts

Team Anvesha (TM-B147F5B2A72) · Perceptron Hackathon 2026 · Theme 3, Problem 4.
A 1-second-ahead mid-price direction forecaster for Binance BTCUSDT perpetual futures
that checks *what changed* (inputs vs. model) before choosing the cheapest fix.

## Status (2026-11-24)

| Component | State |
|---|---|
| Live recorder (diff-depth 100 ms + aggTrade, snapshot sync, gap checks, hourly parts, crash-safe) | **done**, recording since 2026-11-24 07:46 UTC |
| Raw-data audit (`inspect_raw`) | done |
| Historical data (Tardis free days, Binance trades/klines) | not started |
| Replay → features → models → checks → L0–L3 → gate → dashboard | not started |

## Setup (Windows, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt   # exact versions: requirements.lock.txt
.\.venv\Scripts\python -m pytest -q tests
```

## Recorder

```powershell
powershell -ExecutionPolicy Bypass -File scripts\record.ps1     # auto-restart, keeps PC awake; Ctrl+C to stop
.\.venv\Scripts\python -m triage.recorder --minutes 10           # short test run
.\.venv\Scripts\python -m triage.inspect_raw                     # hours recorded, valid-book hours, gaps
```

* Output: `data/raw/BTCUSDT/<UTC day>/<session>_p<NNNN>.jsonl.gz`, one line per message
  `{"t": local receive ns, "c": depth|trade|tradebf|snap|meta, "d": raw payload}`.
* Live status: `data/raw/status.json` (refreshed every 10 s).
* Each run = new session = new files. Parts rotate on the UTC hour and start with a fresh
  REST snapshot, so every part replays on its own.
* Order book sync follows Binance's futures rules (`triage/book.py`): drop `u < lastUpdateId`,
  first event must straddle the snapshot, then `pu` must equal the previous `u`; otherwise a
  `meta gap` is written and the book is re-seeded. Replay excludes gap periods.
* Missed aggTrades after a reconnect are backfilled over REST (`tradebf`).
* gzip sync-flush every 5 s: a crash/power cut loses ≤ ~5 s (tested with a hard kill).
* Binance routes (checked 2026-11-24): depth on `/public`, aggTrade on `/market`.
* Measured footprint: ~21 MB per hour (~0.5 GB/day). Recorder stops cleanly below 2 GB free disk.
* Laptop clock was 1.3 s behind Binance on 2026-11-24; event timing uses exchange time `E`/`T`.

### Cloud recorder
For 24/7 recording, the same recorder runs as a systemd service on an Azure for Students VM in
Central India: see [docs/cloud_vm.md](docs/cloud_vm.md) (`scripts/vm/deploy.ps1`, `scripts/pull_from_vm.py`).

## Event recording schedule (US Eastern = UTC−5 in December; IST = UTC+5:30)

| Event | Release (ET) | Release (IST) | Record window (IST) |
|---|---|---|---|
| FOMC statement + SEP (Dec 8–9 meeting) | Wed Dec 9, 14:00 (presser 14:30) | Thu Dec 10, 00:30 (presser 01:00) | Dec 9 22:30 → Dec 10 03:30 |
| US CPI (November data) | Thu Dec 10, 08:30 | Thu Dec 10, 19:00 | Dec 10 17:00 → 22:00 |

The two windows are ~13 h apart, so the simplest plan is to record continuously from
Dec 9 ~22:00 IST to Dec 10 ~22:30 IST (~0.5 GB). Missed period (Oct 31 → Nov 24) is covered with
historical data (Tardis free days incl. 2026-11-01 and 2026-12-01; Binance public aggTrades and
1 s klines for the Nov 10 CPI release, 19:00 IST).
