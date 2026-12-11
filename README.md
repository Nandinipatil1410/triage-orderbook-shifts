# TRIAGE — order book forecasting under regime shifts

Team Anvesha (TM-B147F5B2A72).
A 1-second-ahead mid-price direction forecaster for Binance BTCUSDT perpetual futures
that checks *what changed* (inputs vs. model) before choosing the cheapest fix.

**© 2026 Team Anvesha. All rights reserved.** This repository is public only so the competition
judges can evaluate it. No licence is granted: do not copy, modify or reuse any part of it. See [LICENSE](LICENSE).

## Status (2026-11-24)

| Component | State |
|---|---|
| Live recorder (diff-depth 100 ms + aggTrade, snapshot sync, gap checks, hourly parts, crash-safe) | **done**, laptop sessions since 2026-11-24 07:46 UTC |
| Raw-data audit (`inspect_raw`), book check vs Binance top-10 | done |
| Historical data (13 Tardis free days 2025-11-01 … 2026-11-01) | done |
| Replay → 100 ms grid → 20 features → labels; streaming feature version for the live path | done |
| Baselines (prior / logistic / LightGBM), frozen-vs-fresh pilot, latency incl. whole fast path | done |
| Checks (KS, surprise + ADWIN), fixes L1–L3, shadow gate, stream simulator | done |
| Development episodes + tuning; held-out evaluation of H1–H3 (28 episodes) | done (`results/RESULTS.md`) |
| Replay dashboard | done (`results/dashboard/`) |
| River ARF baseline, real CPI/FOMC episode (Dec 9–10), stretch goals | to do |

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

### Cloud recorder (prepared, not in use)
Scripts for running the recorder as a systemd service on a cloud VM are in
[docs/cloud_vm.md](docs/cloud_vm.md). No free VM was available to the team (Oracle needs a card; Azure for
Students did not accept our college email), so recording runs in laptop sessions.

## Data pipeline

```powershell
.\.venv\Scripts\python -m triage.replay                          # data/raw -> data/grid/live/<session>.feather
.\.venv\Scripts\python -m triage.tardis all --from 2026-11 --to 2026-11   # download + grid Tardis free day(s)
.\.venv\Scripts\python -m triage.build_features --label-stats    # -> data/features/<source>/*.feather
.\.venv\Scripts\python -m triage.validate_book --seconds 120     # our book vs Binance top-10 stream
```

* **Grid** (`triage/grid.py`): one row per 100 ms (exchange time): top-10 prices/quantities after all
  updates up to that instant + taker buy/sell volume in the last 100 ms. Rows exist only where the book is
  valid; a jump in time = a gap, and no feature or label window crosses a gap.
* **Features** (`triage/features.py`, past data only): spread, best-level queue imbalance, depth imbalance
  (top 5/10), depth, microprice offset, order-flow imbalance (Cont–Kukanov–Stoikov) over 1/5/30 s,
  trade flow over 1/5/30 s, trade volume, returns over 1/5/30 s, volatility (30 s, 5 min), update rate.
* **Label**: mid-price 1 s ahead vs now: up / flat / down, flat band = `k` × recent 1-s volatility (`config`).
* Storage is Feather (zstd): this PC's application-control policy blocks pyarrow's Parquet DLL.

## Experiments
```powershell
.\.venv\Scripts\python -m triage.experiments.baselines_pilot   # baselines + pilot -> results/
.\.venv\Scripts\python -m triage.experiments.latency           # timings -> results/latency.json
.\.venv\Scripts\python -m triage.experiments.injected          # shifts x policies -> results/injected/
.\.venv\Scripts\python -m triage.experiments.latency_fastpath  # whole fast path on live data
.\.venv\Scripts\python -m triage.experiments.tune_dev          # tuning comparison, development episodes only
.\.venv\Scripts\python -m triage.experiments.heldout --workers 1   # held-out H1-H3 (protocol: docs/heldout_protocol.md)
.\.venv\Scripts\python -m triage.experiments.figures           # -> results/figures/
```
Every number in `results/RESULTS.md` names the command and data window it came from. Run heavy experiments
with one worker while the recorder is running (parallel runs grew the page file and stopped the recorder
on low disk once).

## Replay dashboard
![TRIAGE replay of an injected covariate shift](results/figures/demo_covariate_splice.gif)

```powershell
.\.venv\Scripts\python -m triage.dashboard.build             # -> results/dashboard/<episode>.html
start results\dashboard\covariate_splice.html
.\.venv\Scripts\python -m triage.experiments.demo_gif        # animated GIF of the same episode
```
One self-contained HTML file per injected episode (no server or internet needed). It replays the stream
second by second (play / pause, 10–120× speed, scrubber, jump to the shift) and shows: the model in use,
the last action, both checks (KS input alarm and surprise vs τ), extra error of TRIAGE vs a never-updated
model, the KS heat strip per feature, live up/flat/down probabilities, price, and a plain-English log of
every alarm, candidate fix, gate decision and promotion. Built from `results/injected/` (run
`triage.experiments.injected` first).

## Event recording schedule (US Eastern = UTC−5 in December; IST = UTC+5:30)

| Event | Release (ET) | Release (IST) | Record window (IST) |
|---|---|---|---|
| FOMC statement + SEP (Dec 8–9 meeting) | Wed Dec 9, 14:00 (presser 14:30) | Thu Dec 10, 00:30 (presser 01:00) | Dec 9 22:30 → Dec 10 03:30 |
| US CPI (November data) | Thu Dec 10, 08:30 | Thu Dec 10, 19:00 | Dec 10 17:00 → 22:00 |

The two windows are ~13 h apart, so the simplest plan is to record continuously from
Dec 9 ~22:00 IST to Dec 10 ~22:30 IST (~0.5 GB). Missed period (Oct 31 → Nov 24) is covered with
historical data (Tardis free days incl. 2026-11-01 and 2026-12-01; Binance public aggTrades and
1 s klines for the Nov 10 CPI release, 19:00 IST).
