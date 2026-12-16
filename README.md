# TRIAGE — order book forecasting under regime shifts

Team Anvesha (TM-B147F5B2A72).
A 1-second-ahead mid-price direction forecaster for Binance BTCUSDT perpetual futures
that checks *what changed* (inputs vs. model) before choosing the cheapest fix.

**© 2026 Team Anvesha. All rights reserved.** This repository is public only so the competition
judges can evaluate it. No licence is granted: do not copy, modify or reuse any part of it. See [LICENSE](LICENSE).

## What changed in 4.1 (16 December 2026)

The historical **v4** policy led frozen, scheduled, online SGD and adaptive forest on one-hour
log loss in **28 of 28 runs across 14 dates**, and in **21 of 28** over ten minutes. The
three-slot shield alone scored better than the full system in four hours. Historical processing
p99 was 1.76 ms on quiet data and 3.23 ms during 31 recorded FOMC minutes, above the 2 ms
target. These timings exclude network transit and queueing. All eight jobs-report trading
simulations lost after fees. The dashboard and recorded stories show v4 evidence.

New live sessions use `Policy.hardened()`. For the changes, reproducible development checks
and limitations, see [the 4.1 notes](docs/RELEASE_4_1.md). The event scores above have
not been remeasured for 4.1. The in-memory stream has no disk quota. A failed connection
stops with a reason. Use `python -m triage demo` to start an explicitly recorded replay.

## Historical v4 status (11 December 2026)

| Component | State |
|---|---|
| Live recorder (diff-depth 100 ms + aggTrade, snapshot sync, gap checks, hourly parts, crash-safe) | **done**, 45.2 h valid book across 13 sessions, 0 sequence gaps |
| Raw-data audit (`inspect_raw`), book check vs Binance top-10 (30/30) & CryptoHFTData overlap (0 diffs) | **done** |
| Historical data (14 Tardis free days 2025-11-01 … 2026-12-01 + CryptoHFTData Binance events + Bybit cross-exchange) | **done** |
| Hot-path engineering (`OrderBook(hot_bps=5, prune_bps=200)` + buffered `StreamingFeatures.update_into` + `FixedShareBank.predict_one`) | **done**, 0 book mismatches; raw message to forecast with all 4 forecasters: p99 **1.76 ms** in a quiet hour, **3.23 ms** in 31 timed FOMC minutes (target 2 ms); 4-head inference **6.6× faster** than ARF |
| Baselines (prior / logistic / LightGBM / fixed Welford `OnlineSGDADWIN` / ARF-style `AdaptiveForestADWIN`) | **done** |
| TRIAGE v4 (`Policy.v4_hedge()`): Fixed-Share 4-head bank (`Calm/Stressed/Adapted/Defensive`) + anti-anesthesia raw/calibrated surprise & skill + champion-ref family KS + fair shadow gate + causal L1+ guard | **done** (`triage/experts.py`, `checks.py`, `adapt.py`, `stream.py`) |
| One-shot sacred evaluation across all 4 suites (28 held-out post-diag v4 alongside untouched pre-reg v2, `v3_unseen`, 6 Binance events + fresh Dec 1 champ, Bybit Dec 9–10) + causal MM/Taker trading eval | **done** (`results/v4/sacred/`, `results/RESULTS.md` §§14–17) |
| Self-contained TRIAGE v4 replay dashboards (6 real Binance events + 4 synthetic shifts incl. transient recovery) & finals figures | **done** (`results/dashboard/`, `results/v4/figures/`) |

## Install with pip (Windows, macOS, Linux)

Needs 64-bit Python 3.11 or newer. The package carries the models, the demo recordings and the dashboards, so
it runs offline from any folder.

```
python -m pip install triage_lob-4.1.4-py3-none-any.whl
python -m triage check            # files, power, speed, and a replay that must equal the evaluation
python -m triage check --live     # full checks plus Binance depth, trades and REST snapshot
python -m triage check --live-only  # retry just the Binance connection
python -m triage demo             # FOMC decision, from our own raw recording (about 1 minute)
python -m triage demo --story cpi      # US CPI, 10 Dec: the gate refuses a model with a better score
python -m triage demo --story cpi-nov  # US CPI, 10 Nov: the gate accepts a new model
python -m triage demo --flip      # a quiet night, then up and down swap meaning
python -m triage live             # Binance right now (needs internet, 5 minute warm-up)
python -m triage dashboard        # one page in the browser: switch between Binance live and replay
```
A shorter `triage check`, `triage demo` and so on also works where the system allows it. Windows Smart App
Control blocks the small `triage.exe` that pip creates, and there `python -m triage` is the way to start it.

* **macOS:** LightGBM needs OpenMP once: `brew install libomp`.
* **Linux:** if LightGBM reports a missing `libgomp`, run `sudo apt install libgomp1`.
* **Windows on ARM:** install the normal 64-bit (x64) Python, because LightGBM has no ARM build for Windows.
* **Phones and tablets:** no Python, but the files in `results/dashboard/` open in any browser.

The v4 release was tested on Windows 11 (Python 3.11, 3.12, 3.14) and Ubuntu 24.04 (Python 3.12): all three event replays gave the
same events as the saved evaluation. For macOS we checked that every dependency has a build, but have not run it.

The full check runs an offline CPI replay before it contacts Binance. Let that check finish.
Ctrl+C cancels it. If the WebSocket handshake times out, use `python -m triage check --live-only`
to retry on a working network. A successful connection check closes its feed. Start
`python -m triage live` separately and allow five continuous minutes for warm-up. The
`--minutes` limit in live mode includes this warm-up. Use `python -m triage demo` for a recorded
replay if live access is unavailable.

Build the wheel from this repository (the result is `dist/triage_lob-4.1.4-py3-none-any.whl`, 71 MB):

```powershell
.\.venv\Scripts\python -m triage.demo_assets              # once: cuts the demo files out of our recordings
.\.venv\Scripts\python -m pip wheel . --no-deps -w dist
```

### How the demo works
The recorded demo runs the v4 policy and saved calibration through `triage.stream.simulate`. It computes
forecasts, alarms, repairs and gate decisions during playback, at 20 times real speed
(`--speed` changes that). `triage/live_engine.py` turns raw exchange messages into the same 100 ms ticks,
features and labels as the offline pipeline, and `tests/test_live_engine.py` checks that they are equal. The
`--story` runs start from the evaluated 100 ms rows, because our own recorder missed the minute of the CPI release.

One known difference: a trade that arrives after its 100 ms tick has closed is counted in the next tick, where
the offline pipeline puts it in its own tick. The parity tests compare equivalent inputs. Different sources and late trades can change the forecasts.

## Setup from source (Windows, Python 3.11)

Needed for the experiments, the data pipeline and the tests.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt   # exact versions: requirements.lock.txt
.\.venv\Scripts\python -m pytest -q tests
.\.venv\Scripts\python -m triage demo                       # the same commands work here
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
.\.venv\Scripts\python -m triage.experiments.baselines_pilot     # baselines + pilot -> results/
.\.venv\Scripts\python -m triage.experiments.latency             # timings -> results/latency.json
.\.venv\Scripts\python -m triage.experiments.injected            # shifts x policies -> results/injected/
.\.venv\Scripts\python -m triage.experiments.latency_fastpath    # whole fast path on live data (two-tier book)
.\.venv\Scripts\python -m triage.experiments.tune_dev            # tuning comparison, development episodes only
.\.venv\Scripts\python -m triage.experiments.heldout --workers 1 # held-out H1-H3 (protocol: docs/heldout_protocol.md)
.\.venv\Scripts\python -m triage.experiments.real_event_binance  # 6 real Binance events (CPI, FOMC, Dec crash)
.\.venv\Scripts\python -m triage.experiments.selective           # selective prediction & abstention (low_trust + entropy)
.\.venv\Scripts\python -m triage.experiments.online_compare      # OnlineSGDADWIN + AdaptiveForestADWIN streaming baselines
.\.venv\Scripts\python -m triage.experiments.v3_unseen           # TRIAGE v3 strictly on unseen Dec 1 + Nov 21 data
.\.venv\Scripts\python -m triage.experiments.real_event_bybit_dec # Bybit Dec 9 FOMC + Dec 10 CPI cross-exchange check
.\.venv\Scripts\python -m triage.experiments.latency_v4            # v4 hot-path + concurrent-L3 + 4-head + ARF latency
.\.venv\Scripts\python -m triage.experiments.v4_dev_batch2         # dev-only v4 (eta, alpha) tuning & 3-way ablation
.\.venv\Scripts\python -m triage.experiments.v4_sacred_eval --suite all # one-shot sacred eval (all 4 suites + trading eval)
.\.venv\Scripts\python -m triage.experiments.figures               # -> results/figures/
.\.venv\Scripts\python -m triage.experiments.figures_v4            # -> results/v4/figures/
```
Every number in `results/RESULTS.md` names the command and data window it came from. Run heavy experiments
with one worker while the recorder is running (parallel runs grew the page file and stopped the recorder
on low disk once).

## Dashboard: live and replay

```powershell
.\.venv\Scripts\python -m triage dashboard               # opens http://127.0.0.1:8787, Ctrl+C stops it
```
One page with a Live and a Replay button.

* **Live** reads Binance BTCUSDT right now (public data, nothing is traded or stored). It needs five minutes of order
  book history before the first forecast. The warm-up starts with the dashboard and goes on while you watch a replay.
* **Replay** plays the Fed decision of 9 December from our raw recording, or the inflation reports of 10 November and
  10 December, at 10x, 20x or 40x. It works without internet. The decisions are the same as in `triage demo`.
  All three are prepared in the background during the first half minute. After that each one starts at once.

The page shows the price, how much weight each of the four forecasters has, the forecast for the next second, whether
to trust it, and a list of decisions. If Binance cannot be reached the page says so and keeps trying.
The server answers this computer only.

## Saved replay pages
![TRIAGE replay of an injected covariate shift](results/figures/demo_covariate_splice.gif)

```powershell
.\.venv\Scripts\python -m triage.dashboard.build             # -> results/dashboard/*.html (injected + real Binance events)
.\.venv\Scripts\python -m triage dashboard --saved       # opens them, no engine running
.\.venv\Scripts\python -m triage.experiments.demo_gif        # animated GIF of the same episode
```
One self-contained HTML file per episode (no server or internet needed), showcasing **TRIAGE v4** across 6 real
Binance event replays (Dec 9 FOMC & Dec 10 CPI with both fresh 8–9 d and 38–39 d champions, Nov 10 CPI, Dec 3 crash)
and 4 synthetic regime-shift replays (covariate splice, concept inversion, prior shift, and transient 10-min spike with
Calm weight recovery). It replays second by second (play / pause, 10–120× speed, scrubber, jump to t0) and
shows: live Fixed-Share 4-head weights (`Calm / Stressed / Adapted / Defensive`), calibrated vs raw booster surprise
and `low_trust` triggers, feature-family KS heatmaps, cumulative passive Market-Maker adverse-selection bps saved vs
frozen, live up/flat/down probabilities, mid-price, and a plain-English event log.

## Event recording schedule (US Eastern = UTC−5 in December; IST = UTC+5:30)

| Event | Release (ET) | Release (IST) | Record window (IST) |
|---|---|---|---|
| FOMC statement + SEP (Dec 8–9 meeting) | Wed Dec 9, 14:00 (presser 14:30) | Thu Dec 10, 00:30 (presser 01:00) | Dec 9 22:30 → Dec 10 03:30 |
| US CPI (November data) | Thu Dec 10, 08:30 | Thu Dec 10, 19:00 | Dec 10 17:00 → 22:00 |

The two windows are ~13 h apart, so the simplest plan is to record continuously from
Dec 9 ~22:00 IST to Dec 10 ~22:30 IST (~0.5 GB). Missed period (Oct 31 → Nov 24) is covered with
historical data (Tardis free days incl. 2026-11-01 and 2026-12-01; Binance public aggTrades and
1 s klines for the Nov 10 CPI release, 19:00 IST).
