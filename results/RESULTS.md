# Results log

Every number here comes from a script that ran; script, data window and date are given.
Machine: Windows laptop, AMD CPU, Python 3.11.9, seed 42, `config/default.yaml`.

## 1. Data (2026-11-24)
* Live recording (`python -m triage.inspect_raw`, 2026-11-24 10:56 UTC): 2 sessions, **2.65 h of valid book**
  (2.96 h spanned), 0 sequence gaps, 23 reconnects (all resynced), ~27.5 MB/h. Lost: 09:32–09:53 UTC (laptop
  network/sleep) and 10:39–10:51 UTC (recorder stopped itself on low disk during an experiment run).
* Tardis free days 2025-11-01 … 2026-11-01 (13 days), Binance BTCUSDT perpetual, top-10 book + trades,
  each turned into a 100 ms grid of 24.0 h (`python -m triage.tardis all --from 2025-11 --to 2026-11`).
* Share of 100 ms points where the mid-price is unchanged 1 s later: **52% to 94%** depending on the day
  (`results/feature_build_report.json`). "Flat" dominates, as the proposal's risk table expected.
* Book reconstruction vs Binance's own top-10 stream: 30/30 aligned comparisons identical
  (`python -m triage.validate_book --seconds 120`, 2026-11-24).

## 2. Baselines (`python -m triage.experiments.baselines_pilot` → `results/baselines.csv`)
Per day: train first 60%, validate next 20%, test last 20% (~4.7 h), 5-min purge gaps.
Averages over the 13 test blocks:

| model | log loss | macro-F1 | recall down / flat / up |
|---|---|---|---|
| prior (class frequencies) | 0.581 | – | – |
| logistic regression | 0.494 | 0.425 | 0.64 / 0.53 / 0.64 |
| LightGBM (15 leaves, early-stopped) | **0.488** | 0.394 | 0.68 / 0.45 / 0.68 |

* LightGBM cuts log loss by **17.6%** vs the prior on average; it beats logistic regression on **10 of 13
  days**, but only by **1.1%** on average. Its probabilities are better; with the current decision rule
  (prior-adjusted argmax) its macro-F1 is lower. The decision rule is not tuned yet.

## 3. Pilot: does a frozen model degrade? (same script → `results/pilot_summary.json`)
LightGBM trained on one free day predicts the test block of the next free day (~1 month later),
compared with a "fresh" LightGBM trained on that day's own first 60%.

* Extra log loss is **positive and significant on 10 of 12 month-pairs** (95% 1-min block-bootstrap CI
  above 0); one pair is ~0 (Sep→Oct) and one is slightly negative (May→Jun).
* The frozen model loses a median **~20% of the fresh model's gain over the prior**; worst **57%**
  (Dec 1 → Jan 1). Across all 156 day-pairs, extra loss > 0 in **91%**.
* Largest losses come when moving between busy and quiet days (e.g. Monday → New Year's Day holiday,
  Saturday → Tuesday). Conclusion: real regime differences do hurt a frozen model, so the shift
  experiments are not limited to synthetic injections. Figure: `results/figures/pilot_frozen_vs_fresh.png`.

## 4. Timing (`python -m triage.experiments.latency` → `results/latency.json`, 1 CPU thread)
| operation | measured (2026-11-24 baseline) | measured (2026-12-11 optimised) | proposal target |
|---|---|---|---|
| one LightGBM prediction (model only) | p50 0.08 ms, p99 0.20 ms | p50 0.07 ms, **p99 0.22 ms** | p99 <= 2 ms ✓ |
| **whole fast path** on recorded live data: JSON parse + book update + top-10 + 20 streaming features + LightGBM probabilities | p50 0.36 ms, p99 2.02 ms, p99.9 3.30 ms | p50 **0.26 ms**, **p99 1.27 ms**, p99.9 2.09 ms | p99 <= 2 ms **✓** |
| one logistic prediction (sklearn) | p50 0.38 ms, p99 0.77 ms | p50 0.32 ms, p99 0.69 ms | – |
| L1 temperature fit, 10 min (6,000 rows) | 8.9 ms p50 (scipy) | **0.96 ms p50** (Newton-Raphson) | "under 1 ms" **✓** |
| L1+ affine fit (T + class bias), 10 min | – | **1.74 ms p50** (3x3 Newton) | slow path ✓ |
| L2 leaf refit (decay 0.9), 10 / 30 min | 0.14 s / 0.41 s | **0.11 s / 0.30 s** | "seconds" ✓ |
| L3 full retrain on 2 h (1 thread) | 2.7 s | **1.87 s** | "minutes" ✓ |

Fast path (`python -m triage.experiments.latency_fastpath` → `results/latency_fastpath.json`, updated 2026-12-11):
replays the same recorded hour `20261124T074619Z_p0001` (08:00–09:00 UTC, 34,836 depth messages) message by message.
Replacing the full-book `SortedDict` with an exact two-tier `OrderBook` (`triage/book.py`: O(1) dicts for all price
levels plus a tiny +/-20 bps sorted hot zone around the touch that auto-recenters with zero approximation) cut book
parse + update to p50 0.11 / p99 1.03 ms and top-10 + features + prediction to p50 0.14 / p99 0.32 ms, bringing the
whole fast path to **p99 1.27 ms** with **0 / 34,836 top-10 mismatches** vs the legacy full `SortedDict`.
Replacing `scipy.optimize.minimize_scalar` with exact 1D damped Newton-Raphson in `fit_temperature` cut L1 calibration
from 8.9 ms to **0.96 ms p50** (same optimum T = 0.885). Streaming features (`triage/stream_features.py`) equal the
batch features used in training (`tests/test_stream_features.py`, 12,000 rows across a gap, tolerance 1e-6).

## 5. Checks, fixes and gate on injected shifts — DEVELOPMENT episodes (2026-11-24)
`python -m triage.experiments.injected` → `results/injected/summary.csv` (+ per-second series and event logs).
Each stream: 20 min warm-up + 40 min pre-shift + 60 min post-shift from a test block never used in
training. "Extra" = log loss minus that of a model trained on held-out post-shift data (by construction 0
before the shift). These 4 episodes are used to **develop and tune**; final H1–H3 numbers will come from
held-out day pairs run once after tuning is frozen.

Tuning history: v1 settings ran on 2026-11-24 (one L2 candidate, decay 0.9; fixed windows). The concept
episode showed three problems, fixed the same day (v2, numbers below):
1. A false model alarm 15 min *before* the shift had its L2 candidate rejected, and that old rejection still
   forced the post-shift fix straight to L3. Now escalation memory is cleared once surprise is back under τ.
2. Fixes trained on the last 10/30 min, mostly *pre*-shift rows, so they relearned the old relationship.
   Now, when the model is flagged wrong, TRIAGE's L2/L3 train only on rows after the estimated change point
   (best split of the last 30 min of surprise), with at least 3 min (L2) / 10 min (L3). Baselines keep
   their fixed 30-min retrain window.
3. L2 with decay 0.9 keeps 90% of the old leaf values and cannot flip a relationship; a single low decay hurt
   the splice instead (0.009 → 0.032 over 60 min in a sweep). Now L2 builds two candidates (decay 0.9 and
   0.3) and the shadow gate promotes the better one if it passes.
Also: L3 caps `min_data_in_leaf` at 1/10 of its training rows (so short windows can still split); this
changes every policy that uses L3, including the scheduled / retrain-on-alarm baselines.
These were chosen on these 4 development episodes (`python -m triage.experiments.tune_dev` →
`results/tune_dev.csv`); held-out results are in section 7.

**Covariate splice (2026-08-01 → 2026-09-01)**, the MVP demo case:

| policy | extra LL first 10 min | extra LL first 60 min | model changes (pre / post) |
|---|---|---|---|
| never updated | 0.099 | 0.056 | 0 / 0 |
| scheduled retrain (30 min) | 0.073 | 0.023 | 1 / 2 |
| retrain on every alarm | 0.075 | 0.018 | 0 / 5 |
| **TRIAGE** | **0.054** (−45% vs frozen) | **0.009** (−84%) | **0 / 3** (L2, L2, L1; 0 rejected) |
| TRIAGE, raw error instead of surprise | 0.050 | 0.011 | 0 / 1 (11 candidates rejected, 1 false model alarm pre-shift) |
| TRIAGE, no gate | 0.049 | 0.009 | 0 / 4 |
| TRIAGE, every fix = L3 | 0.074 | 0.040 | 0 / 1 (3 rejected) |

* Detection: KS input alarm **300 s** after the shift, surprise alarm **120 s** after; **0 false input or
  model alarms** in the 40 pre-shift minutes. Both L2 promotions chose the decay-0.9 candidate.
  Figure: `results/figures/shift_covariate_splice.png`.

**Concept shift: up and down swapped (2026-10-01)**:

| policy | extra LL first 10 min | extra LL first 60 min | model changes (pre / post) |
|---|---|---|---|
| never updated | 0.137 | 0.100 | 0 / 0 |
| scheduled retrain (30 min) | 0.145 | 0.069 | 1 / 2 |
| retrain on every alarm | 0.124 | 0.071 | 1 / 2 |
| **TRIAGE** (v1 settings: 0.137 / 0.087) | 0.137 | **0.032** (−68% vs frozen) | 0 / 2 (L2 at +11 min, L1) |
| TRIAGE, no gate | 0.146 | 0.075 | 1 / 3 |
| TRIAGE, every fix = L3 | 0.137 | 0.042 | 0 / 1 |
| TRIAGE, raw error instead of surprise | 0.137 | 0.100 | 0 / 2 (L1 only; never sees the model is wrong) |

* The surprise alarm fires at +540 s; the L2 fix (decay-0.3 candidate, shadow log loss 0.156 → 0.110) is
  promoted at +661 s. **The first 10 minutes are not improved**: detection is the bottleneck, because
  swapping up/down only changes the ~22% non-flat outcomes and the per-second surprise is noisy. Open item.

**Other development episodes (2026-10-01):**
* *Prior (3× wider flat band)*: TRIAGE 0.0007 vs frozen 0.013 over 60 min, via L1 recalibration, which
  was triggered by a natural input change 12 min after t0 rather than by the injected label change.
* *Shuffled labels*: the reference (class frequencies) is weaker than the frozen model, so extras are
  negative; episode to be redesigned.
* A KS alarm 720 s after t0 appears in all three 2026-10-01 episodes: the inputs are unchanged there, so
  it is a natural change in that day's data, not a detection of the injected shift.
* Pre-shift false model alarms: 1 in 40 min on 2026-10-01 for most policies; 0 false KS alarms anywhere.

**Low-trust flag** (= "model wrong" state of the surprise check; share of seconds flagged, from
`results/injected/<episode>/<policy>_seconds.feather`):

| episode | policy | 40 min pre-shift | first 10 min post | 60 min post |
|---|---|---|---|---|
| covariate splice | TRIAGE | 0.000 | 0.647 | 0.128 |
| covariate splice | never updated | 0.000 | 0.892 | 0.982 |
| concept invert | TRIAGE | 0.054 | 0.105 | 0.021 |

* On the splice the flag stays off before the shift and clears once TRIAGE's fixes work; for the frozen
  model it stays on. On the concept episode it is on only briefly, matching the slow surprise detection.

## 6. Replay dashboard (2026-11-24)
`python -m triage.dashboard.build` → `results/dashboard/<episode>.html` (one self-contained file per
episode, ~0.8 MB). It replays the saved per-second series and event logs from section 5; it computes no new
numbers. Checked in a browser (light and dark) on the splice and concept-invert pages, no console errors.
Animated GIF of the splice episode (same saved series): `python -m triage.experiments.demo_gif` →
`results/figures/demo_covariate_splice.gif` (−10 … +40 min, 99 frames, 1.2 MB).

## 7. Held-out evaluation of H1–H3 (2026-11-24, run once)
Protocol fixed and committed before running: [docs/heldout_protocol.md](../docs/heldout_protocol.md)
(commit fc4d57c; settings frozen at bb6d4dd). `python -m triage.experiments.heldout` →
`results/heldout/summary.csv`, `hypotheses.json`, `events.json`, `run.log` (368 s, 3 processes).
28 episodes on the 10 days never used for tuning: 8 covariate splices (consecutive months 2025-11 → 2026-07),
10 concept inverts, 10 prior shifts. CIs: 95% bootstrap over episodes (stratified by type, 2000 resamples).

| policy | extra LL 60 min | extra LL 10 min | median recovery (s) | never recovered | model changes | needless* | false model alarms pre |
|---|---|---|---|---|---|---|---|
| never updated | 0.103 | 0.110 | 1719 | 12 | 0 | 0 | 2 |
| scheduled retrain (30 min) | 0.077 | 0.142 | 2053 | 0 | 84 | 28 | 12 |
| retrain on every alarm | 0.070 | 0.120 | 1427 | 6 | 74 | 23 | 9 |
| **TRIAGE** | **0.070** | 0.106 | **1027** | 6 | 46 | 32 | 2 |
| TRIAGE, no input check | 0.069 | 0.097 | 987 | 8 | 16 | 19 | 2 |
| TRIAGE, raw error instead of surprise | 0.078 | 0.116 | 1673 | 8 | 54 | 69 | 10 |
| TRIAGE, no gate | 0.070 | 0.101 | 1252 | 10 | 69 | 14 | 2 |
| TRIAGE, every fix = L3 | 0.074 | 0.102 | 1301 | 7 | 15 | 52 | 2 |

*needless = candidates rejected by the gate + model changes before the shift (a no-gate policy cannot
have rejections, so its count is lower by construction).

**H1 (≥30% less post-shift extra error than frozen): supported, narrowly.**
Reduction over 60 min **31.5%** (CI 18.2% … 45.6%). By type: splice 40.9% (10.5 … 68.9%),
concept invert 39.4% (20.7 … 55.9%), prior shift 5.5% (0 … 26.9%). Over the **first 10 minutes only
3.8% (−2.6 … 10.6%)**: TRIAGE does not help early.

**H2 (recovers as fast as scheduled with ≤ half the changes): not supported.**
Median recovery difference TRIAGE − scheduled = −2 s (CI −261 … +943 s), so "as fast" holds on the
median, but TRIAGE made 46 changes vs 84 (ratio **0.55**, rule was ≤ 0.50). Scheduled retraining never
failed to recover within the hour; TRIAGE failed on 6 of 28 episodes.

**H3 (surprise cuts needless retrains): not supported under the pre-set rule.**
Surprise instead of raw error cuts needless fix attempts by 1.32 per episode (CI 0.21 … 2.50; 32 vs 69
in total) and pre-shift false model alarms from 10 to 2, with lower extra error (mean difference −0.008).
But the rule also required the extra-error CI upper bound ≤ 0.005, and it is 0.011, so non-inferiority is
not shown with 28 episodes.

**What the held-out run shows (diagnosis only; no settings were changed after it):**
* *The surprise check is blind to prior shifts*: it fired after the shift on only 2 of 10 prior-shift
  episodes (and 2 of 8 splices, 8 of 10 inverts). When outcomes move toward the class the model already
  favours (more "flat"), actual loss does not rise, and ADWIN watches only upward changes. 7 of 10 prior
  shifts got no fix at all.
* *The input check adds model changes without lowering error here*: removing it gives the same 60-min
  extra (0.069 vs 0.070) with 16 instead of 46 changes. The KS check raised 12 alarms in the 40 pre-shift
  minutes across the 28 episodes (natural intraday changes), each leading to an L1 recalibration. This is
  the main reason H2's change budget was missed.
* *Retrain on every alarm reaches the same 60-min error (0.070)* with 74 changes; TRIAGE's advantage over it
  is fewer changes (46), faster median recovery (1027 vs 1427 s) and lower 10-min error (0.106 vs 0.120),
  not lower 60-min error.
* TRIAGE was worse than frozen on 2 of 28 episodes (splice 2026-06 → 07, invert 2025-11-01) and identical
  to frozen on 11 (no fix promoted).
* Any change made in response to these findings must be validated on new episodes (e.g. Tardis
  2026-12-01, the live CPI/FOMC recording), not on these 28.

## 8. Real event on a second exchange: US CPI, 10 Nov 2026 (2026-11-25, run once)

`python -m triage.bybit all 2026-11-09 2026-11-10 --delete-raw` then
`python -m triage.experiments.real_event_bybit` → `results/bybit/cpi_2026-11-10/` (summary.csv, summary.json,
per-second series). An **extra** test: the main system and sections 1–7 stay on Binance. Data: Bybit's free
public daily files for the BTCUSDT USDT perpetual (top 200 book levels about every 100 ms, plus trades),
turned into the same 100 ms grid and the same 20 features. Both days: 24.0 h, 0 sequence gaps, 0 crossed
books (`results/bybit/grid_log.json`).

Protocol written into the script before running: unchanged settings (`config/default.yaml`); champion
trained on 9 Nov exactly like the Binance champions; stream 12:30–14:30 UTC on 10 Nov (20 min warm-up,
40 min before the 13:30 release, 60 min after); no oracle exists, so each policy is compared with the
never-updated model on the same rows (negative = better), 1-minute block bootstrap 95% CI.

* The release is a clear shift: 5-minute price range 165 bps in 13:30–13:35 vs a day median of 15 bps;
  181k trades in those 5 minutes vs a median of about 4k.
* Champion (9 Nov test block): log loss 0.594 vs 0.717 for class frequencies.
* Never-updated model's log loss: 0.634 in the 40 min before, 1.108 in the first 10 min after, 1.005 over
  the hour. Class frequencies from 9 Nov score 1.069 in the first 10 min (slightly better than the model)
  and 1.01–1.25 in the later 10-min blocks (worse than the model in each).
* Input check (KS) alarmed 240 s after the release; 1 KS alarm in the 40 min before (a false alarm).
* **Surprise never alarmed.** The model's own expected loss rose with the actual loss (10-min means after
  the release: actual 1.108, expected 1.063, surprise +0.044 vs tau 0.070). Outcomes became more uncertain
  ("flat" share fell from about 0.8 to 0.45) and the model correctly became less confident, so by our own
  definition it was not wrong, only facing a harder market.

| policy (vs never updated) | first 10 min | 60 min | model changes before / after |
|---|---|---|---|
| scheduled retraining | −0.082 [−0.241, −0.003] | **+0.041** [+0.007, +0.065] | 1 / 2 (L3) |
| retrain on every alarm | −0.079 [−0.235, +0.009] | **+0.051** [+0.017, +0.080] | 2 / 3 (L3) |
| TRIAGE | +0.001 [−0.003, +0.006] | **+0.010** [+0.006, +0.015] | 1 / 2 (all L1) |
| TRIAGE, no input check | 0 | 0 | 0 / 0 |
| TRIAGE, all fixes L3 | 0 | 0 | 0 / 0 (3 rejected by the gate) |

* Over the hour **no policy beat the never-updated model**. Full retraining helped in the first 10 minutes
  but hurt over the hour (it learned the first minutes of the event, which did not last). TRIAGE's three L1
  recalibrations (one before the release, triggered by the false KS alarm, two after the KS alarm) made it
  slightly worse than doing nothing (+0.010). With the gate in front of L3, retraining candidates were
  rejected.
* Reading: on this event the right action was to keep the model, and TRIAGE's surprise check agreed;
  its input check did not, and its L1 fixes cost a little. This matches section 7 (the input check adds
  changes without lowering error). One event, so not a test of H1–H3.

## 9. Real events on Binance: 2 CPI releases, FOMC, 3-day crash (2026-12-11, run once)

`python -m triage.chd all <first UTC hour> <last UTC hour> --name <event>` (data, see `results/chd/grid_log.json`)
then `python -m triage.experiments.real_event_binance` → `results/binance_events/<event>/` (summary.csv,
summary.json, per-second series), `results/binance_events/all_events.csv`, logs `results/binance_events_run.log`
and `results/binance_events_fomc_run.log`. The main exchange again. Data: CryptoHFTData's free hourly
Binance USD-M futures files (depth updates every ~26 ms, all trades), which matched our own recorder exactly
on the hours we both have (`results/chd/overlap_check.json`). Every window used: 0 sequence breaks inside the
stream, every checkpoint snapshot identical to our rebuilt book, 0 missing trade ids. FOMC first failed the
"complete stream" check (the 18:00 UTC hour alone leaves 5 min short after the feature warm-up), so the
17:00 UTC hour was added and FOMC was run on its own; nothing else changed.

Protocol written into the script before running: unchanged settings; one champion for all events, the newest
Binance one (`lgbm_2026-11-01`, 9 days old at the November CPI, 32 to 39 days old in December); stream
t0 − 60 min to t0 + 60 min (20 min warm-up, 40 min before, 60 min after); t0 = release time for CPI (13:30 UTC)
and FOMC (19:00 UTC); for the crash, t0 = start of the first hour in each downloaded day with a high-low range
of at least 5% whose previous hour is complete (3 Dec 09:00, 4 Dec 22:00, 5 Dec 12:00 UTC; on 5 Dec the 10:00
hour was skipped because 09:14 to 10:00 is missing in the source). No oracle, so each policy is compared with
the never-updated model on the same rows (negative = better), 1-minute block bootstrap 95% CI.

| event | price range in the hour after t0 | never-updated model: 40 min before / 10 min after / 60 min after |
|---|---|---|
| CPI 10 Nov | 173 bps | 0.520 / 1.032 / 0.963 |
| CPI 10 Dec | 190 bps | 0.930 / 1.094 / 1.065 |
| FOMC 9 Dec | 352 bps | 0.868 / 1.138 / 1.124 |
| crash 3 Dec | 700 bps | 1.057 / 1.114 / 1.116 |
| crash 4 Dec | 866 bps | 1.114 / 1.131 / 1.110 |
| crash 5 Dec | 521 bps | 1.079 / 1.096 / 1.112 |

(A plain 1/3, 1/3, 1/3 guess scores 1.099. The class frequencies from the champion's training day score
0.69 to 2.20 on these streams, worse than the model in every period.)

Change in log loss over the 60 minutes after t0 vs the never-updated model (bold = 95% CI excludes 0):

| policy | CPI 10 Nov | CPI 10 Dec | FOMC 9 Dec | crash 3 Dec | crash 4 Dec | crash 5 Dec |
|---|---|---|---|---|---|---|
| scheduled retraining (every 30 min) | **+0.043** [+0.016, +0.067] | **−0.027** [−0.039, −0.017] | +0.005 [−0.011, +0.020] | **−0.039** [−0.053, −0.024] | **−0.043** [−0.052, −0.033] | **−0.053** [−0.066, −0.042] |
| retrain on every alarm | +0.010 [−0.014, +0.026] | −0.005 [−0.015, +0.007] | **−0.029** [−0.040, −0.022] | **−0.035** [−0.044, −0.025] | **−0.027** [−0.038, −0.017] | **−0.047** [−0.057, −0.037] |
| TRIAGE | **−0.030** [−0.037, −0.022] | **−0.027** [−0.038, −0.018] | **−0.038** [−0.044, −0.031] | **−0.037** [−0.048, −0.027] | **−0.015** [−0.022, −0.009] | **−0.025** [−0.030, −0.020] |
| TRIAGE, no input check | **−0.013** [−0.020, −0.005] | **−0.006** [−0.012, −0.001] | 0 | 0 | 0 | **−0.019** [−0.027, −0.011] |
| TRIAGE, raw error instead of surprise | 0 | 0 | **−0.046** [−0.052, −0.039] | **−0.037** [−0.047, −0.027] | **−0.015** [−0.022, −0.009] | **−0.025** [−0.030, −0.020] |
| TRIAGE, all fixes L3 | **+0.053** [+0.035, +0.073] | 0 | 0 | 0 | 0 | **−0.016** [−0.024, −0.008] |

(TRIAGE without the gate gave identical results to TRIAGE in all six events, so it is not shown.)

First 10 minutes after t0: TRIAGE −0.035 [−0.042, −0.025] on FOMC and −0.016 [−0.031, −0.009] on 5 Dec;
CI includes 0 on both CPIs; exactly 0 on 3 and 4 Dec (no change yet). Scheduled retraining: −0.036 to −0.066
on the Dec CPI and the three crash days, but **+0.053** [+0.004, +0.095] (worse) on FOMC.

* **TRIAGE was better than the never-updated model over the hour in all 6 events.** No other policy was:
  scheduled retraining and retrain-on-every-alarm 4 of 6 each (scheduled was clearly worse on the Nov CPI);
  the TRIAGE variants 1 to 4 of 6.
* **On the three crash days, plain retraining helped more than TRIAGE** (scheduled −0.039 to −0.053 vs
  TRIAGE −0.015 to −0.037; on 4 and 5 Dec the CIs do not overlap). TRIAGE only recalibrated (all its 20
  changes over the six events were L1; it never reached L2 or L3), and in a market that keeps moving for
  hours a full retrain on recent data was the better fix. On the releases TRIAGE beat or tied every baseline (on FOMC its raw-error variant did better still).
* The size of all of this is small next to the level: in the crash hours even the best policy stays near the
  1/3 guess (1.06 to 1.08 vs 1.099), and the never-updated model is slightly worse than that guess (1.11 to
  1.12). A 1-second direction model has little skill in these hours whatever we do.
* Input check (KS) alarmed 240 s (both CPIs), 300 s (FOMC), 600 s (3 Dec), 1920 s (4 Dec) and 1680 s (5 Dec)
  after t0. The late ones fit the data: the lead-in hours of 4 and 5 Dec were already turbulent (2.2% to
  3.5% hourly ranges), and KS compares the last 5 min with the 10 min before. 1 false KS alarm in the 40 min
  before in 3 of 6 events (Nov CPI, FOMC, 5 Dec), each followed by one L1 change before t0.
* **Surprise never alarmed under TRIAGE** (the KS-triggered L1 fixes came first). On the never-updated model it
  alarmed 1320 s, 2520 s and 2100 s after t0 (Nov CPI, Dec CPI, 5 Dec) and not at all on FOMC, 3 Dec, 4 Dec.
* Compared with section 8 (the same 10 Nov CPI on Bybit, where TRIAGE was +0.010, slightly worse): different
  exchange and a 9-day-old instead of 1-day-old champion, so not the same test.
* Reading: six events picked after the fact (the crash days by price range), one champion, the three crash
  days back to back, so this is not a re-test of H1 to H3. It does show TRIAGE did no harm on any real
  event, and that for long turbulent stretches its fix menu needs a faster path to retraining.

Note on ADWIN (11 Dec): Windows Smart App Control began blocking river's compiled ADWIN on this laptop, so
`triage/adwin.py` is now a line-by-line plain-Python copy of river 0.27.0's ADWIN (`rust_src/adwin.rs`).
Re-running section 8 and the section 5 injected episodes with it reproduced every saved number exactly
(64 files, every per-second value and event); `tests/test_adwin.py` checks it against river's own examples.
river is no longer a dependency.

Live recording total (`python -m triage.inspect_raw`, 11 Dec): 13 sessions, 62 parts, **45.2 h of valid book**
(55.4 h spanned, 1.52 GB; ~43.5 unique hours due to a 1.7 h two-session overlap on 10 Dec), **0 sequence gaps**.

## 10. Selective prediction & abstention (2026-12-11)

`python -m triage.experiments.selective` → `results/selective/summary.csv`, `curves.json`; figure
`results/figures/selective_risk_coverage.png`. Evaluates causal abstention across the 3 injected dev episodes and all
6 real Binance events, measuring selective log loss across coverages 100% down to 20% (summarised by AURC, lower =
better) and wrong-sign toxic directional rate (`yhat == up & y == down` or vice versa):

| stream | Frozen 100% LL | Frozen 50% LL (entropy) | TRIAGE 50% LL (low-trust+ent) | Frozen AURC | TRIAGE AURC (comb) | TRIAGE AURC (vol_30s) |
|---|---|---|---|---|---|---|
| covariate_splice | 0.6130 | 0.5029 | **0.4651** | 0.5188 | **0.4796** | 0.4979 |
| concept_invert | 0.3506 | 0.1702 | **0.1577** | 0.2057 | **0.1840** | 0.2218 |
| prior_shift | 0.2323 | 0.1573 | **0.1561** | 0.1735 | **0.1695** | 0.1836 |
| CPI 10 Nov | 0.9625 | 0.9274 | **0.8773** | 0.9341 | 0.8847 | **0.8681** |
| CPI 10 Dec | 1.0650 | 1.0750 *(worse!)* | **1.0227** | 1.0728 | 1.0265 | **1.0179** |
| FOMC 9 Dec | 1.1238 | 1.1473 *(worse!)* | **1.0901** | 1.1445 | 1.0889 | **1.0769** |
| crash 3 Dec | 1.1163 | 1.1227 *(worse!)* | **1.0712** | 1.1214 | 1.0751 | **1.0631** |
| crash 4 Dec | 1.1098 | 1.1289 *(worse!)* | **1.1001** | 1.1266 | 1.1022 | **1.0868** |
| crash 5 Dec | 1.1123 | 1.1353 *(worse!)* | **1.0857** | 1.1338 | 1.0866 | **1.0796** |

* **Abstention alone fails under real shocks (silent overconfidence):** On **5 of 6 real Binance shocks**, keeping
  only the frozen model's 50% most confident (lowest-entropy) predictions actually makes log loss **worse** than
  keeping all predictions (e.g., FOMC 1.124 → 1.147, crash 5 Dec 1.112 → 1.135).
* **Adaptation + abstention wins on all 9 of 9 streams:** TRIAGE beats Frozen in AURC on every single stream. On
  `concept_invert`, TRIAGE cuts toxic wrong-sign directional calls 3x (16.5% → 5.5%). On `covariate_splice`, abstaining
  on the binary `low_trust` flag first reduces AURC further (0.4830 → 0.4796) and beats volatility gating (0.4979). On
  the 6 real turbulent shocks, adding causal `vol_30s` gating on top of TRIAGE cuts AURC even further (1.063 to 1.087).

## 11. Streaming / online baselines (2026-12-11)

`python -m triage.experiments.online_compare` → `results/online_baselines/summary.csv`. Pure-Python + scikit-learn
replacements for `river` ARF (blocked by Windows Smart App Control), built on our verified `triage/adwin.py`:
* **OnlineSGDADWIN:** streaming logistic regression (`partial_fit` every second, `eta0=0.002`, `alpha=1e-3`) + ADWIN reset.
* **AdaptiveForestADWIN:** ARF-style ensemble (Gomes et al., 2017): 10 feature-subsampled shallow trees (`max_depth=6`)
  with Poisson(6) bagging and per-tree ADWIN warning (`delta=0.01`) / drift (`delta=0.002`) background-tree swaps.

60-min log-loss difference vs oracle (injected) or vs frozen `lgbm_2026-11-01` (real Binance; negative = better):

| stream | OnlineSGDADWIN | AdaptiveForestADWIN (swaps) | TRIAGE v2 (fixes) |
|---|---|---|---|
| covariate_splice *(vs oracle)* | +0.0711 | +0.0605 (47) | **+0.009** (3) |
| concept_invert *(vs oracle)* | **+0.0182** | +0.0258 (61) | +0.032 (2) |
| prior_shift *(vs oracle)* | **-0.0007** | +0.0594 (46) | +0.0007 (1) |
| CPI 10 Nov *(vs frozen)* | +0.1058 | +0.0209 (38) | **-0.030** (2) |
| CPI 10 Dec *(vs frozen)* | +0.2019 | -0.0242 (38) | **-0.027** (4) |
| FOMC 9 Dec *(vs frozen)* | +0.2176 | -0.0341 (21) | **-0.038** (3) |
| crash 3 Dec *(vs frozen)* | +0.2105 | -0.0248 (26) | **-0.037** (3) |
| crash 4 Dec *(vs frozen)* | +0.1904 | **-0.0346** (28) | -0.015 (3) |
| crash 5 Dec *(vs frozen)* | +0.2004 | -0.0199 (32) | **-0.025** (5) |

* Continuous per-second linear SGD reacts fast on clean synthetic flips but degrades sharply (+0.11 to +0.22) on all 6
  real noisy Binance shocks.
* ARF-style per-tree ADWIN swapping reacts fast on `concept_invert` (+0.0694 in the first 10 min vs TRIAGE's +0.137)
  and is competitive on crashes, but requires 21 to 61 tree swaps per hour and loses to TRIAGE on `covariate_splice`,
  `prior_shift`, and **5 of 6 real Binance events** (including scoring worse than frozen on Nov 10 CPI).

## 12. TRIAGE v3 validated strictly on brand-new unseen Binance data (2026-12-11, run once)

`python -m triage.experiments.v3_unseen` → `results/v3_unseen/summary.csv`; figure
`results/figures/v3_unseen_comparison.png`. Motivated directly by the Section 7 and Section 9 diagnoses, three opt-in
extensions were added (`triage/adapt.py`, `triage/checks.py`, `triage/stream.py`) without altering v2 defaults:
1. **Affine L1 (`fit_affine_l1`):** fits temperature `T` plus 3-class logit bias `b` in 1.7 ms so Level 1 can fix
   class-prior shifts (scalar `T` alone cannot).
2. **`PriorMonitor`:** tracks rolling 3-min Total Variation distance `0.5 * sum_k |mean(p_k) - realized_freq_k|`,
   calibrated on the champion's validation block (99th pct + 0.03, 2 consecutive minutes), catching shifts toward
   "flat" that upward-only surprise ADWIN misses.
3. **Sustained-KS escalation:** repeated KS alarms within 30 min escalate L1 → L2 → L3 behind the 2-min shadow gate.

Tested **once** on **4 completely unseen Binance streams** never used in development, Section 7, or Section 9:
newly downloaded **Tardis `2026-12-01`** (3 shift episodes) plus unseen real **Binance `2026-11-21` 06:00 UTC**
(5.33% hourly range, CryptoHFTData 4.0 h, 0 gaps, 0 missing trades):

| unseen stream (metric) | frozen | scheduled (30m) | retrain on alarm | TRIAGE v2 | **TRIAGE v3** |
|---|---|---|---|---|---|
| splice `2026-11 -> 12` *(extra60 vs oracle)* | +0.0401 | +0.0539 | +0.0803 | +0.0253 | **+0.0201** (-50% vs frozen; 1 L1, 1 L2) |
| invert `2026-12-01` *(extra60 vs oracle)* | +0.2520 | +0.1332 | +0.1027 | +0.2073 | **+0.0898** (-64% vs frozen; 2 L1, 2 L3) |
| prior 3x `2026-12-01` *(extra60 vs oracle)* | +0.0599 | +0.0279 | +0.0340 | +0.0351 | **+0.0107** (-82% vs frozen; 2 L1+, 0 retrains) |
| real shock `2026-11-21` *(60m vs frozen)* | 0.0000 | **-0.0515** | -0.0310 | -0.0286 | **-0.0497** `[-0.0587, -0.0404]` (7 L1+, 0 retrains) |

* **TRIAGE v3 beat TRIAGE v2 on 4 of 4 unseen streams**, beat every baseline on all 3 unseen Tardis Dec 1 shifts, cut
  prior-shift error by 82% with zero tree retrains, and matched scheduled retraining on the unseen real Nov 21 shock
  (-0.0497 vs -0.0515) using only 1.7 ms affine L1 recalibrations.

## 13. Second-exchange extra tests: Bybit Dec 9 FOMC & Dec 10 CPI (2026-12-11, run once)

`python -m triage.bybit all 2026-12-09 2026-12-10 --delete-raw` (both 24.0 h, 0 gaps, 0 crossed bins) then
`python -m triage.experiments.real_event_bybit_dec` → `results/bybit/dec_events/summary.csv`. Tests both a 30/31-day-old
Bybit champion (`2026-11-09`, matching Binance champion age in Section 9) and a 1-day-old champion (`2026-12-09`,
matching Section 8):

60-min log-loss change vs never-updated model (bold = 95% CI excludes 0):

| Bybit event (champion age) | scheduled (30m) | retrain on alarm | TRIAGE v2 | **TRIAGE v3** |
|---|---|---|---|---|
| FOMC 9 Dec *(30 d old)* | **-0.0281** [-0.046, -0.013] | **-0.0450** [-0.056, -0.035] | **-0.0087** [-0.013, -0.005] | **-0.0444** [-0.053, -0.036] *(10m -0.018, best)* |
| CPI 10 Dec *(31 d old)* | -0.0059 [-0.026, +0.011] | -0.0007 [-0.016, +0.015] | -0.0024 [-0.005, +0.000] | **-0.0179** [-0.030, -0.008] *(only sig. win)* |
| CPI 10 Dec *(1 d old)* | **+0.0217** [+0.013, +0.029] | **+0.0219** [+0.015, +0.029] | **0.0000** *(1 rej.)* | **0.0000** *(1 rej.)* |

* This resolves the Section 8 vs Section 9 contrast: when the champion is **1 day old**, a transient CPI spike causes
  blind retraining to hurt (+0.022), while TRIAGE's shadow gate rejects the bad candidate and does zero harm (0.000).
  When the champion is **~1 month old**, TRIAGE v3 achieves the best or tied-best error on both Bybit FOMC (-0.0444)
  and Bybit CPI (-0.0179, the only statistically significant improvement over frozen), with zero full retrains.
