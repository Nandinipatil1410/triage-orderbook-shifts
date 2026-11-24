# Results log

Every number here comes from a script that ran; script, data window and date are given.
Machine: Windows laptop, AMD CPU, Python 3.11.9, seed 42, `config/default.yaml`.

## 1. Data (2026-11-24)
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
| operation | measured | proposal target |
|---|---|---|
| one LightGBM prediction (model only) | p50 0.08 ms, **p99 0.20 ms** | p99 ≤ 2 ms ✓ (streaming feature update not yet timed) |
| one logistic prediction (sklearn) | p50 0.38 ms, p99 0.77 ms | – |
| L1 temperature fit, 10 min of data | **8.9 ms** p50 | "under 1 ms" ✗ (slow path, not blocking; can be made faster) |
| L2 leaf refit (decay 0.9), 10 / 30 min | 0.14 s / 0.41 s | "seconds" ✓ |
| L3 full retrain on 2 h | 2.7 s | "minutes" ✓ (faster) |
