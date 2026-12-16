# TRIAGE 4.1 · 16 December 2026

## Which results belong to which version?

The published event results belong to the historical v4 evaluation at `a80aaf8`.
The 4.1 package uses the historical model policy for the recorded stories and the revised policy for
`python -m triage live`. Raw replays use the current book and feature code, so their exact timings,
counts and probabilities can differ from an older recording of the terminal. The held-out suites,
model files and official score tables have been left intact.

## Run the recorded demos

Install the packaged build into an environment with Python 3.11 or later, then run the checks.

```powershell
python -m pip install dist/triage_lob-4.1.0-py3-none-any.whl
python -m triage check
python -m triage demo --minutes 9 --speed 20
python -m triage demo --story cpi-nov --minutes 6 --speed 20
```

These are offline replays. The first uses recorded Binance messages. The second starts with 100 ms
feature rows. The December CPI example is a separate refusal.

| Example | What it shows |
|---|---|
| Fed decision | At +5:12 the KS input check fires. Recalibration follows at +5:13. At +8:17 the new trees fail with only 0.3% lower loss and flat recall falling from 19% to 2%. |
| November CPI | The terminal accepts the retrained model at +5:06, with log loss falling from 1.024 to 0.670. |
| December CPI | `python -m triage demo --story cpi --minutes 7` shows a 6.6% loss improvement alongside a fall in down recall from 62% to zero. |

The [dashboard](../results/dashboard/index.html) and [December CPI page](../results/dashboard/real_cpi_2026-12-10_fresh.html)
are saved replays. Run the demos with the laptop plugged in and other CPU-intensive jobs closed.
The verification machine reported battery power and background CPU activity.

## Code changes

- The recorder retains its disk guard. The in-memory live feed skips directory creation and disk checks.
  Only synchronized depth keeps the stream current. Old queued data, an exhausted queue, a failed
  feed thread or a depth timeout end live mode with a reason. The CLI offers a separate replay command.
  The configured depth timeout is ten seconds. The queue holds at most 50,000 messages.
- The book parses both sides before applying a depth update. Bad updates invalidate the book and
  require a snapshot. A zero quantity still deletes a level. The grid drops malformed trades.
  Invalid features, probabilities, labels, priors and monitor inputs fail before corrupting state.
- L1+ now solves the temperature and bias fit with bounded L-BFGS-B. The older Newton path remains
  available for v4 reproduction. The historical holdout guard requires a 2% loss improvement.
  New tree candidates face a separate 120-second shadow comparison. In 4.1, each direction needs
  at least 15 observations. Unsupported decisions log the counts and reason. Passing still requires
  a 1% loss reduction, no more than five percentage points of mean recall loss on supported
  classes and no crossing from at least 15% recall to below 15%.
- L3 leaves ten ticks between fitting and validation. A new KS reference and its thresholds are
  installed together when the held-out segment has a full 300 seconds. Shorter windows keep the
  prior pair and log that choice. The run log records reference hashes, per-feature thresholds,
  feature scales, family limits and timing. Champion-reference calibration uses the 95th percentile.
- Live output separates queue delay, inline processing and the time spent filling windows. These are
  separate diagnostics. Their percentiles cannot be added to estimate end-to-end latency.
- The local `reports/finals_extra` scripts now align each per-second closing probability with its
  closing label. They write `ALL_RUNS_aligned.csv` separately. The resulting 25 Binance runs had
  mean skill of 4.83% and a range of 1.01% to 13.24%. This is a closing-tick sensitivity check.
  The original graph is labeled as the published estimate.
- The 100 ms and one-second fill simulators share `triage/execution.py`. Each partial execution
  changes inventory, cash, notional and measured spread immediately. Cancelling a balance retains
  prior executions. A back-of-queue price outside visible depth cannot fill on an at-price trade
  until depth becomes observable. A trade through it can fill it. The new trading report resamples
  whole dates and reads a separate `final_trading_partial.csv` when produced. The research scripts
  live in a locally excluded directory. No replacement economic score has been published.

## Development comparison

[Per-stream measurements](repair_comparison_v41.csv) cover 17 streams drawn from 1 August,
1 September and 1 October 2026. These dates overlap tuning data. Every policy receives the same
sequence, warm-up, fixed models and delayed labels. The control retains all four slots and replaces
Adapted with a fixed copy of Calm. Defensive and the weights still update. The control isolates the
effect of allowing repairs while keeping the initial weights comparable.

| Policy | Mean loss difference at 10 min | Mean loss difference at 60 min | L1+ / L2 / L3 promotions |
|---|---:|---:|---:|
| v4 | −0.041000 | −0.035086 | 26 / 22 / 0 |
| v4.1 | −0.040992 | −0.032521 | 30 / 19 / 4 |
| Four slots without repairs | −0.039701 | −0.025926 | 0 / 0 / 0 |

Differences are mean log loss minus the frozen model’s loss, in nats per prediction. Lower is better.
Promotion counts include warm-up. I used an absolute tolerance of 0.000001 nats for near ties in
this descriptive comparison. That tolerance was chosen after viewing the measurements.

- Against the four-slot control at one hour, v4.1 won 12, lost four and tied once.
- Against historical v4 at one hour, v4.1 tied 15 and lost two. On the September and October
  reversed signals it incurred 0.03308 and 0.01053 more loss respectively. Both streams saw a
  support refusal. Several rules changed together, so attribution requires separate ablations.
- The 14 streams without injected reversals matched v4 within the tolerance. The earlier broad-history
  single-model comparison remains an important benchmark. No general accuracy gain is established.

To reproduce the comparison from the repository with research dependencies and local data, choose
fresh output names. Each file contains three rows per stream.

```powershell
python scripts/compare_repairs.py 2026-08-01 tmp/dev08.csv
python scripts/compare_repairs.py 2026-09-01 tmp/dev09.csv
python scripts/compare_repairs.py 2026-10-01 tmp/dev10.csv
python -m pytest -q tests -p no:cacheprovider
```

## Verification and limits

The full suite passed 86 tests. The original affine stress fixture recorded zero discrepancies
above 0.001 in 600 fits. A quarter-lot cancellation fixture reconciled cash and inventory in all
three simulation entry points. An isolated wheel installation matched all 32 saved December CPI
events. The Fed refusal and November acceptance were reproduced. A recorded, accelerated feed
exercised live mode through 119 forecast seconds and a simulated disconnect.

A real exchange connection, sustained queue load, independent dates, a volume-matched fresh economic
study and new external performance claims remain unverified. The current demonstration fits models
inline. No guarantee of a two-millisecond deadline or trading profit follows from these checks.
