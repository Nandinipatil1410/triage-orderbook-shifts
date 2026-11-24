# Held-out evaluation protocol (written 2026-11-24, before any held-out run)

Settings are frozen at commit `bb6d4dd` (`config/default.yaml`). They were tuned on the development
episodes only, which used the days 2026-08-01, 2026-09-01 and 2026-10-01. The held-out run is done **once**
with `python -m triage.experiments.heldout`. If a bug forces a rerun, the bug and the rerun are reported.

## Episodes (none use a development day)
Held-out days: 2025-11-01, 2025-12-01, 2026-01-01 … 2026-07-01, 2026-11-01 (10 days).
Same stream as the development episodes: 20 min warm-up + 40 min pre-shift + 60 min post-shift, taken from
the test block of the champion's day, which was never used in training.

| shift type | episodes | count |
|---|---|---|
| covariate splice (day A test block, then day B test block) | consecutive held-out months A→B: 2025-11→2025-12, …, 2026-06→2026-07 | 8 |
| concept invert (up/down swapped after t0) | each held-out day | 10 |
| prior shift (flat band 3× wider after t0) | each held-out day | 10 |

Total: 28 episodes. The shuffled-label episode is left out because its design is known to be broken
(its reference model is weaker than the frozen model); it stays a development-only diagnostic.

Policies: never updated (frozen), scheduled retrain (30 min), retrain on every alarm, TRIAGE, and the
ablations no input check, raw error instead of surprise, no gate, every fix = L3. River ARF is not
included in this run (not built yet).

## Metrics (per episode)
* `extra60`, `extra10`: mean extra log loss over the 60 / first 10 post-shift minutes. "Extra" is measured
  against a model trained on held-out post-shift data.
* `recover_s`: first second after t0 (from +300 s) at which the 5-min rolling extra log loss ≤ 0.01.
  If it never recovers, the value is 3600 (censored).
* `changes`: model changes after the warm-up (pre + post shift).
* `needless`: gate-rejected candidates + model changes before t0 (there is nothing to fix before t0).

Uncertainty: 95% percentile bootstrap over episodes (2000 resamples, seed 42). Resampling is stratified by
shift type when all types are pooled.

## Hypotheses and decision rules (fixed in advance)
* **H1** TRIAGE has ≥30% less post-shift extra error than the frozen model:
  `1 − Σ extra60(TRIAGE) / Σ extra60(frozen)` over all 28 episodes.
  *Supported* if the point estimate is ≥ 0.30 **and** the CI lower bound is > 0. Also reported per shift
  type and for `extra10`.
* **H2** TRIAGE recovers as fast as scheduled retraining with ≤ half the model changes.
  *Supported* if the median of `recover_s(TRIAGE) − recover_s(scheduled)` is ≤ 0 (CI reported) **and**
  `Σ changes(TRIAGE) ≤ 0.5 × Σ changes(scheduled)`.
* **H3** Surprise (instead of raw error) cuts needless retrains.
  *Supported* if mean `needless(raw error) − needless(TRIAGE)` is > 0 with CI lower bound > 0, **and**
  TRIAGE's `extra60` is not worse (the mean of the TRIAGE − raw-error difference has its CI upper bound
  ≤ 0.005).

Whatever the outcome, every number is reported, including hypotheses that are not supported.
