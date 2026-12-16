# Trust recovery in TRIAGE 4.1.1

**The December 4 Bitcoin crash did not qualify for a temperature override.** The recovery rule worked in controlled tests. It left the warning duration unchanged in this recording.

## What changed

The live policy, `Policy.hardened()`, can now clear a warning caused solely by temperature above 1.8. The original v4 story policy keeps recovery disabled. Use `recover_trust=False` on the live policy for a paired comparison. No retraining or recalibration rule reads the recovery state.

Each forecast second uses already matured labels. The Adapted forecaster needs positive skill over a full 180-second window, measured as one minus mean log loss divided by the entropy of that window's observed class frequencies. A window without enough directional or entropy support cannot qualify. The calculation uses the forecasts actually issued by Adapted. It does not rescore old rows with a new model.

To release the warning, skill must remain positive for 120 consecutive checks, Defensive must stay below 30%, and no other low-trust condition can be active. The 120 checks use overlapping windows. After recovery, Defensive can rise to just under 40% without reactivating the warning. A fresh alarm, a Defensive weight of 40% or more, or nonpositive or unavailable skill cancels the override. Promotions reset accumulated evidence. Low trust from another cause retains its existing behavior.

## December 4, 2026 · Binance BTCUSDT

The paired replays used the November 1 model, its saved calibration and the two earlier stressed days. Each run began one hour before the 22:00 UTC event. The first-hour results cover 36,000 predictions per policy, scored in continuous 100 ms intervals. The original v4 replay matched the archived low-trust flags and closing probabilities within the comparison tolerance.

| Policy | Low-trust seconds before | After | Seconds above 1.8 | Longest qualifying streak |
|---|---:|---:|---:|---:|
| Historical v4 with recovery toggled for diagnosis | 3,600 | 3,600 | 3,600 | 116 s |
| v4.1 live rules with recovery toggled | 1,808 | 1,808 | 179 | 0 s |

In historical v4, temperature was 3.022 throughout the hour. Other warning conditions were active for 3,210 seconds. The best qualifying stretch began at 22:16:01 UTC. Rolling skill fell from +0.133% to −0.089% at 22:17:57, ending the streak four checks short. I kept the proposed threshold unchanged. In v4.1 all 179 high-temperature seconds also had another active warning.

The extended recording added 14,398 seconds after 23:00 UTC. The longest additional qualifying stretches were 76 seconds for v4 and 12 seconds for v4.1. Neither reached 120. Within each policy the paired forecasts, expert weights, alarms, model versions and repair decisions were identical. The first 7,200 seconds of each extended diagnostic trace matched the shorter replay exactly.

## Verification

- 101 tests passed, including 15 new recovery cases. A controlled stream with temperature 2.0 cleared the warning at second 300 after the initial skill window, label delay and 120 checks. A later reversal reactivated it. Flat-only outcomes could not authorize recovery.
- The natural recording did not exercise a successful release. The 120-second setting is a conservative starting choice. The replay does not establish its optimality or a trading benefit.
- No presentation, speaking script, stored event results or model assets were changed.

Run from the repository root with the local research data and dependencies.

```powershell
python -m pytest -q tests -p no:cacheprovider
python -m triage.experiments.trust_dec04
python -m triage.experiments.trust_dec04 --extend
```

The diagnostic writes paired per-second CSVs and a summary under `build/trust_dec04`. The extended comparison uses a separate `extended` subdirectory. Blank skill values indicate that recovery was inapplicable or lacked sufficient history or class support.
