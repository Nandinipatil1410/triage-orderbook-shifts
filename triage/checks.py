"""The two checks.

Check 1 -- inputs (covariate channel): rolling two-sample KS per feature.
  Every `step_s` seconds compare the most recent `recent_s` seconds with the
  disjoint `ref_s` seconds just before them (both subsampled once per second,
  because 100 ms rows are near-duplicates). 100 ms market data is strongly
  autocorrelated, so textbook p-values would alarm constantly; instead each
  feature's threshold is the `quantile` of the KS statistic measured the same way
  on calm training data (moving-window calibration). Alarm only when at least
  `min_features` features exceed their thresholds for `consecutive` evaluations.

Check 2 -- model (concept channel): surprise = actual log loss - expected log loss
  (the entropy of the model's own prediction). Averaged per second and fed to ADWIN.
  "Model wrong" = ADWIN detects a change upward AND the mean over the last `window_s`
  seconds exceeds tau = baseline + effect, where baseline is the median `window_s` mean
  on held-out validation data and `effect` is a minimum effect size fixed in the config.
  (A pure quantile threshold failed: even "calm" validation days contain short real
  episodes of high surprise, so ADWIN does the statistics and tau sets what matters.)
  With use_surprise=False (ablation) the same machinery runs on raw log loss.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from triage.adwin import ADWIN  # plain-Python copy of river 0.27 ADWIN; same results (tests/test_adwin.py)


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max ECDF gap)."""
    a = np.sort(a)
    b = np.sort(b)
    allv = np.concatenate([a, b])
    fa = np.searchsorted(a, allv, side="right") / len(a)
    fb = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


class KSMonitor:
    def __init__(self, n_features: int, ref_s: int = 600, recent_s: int = 300,
                 min_features: int = 3, consecutive: int = 2, quantile: float = 0.99):
        self.nf, self.ref_s, self.recent_s = n_features, ref_s, recent_s
        self.min_features, self.consecutive, self.quantile = min_features, consecutive, quantile
        self.thresholds: np.ndarray | None = None
        self.hist: deque = deque(maxlen=ref_s + recent_s)  # one feature vector per second
        self.streak = 0

    # one row per second (the caller subsamples)
    def stats_for(self, secs: np.ndarray) -> np.ndarray:
        ref, rec = secs[: self.ref_s], secs[self.ref_s:]
        return np.array([ks_stat(ref[:, j], rec[:, j]) for j in range(self.nf)])

    def calibrate(self, per_second: np.ndarray, step_s: int = 60) -> np.ndarray:
        """Thresholds = per-feature quantile of KS statistics on calm data."""
        w = self.ref_s + self.recent_s
        D = [self.stats_for(per_second[s:s + w]) for s in range(0, len(per_second) - w + 1, step_s)]
        D = np.array(D)
        self.thresholds = np.nanquantile(D, self.quantile, axis=0)
        self.calib_windows = len(D)
        return self.thresholds

    def push(self, x_sec: np.ndarray) -> None:
        self.hist.append(x_sec)

    def evaluate(self) -> tuple[bool, int, np.ndarray | None]:
        """Returns (alarm, n_features_shifted, KS stats). Needs a full history."""
        if len(self.hist) < self.hist.maxlen:
            return False, 0, None
        D = self.stats_for(np.asarray(self.hist))
        n = int((D > self.thresholds).sum())
        self.streak = self.streak + 1 if n >= self.min_features else 0
        return self.streak >= self.consecutive, n, D


class SurpriseMonitor:
    def __init__(self, tau: float, delta: float = 0.002, clock: int = 4, halflife_s: float = 30.0,
                 window_s: int = 180):
        self.tau = tau
        self.adwin = ADWIN(delta=delta, clock=clock)
        self.alpha = 1 - 0.5 ** (1 / halflife_s)
        self.ewma = 0.0
        self.last_min: deque = deque(maxlen=window_s)
        self.up_flag = False  # ADWIN saw an upward change that has not been fixed yet
        self.t = 0            # seconds fed so far
        self.change_t = None  # estimated second the current upward change began
        self.hist: deque = deque(maxlen=1800)  # last 30 min of per-second surprise, for change_t

    @staticmethod
    def calibrate_baseline(per_row_signal: np.ndarray, window_rows: int = 1800) -> float:
        """Median of non-overlapping window means on held-out data (robust to episodes)."""
        n = len(per_row_signal) // window_rows
        means = per_row_signal[: n * window_rows].reshape(n, window_rows).mean(1)
        return float(np.median(means))

    def update(self, x_sec: float) -> bool:
        """Feed one per-second mean. Returns True if ADWIN fired upward on this update."""
        before = self.adwin.estimation
        self.t += 1
        self.adwin.update(x_sec)
        self.ewma = (1 - self.alpha) * self.ewma + self.alpha * x_sec
        self.last_min.append(x_sec)
        self.hist.append(x_sec)
        fired_up = bool(self.adwin.drift_detected and self.adwin.estimation > before)
        if fired_up:
            if not self.up_flag:
                self.change_t = self.t - len(self.hist) + self.change_point(np.asarray(self.hist))
            self.up_flag = True
        elif self.up_flag and len(self.last_min) == self.last_min.maxlen and self.minute_mean <= self.tau:
            self.up_flag = False  # a full window back under tau: recovered
            self.change_t = None
        return fired_up

    @staticmethod
    def change_point(x: np.ndarray, min_seg: int = 30) -> int:
        """Index k that best splits x into a lower-mean "before" and higher-mean "after" part
        (maximises k(n-k)/n * (mean_after - mean_before)^2 with mean_after > mean_before)."""
        n = len(x)
        if n < 2 * min_seg:
            return 0
        c = np.cumsum(x)
        k = np.arange(min_seg, n - min_seg + 1)
        before = c[k - 1] / k
        after = (c[-1] - c[k - 1]) / (n - k)
        gain = np.where(after > before, k * (n - k) / n * (after - before) ** 2, -1.0)
        return int(k[np.argmax(gain)])

    @property
    def minute_mean(self) -> float:
        return float(np.mean(self.last_min)) if self.last_min else 0.0

    def model_wrong(self) -> bool:
        return self.up_flag and self.minute_mean > self.tau

    def reset_after_fix(self) -> None:
        """After a model change the signal's baseline changes: restart ADWIN.
        up_flag is kept: it clears only when surprise is actually back under tau,
        so a fix that did not help still triggers escalation."""
        self.adwin = ADWIN(delta=self.adwin.delta, clock=self.adwin.clock)
        self.last_min.clear()

    def low_trust(self) -> bool:
        """Low-trust flag = the confirmed "model wrong" state. (A raw EWMA > tau flag was
        tried first and fired 15-38% of calm pre-shift time on development episodes.)"""
        return self.model_wrong()


class PriorMonitor:
    """Rolling Total Variation distance between mean predicted probabilities and realized
    class frequencies: TV = 0.5 * sum_k |mean(p_k) - mean(1[y == k])|.

    Catches prior / class-mix shifts (e.g. a jump in the "flat" share) where actual log
    loss drops so upward-only surprise ADWIN stays silent.
    """

    def __init__(self, threshold: float, window_s: int = 180, consecutive: int = 2):
        self.threshold = threshold
        self.window_s = window_s
        self.consecutive = consecutive
        self.p_hist: deque = deque(maxlen=window_s)
        self.y_hist: deque = deque(maxlen=window_s)
        self.streak = 0

    @staticmethod
    def calibrate_threshold(P_val: np.ndarray, y_val: np.ndarray, window_rows: int = 1800,
                            step_rows: int = 600, quantile: float = 0.99, margin: float = 0.03) -> float:
        """Threshold = validation quantile of rolling 3-min TV + minimum effect margin."""
        n = len(y_val)
        y_oh = np.eye(3, dtype=np.float64)[y_val.astype(int)]
        tvs = []
        for s in range(0, n - window_rows + 1, step_rows):
            pm = P_val[s:s + window_rows].mean(0)
            ym = y_oh[s:s + window_rows].mean(0)
            tvs.append(0.5 * float(np.abs(pm - ym).sum()))
        if not tvs:
            return 0.15
        return float(np.quantile(tvs, quantile)) + margin

    def update(self, p_mean_sec: np.ndarray, y_freq_sec: np.ndarray) -> None:
        self.p_hist.append(np.asarray(p_mean_sec, dtype=np.float64))
        self.y_hist.append(np.asarray(y_freq_sec, dtype=np.float64))

    @property
    def tv(self) -> float:
        if len(self.p_hist) < self.window_s:
            return 0.0
        pm = np.mean(self.p_hist, axis=0)
        ym = np.mean(self.y_hist, axis=0)
        return 0.5 * float(np.abs(pm - ym).sum())

    def evaluate(self) -> tuple[bool, float]:
        if len(self.p_hist) < self.window_s:
            return False, 0.0
        v = self.tv
        self.streak = self.streak + 1 if v > self.threshold else 0
        return self.streak >= self.consecutive, v

    def reset_after_fix(self) -> None:
        self.p_hist.clear()
        self.y_hist.clear()
        self.streak = 0
