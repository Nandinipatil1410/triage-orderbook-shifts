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
from triage.features import FEATURES

# 5 orthogonal microstructure feature families (prevents collinear features from inflating KS alarms)
FEATURE_FAMILY_NAMES: dict[str, tuple[str, ...]] = {
    "book_shape": (
        "spread_bps", "qi1", "depth_imb5", "depth_imb10",
        "log_depth_bid10", "log_depth_ask10", "micro_dev_bps",
    ),
    "ofi": ("ofi_1s", "ofi_5s", "ofi_30s"),
    "trade_flow": ("tflow_1s", "tflow_5s", "tflow_30s", "log_tvol_5s"),
    "returns_vol": ("ret_1s", "ret_5s", "ret_30s", "vol_30s", "vol_5m"),
    "activity": ("upd_rate_5s",),
}
FEATURE_FAMILIES: list[list[int]] = [
    [FEATURES.index(name) for name in cols] for cols in FEATURE_FAMILY_NAMES.values()
]


def _ks_presorted(a_sorted: np.ndarray, b: np.ndarray) -> float:
    b_sorted = np.sort(b)
    allv = np.concatenate([a_sorted, b_sorted])
    fa = np.searchsorted(a_sorted, allv, side="right") / len(a_sorted)
    fb = np.searchsorted(b_sorted, allv, side="right") / len(b_sorted)
    return float(np.max(np.abs(fa - fb)))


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
        if not np.isfinite(x_sec).all():
            raise ValueError("non-finite KS input")
        self.hist.append(x_sec)

    def evaluate(self) -> tuple[bool, int, np.ndarray | None]:
        """Returns (alarm, n_features_shifted, KS stats). Needs a full history."""
        if len(self.hist) < self.hist.maxlen:
            return False, 0, None
        D = self.stats_for(np.asarray(self.hist))
        n = int((D > self.thresholds).sum())
        self.streak = self.streak + 1 if n >= self.min_features else 0
        return self.streak >= self.consecutive, n, D


class ChampionRefKSMonitor:
    """Champion-reference KS monitor grouped across orthogonal microstructure feature families.

    Fixes two weaknesses of rolling-vs-rolling per-feature KS:
      1. Gradual drift / already-turbulent lead-ins: compares recent inputs against a fixed
         reference sample from the *active champion's* training distribution (not the
         preceding 10 min, which turns blind once a shock is >10 min old).
      2. Collinear false alarms: aggregates features into orthogonal families (e.g. the 5
         LOB families in FEATURE_FAMILIES) with per-family validation-calibrated thresholds,
         so every family has equal false-alarm rate regardless of size.
    """

    def __init__(self, n_features: int, recent_s: int = 300, min_families: int = 2,
                 consecutive: int = 2, quantile: float = 0.99, ref_size: int = 1200,
                 families: list[list[int]] | None = None):
        self.nf = n_features
        self.recent_s = recent_s
        self.min_families = min_families
        self.consecutive = consecutive
        self.quantile = quantile
        self.ref_size = ref_size
        if families is not None:
            self.families = [list(g) for g in families]
        elif n_features == len(FEATURES):
            self.families = [list(g) for g in FEATURE_FAMILIES]
        else:
            self.families = [[j] for j in range(n_features)]
        self.ref_sorted: list[np.ndarray] | None = None
        self.feat_scales: np.ndarray | None = None
        self.thresholds: np.ndarray | None = None      # per-feature thresholds (for dashboard heat strip)
        self.family_thresholds: np.ndarray | None = None
        self.hist: deque = deque(maxlen=recent_s)
        self.streak = 0
        self.calib_windows = 0

    def set_reference(self, per_second: np.ndarray) -> None:
        """Fix the sorted reference distribution from the active champion's training rows."""
        n = len(per_second)
        if n > self.ref_size:
            idx = np.linspace(0, n - 1, self.ref_size, dtype=int)
            sample = per_second[idx]
        else:
            sample = per_second
        self.ref_sorted = [np.sort(sample[:, j].astype(np.float64)) for j in range(self.nf)]

    def stats_for(self, recent: np.ndarray) -> np.ndarray:
        assert self.ref_sorted is not None
        return np.array([_ks_presorted(self.ref_sorted[j], recent[:, j]) for j in range(self.nf)])

    def _family_scores(self, D: np.ndarray) -> np.ndarray:
        assert self.feat_scales is not None
        norm = D / self.feat_scales
        return np.array([float(np.max(norm[fam])) for fam in self.families])

    def calibrate(self, train_per_sec: np.ndarray, val_per_sec: np.ndarray,
                  step_s: int = 60, margin: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Set reference from `train_per_sec` and calibrate feature & family thresholds
        on rolling windows of held-out `val_per_sec` (captures normal intraday drift)."""
        self.set_reference(train_per_sec)
        w = self.recent_s
        D = [self.stats_for(val_per_sec[s:s + w]) for s in range(0, len(val_per_sec) - w + 1, step_s)]
        if not D:
            # fallback for short synthetic arrays
            D = [self.stats_for(train_per_sec[s:s + w])
                 for s in range(0, max(1, len(train_per_sec) - w + 1), max(1, step_s))]
        D = np.asarray(D, dtype=np.float64)
        self.calib_windows = len(D)
        self.feat_scales = np.maximum(np.nanquantile(D, 0.95, axis=0), 0.05)
        self.thresholds = np.maximum(np.nanquantile(D, self.quantile, axis=0) * margin, 0.05)
        fam_vals = np.array([self._family_scores(row) for row in D])
        self.family_thresholds = np.maximum(np.nanquantile(fam_vals, self.quantile, axis=0) * margin, 1.0)
        return self.thresholds, self.family_thresholds

    def load_calibration(self, ref_sorted: list[np.ndarray], feat_scales: np.ndarray,
                         thresholds: np.ndarray, family_thresholds: np.ndarray) -> None:
        self.ref_sorted = [np.asarray(a, dtype=np.float64) for a in ref_sorted]
        self.feat_scales = np.asarray(feat_scales, dtype=np.float64)
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.family_thresholds = np.asarray(family_thresholds, dtype=np.float64)

    def push(self, x_sec: np.ndarray) -> None:
        if not np.isfinite(x_sec).all():
            raise ValueError("non-finite KS input")
        self.hist.append(x_sec)

    def evaluate(self) -> tuple[bool, int, np.ndarray | None]:
        """Returns (alarm, n_families_shifted, per_feature_KS_stats)."""
        if len(self.hist) < self.hist.maxlen or self.ref_sorted is None:
            return False, 0, None
        D = self.stats_for(np.asarray(self.hist))
        fscores = self._family_scores(D)
        n_fam = int((fscores > self.family_thresholds).sum())
        self.streak = self.streak + 1 if n_fam >= self.min_families else 0
        return self.streak >= self.consecutive, n_fam, D


class SurpriseMonitor:
    def __init__(self, tau: float, delta: float = 0.002, clock: int = 4, halflife_s: float = 30.0,
                 window_s: int = 180,
                 rescale_bounds: tuple[float, float] | None = None,
                 two_sided: bool = False,
                 tau_down: float | None = None):
        self.tau = tau
        self.rescale_bounds = rescale_bounds
        self.two_sided = two_sided
        self.tau_down = tau_down if tau_down is not None else -abs(tau)
        self.adwin = ADWIN(delta=delta, clock=clock)
        self.alpha = 1 - 0.5 ** (1 / halflife_s)
        self.ewma = 0.0
        self.last_min: deque = deque(maxlen=window_s)
        self.up_flag = False      # ADWIN saw an upward change that has not been fixed yet
        self.down_flag = False    # ADWIN saw a downward change (e.g. shift toward flat)
        self.t = 0                # seconds fed so far
        self.up_fired_at = -10**9
        self.down_fired_at = -10**9
        self.change_t = None      # estimated second the current upward change began
        self.down_change_t = None # estimated second the current downward change began
        self.hist: deque = deque(maxlen=1800)  # last 30 min of per-second surprise, for change_t

    @staticmethod
    def calibrate_baseline(per_row_signal: np.ndarray, window_rows: int = 1800) -> float:
        """Median of non-overlapping window means on held-out data (robust to episodes)."""
        n = len(per_row_signal) // window_rows
        means = per_row_signal[: n * window_rows].reshape(n, window_rows).mean(1)
        return float(np.median(means))

    def _to_adwin(self, x_sec: float) -> float:
        """Clip and affinely rescale surprise into [0, 1] when rescale_bounds is set,
        so ADWIN's Bernstein bound (range R = 1) holds mathematically."""
        if self.rescale_bounds is None:
            return x_sec
        lo, hi = self.rescale_bounds
        clipped = min(max(float(x_sec), lo), hi)
        return (clipped - lo) / (hi - lo)

    def update(self, x_sec: float) -> bool:
        """Feed one per-second mean. Returns True if ADWIN fired upward on this update."""
        if not np.isfinite(x_sec):
            raise ValueError("non-finite surprise")
        before = self.adwin.estimation
        self.t += 1
        self.adwin.update(self._to_adwin(x_sec))
        self.ewma = (1 - self.alpha) * self.ewma + self.alpha * x_sec
        self.last_min.append(x_sec)
        self.hist.append(x_sec)
        fired_up = bool(self.adwin.drift_detected and self.adwin.estimation > before)
        fired_down = bool(self.two_sided and self.adwin.drift_detected and self.adwin.estimation < before)
        use_grace = (self.rescale_bounds is not None) or self.two_sided

        if fired_up:
            if not self.up_flag:
                self.change_t = self.t - len(self.hist) + self.change_point(np.asarray(self.hist))
            self.up_flag = True
            self.up_fired_at = self.t
            self.down_flag = False
            self.down_change_t = None
        elif self.up_flag and len(self.last_min) == self.last_min.maxlen and self.minute_mean <= self.tau:
            if not use_grace or (self.t - self.up_fired_at >= self.last_min.maxlen):
                self.up_flag = False  # a full post-alarm window back under tau: recovered
                self.change_t = None

        if fired_down:
            if not self.down_flag:
                self.down_change_t = self.t - len(self.hist) + self.change_point(-np.asarray(self.hist))
            self.down_flag = True
            self.down_fired_at = self.t
        elif self.down_flag and len(self.last_min) == self.last_min.maxlen and self.minute_mean >= self.tau_down:
            if self.t - self.down_fired_at >= self.last_min.maxlen:
                self.down_flag = False
                self.down_change_t = None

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

    def underconfident(self) -> bool:
        """True when surprise dropped sharply below tau_down (e.g. shift toward lower-entropy
        'flat' regime where H(p) < H(q) masks KL(p || q) from upward-only checks)."""
        if not self.two_sided:
            return False
        if self.down_flag and self.minute_mean < self.tau_down:
            return True
        return (len(self.last_min) == self.last_min.maxlen
                and self.minute_mean < min(self.tau_down - 0.05, -0.10))

    def reset_after_fix(self, clear_flags: bool = False) -> None:
        """After a model change the signal's baseline changes: restart ADWIN.
        By default up_flag is kept (clears only when surprise is back under tau, so a fix
        that did not help still triggers escalation). Pass clear_flags=True after L2/L3."""
        self.adwin = ADWIN(delta=self.adwin.delta, clock=self.adwin.clock)
        self.last_min.clear()
        self.down_flag = False
        self.down_change_t = None
        if clear_flags:
            self.up_flag = False
            self.change_t = None
            self.hist.clear()

    def low_trust(self) -> bool:
        """Low-trust flag = the confirmed "model wrong" state. (A raw EWMA > tau flag was
        tried first and fired 15-38% of calm pre-shift time on development episodes.)"""
        return self.model_wrong()


class TrustRecovery:
    """Allow sustained out-of-sample skill to clear the temperature warning only.

    Called once per forecast second, before this second's labels are processed.
    A renewed fault or an unsupported skill window revokes recovery immediately.
    """

    def __init__(self, required_s: int, resume_weight: float, alarm_weight: float):
        if not isinstance(required_s, int) or required_s < 1:
            raise ValueError("recovery duration must be a positive number of seconds")
        if not 0 < resume_weight < alarm_weight <= 1:
            raise ValueError("resume weight must be positive and below the alarm weight")
        self.required_s = required_s
        self.resume_weight = resume_weight
        self.alarm_weight = alarm_weight
        self.reset()

    def reset(self) -> None:
        self.clear_s = 0
        self.recovered = False

    def update(self, *, high_temperature: bool, blocked: bool,
               defensive_weight: float, skill: float) -> bool:
        if (not high_temperature or blocked or not np.isfinite(skill) or skill <= 0
                or not 0 <= defensive_weight < self.alarm_weight):
            self.reset()
        elif not self.recovered:
            if defensive_weight < self.resume_weight:
                self.clear_s += 1
                self.recovered = self.clear_s >= self.required_s
            else:
                self.clear_s = 0
        return self.recovered


class SkillMonitor:
    """Murphy / Brocker proper-scoring-rule normalized skill monitor (McFadden pseudo-R^2):
        RelSkill_w(q) = 1 - mean_NLL_w(q) / H(pi_w)
    where pi_w is the causal rolling empirical class distribution over the last `window_s`
    matured seconds.

    Properties:
      * Scale-invariant across calm (low H) and volatile (high H) regimes: shifting to 96%
        flat shrinks raw skill H(pi_w) - NLL_w proportionally with H(pi_w), whereas RelSkill_w
        stays positive (~0.15-0.25) as long as the model retains relative skill.
      * Immune to L1 temperature self-anesthesia: inflating T -> inf drives calibrated
        surprise to 0, but drives RelSkill_w(q) -> 0 (or < 0 when logits are inverted).
    """

    def __init__(self, skill_floor: float = 0.0, window_s: int = 180, consecutive: int = 2,
                 min_entropy: float = 0.22, min_nonflat_frac: float = 0.05):
        self.skill_floor = float(skill_floor)
        self.window_s = window_s
        self.consecutive = consecutive
        self.min_entropy = float(min_entropy)
        self.min_nonflat_frac = float(min_nonflat_frac)
        self.ll_hist: deque = deque(maxlen=window_s)
        self.y_counts: deque = deque(maxlen=window_s)
        self.streak = 0

    @staticmethod
    def calibrate_val_skill(P_val: np.ndarray, y_val: np.ndarray, window_rows: int = 1800,
                            min_entropy: float = 0.22, min_nonflat_frac: float = 0.05) -> float:
        """Median rolling normalized skill 1 - NLL_w / H(pi_w) on the champion's validation block."""
        from triage.models import row_log_loss
        ll = row_log_loss(y_val, P_val)
        n = len(y_val) // window_rows
        if n == 0:
            return 0.10
        skills = []
        for i in range(n):
            sl = slice(i * window_rows, (i + 1) * window_rows)
            cnt = np.bincount(y_val[sl].astype(int), minlength=3).astype(np.float64)
            pi = cnt / cnt.sum()
            if (1.0 - pi[1]) < min_nonflat_frac:
                continue
            nz = pi[pi > 0]
            h_pi = float(-(nz * np.log(nz)).sum())
            if h_pi >= min_entropy:
                skills.append(1.0 - float(ll[sl].mean()) / h_pi)
        return float(np.median(skills)) if skills else 0.10

    def update(self, ll_mean_sec: float, y_counts_sec: np.ndarray) -> None:
        counts = np.asarray(y_counts_sec)
        if (not np.isfinite(ll_mean_sec) or counts.shape != (3,)
                or not np.isfinite(counts).all() or (counts < 0).any()):
            raise ValueError("invalid skill inputs")
        self.ll_hist.append(float(ll_mean_sec))
        self.y_counts.append(np.asarray(y_counts_sec, dtype=np.float64))

    @property
    def skill(self) -> float:
        if len(self.ll_hist) < self.window_s:
            return float("nan")
        tot = np.sum(self.y_counts, axis=0)
        s = float(tot.sum())
        if s <= 0:
            return 0.0
        pi = tot / s
        if (1.0 - pi[1]) < self.min_nonflat_frac:
            return float("nan")
        nz = pi[pi > 0]
        h_pi = float(-(nz * np.log(nz)).sum())
        if h_pi < self.min_entropy:
            return float("nan")
        return 1.0 - float(np.mean(self.ll_hist)) / h_pi

    def evaluate(self) -> tuple[bool, float]:
        if len(self.ll_hist) < self.window_s:
            return False, float("nan")
        sk = self.skill
        if not np.isfinite(sk):
            self.streak = 0
            return False, sk
        self.streak = self.streak + 1 if sk <= self.skill_floor else 0
        return self.streak >= self.consecutive, sk

    def reset_after_fix(self) -> None:
        self.ll_hist.clear()
        self.y_counts.clear()
        self.streak = 0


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
        for values in (p_mean_sec, y_freq_sec):
            values = np.asarray(values)
            if (values.shape != (3,) or not np.isfinite(values).all()
                    or (values < 0).any() or abs(values.sum() - 1) > 1e-5):
                raise ValueError("invalid class distribution")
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
