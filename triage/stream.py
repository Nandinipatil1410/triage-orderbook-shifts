"""Stream simulator: replays a feature stream second by second as the live system would.

Fast path (every 100 ms row): champion predicts P(down, flat, up); the row is logged with
the model version and the low-trust flag BEFORE its outcome is known.
Slow path (every second / minute): outcomes mature 1 s later -> surprise -> ADWIN;
KS on inputs; once a minute: diagnosis -> fix -> (shadow gate) -> promotion.

Policies (same stream, same starting model):
  frozen            never changes
  scheduled         full retrain every `scheduled_every_s`, promoted directly
  retrain_on_alarm  full retrain whenever either check alarms, promoted directly
  triage            diagnosis L0-L3 + escalation + gate + cooldown
Ablation flags for triage: use_ks, use_surprise (False = raw log loss), use_gate, force_l3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from triage.adapt import (
    Champion,
    check_labels,
    fit_affine_l1,
    fit_temperature,
    gate,
    guard_l1_fit,
    l2_refit,
    l3_retrain,
)
from triage.checks import (
    ChampionRefKSMonitor,
    KSMonitor,
    PriorMonitor,
    SkillMonitor,
    SurpriseMonitor,
    TrustRecovery,
)
from triage.experts import FixedShareBank
from triage.models import row_entropy, row_log_loss

H = 10  # label horizon in rows (1 s)
RPS = 10  # rows per second
ADWIN_SURPRISE_BOUNDS = (-0.6, 0.9)  # clip & map per-sec surprise into [0, 1] (R=1.5) for ADWIN Bernstein R=1 bound


@dataclass
class Policy:
    name: str
    kind: str = "triage"           # frozen | scheduled | retrain_on_alarm | triage
    use_ks: bool = True
    use_surprise: bool = True
    use_gate: bool = True
    force_l3: bool = False
    # Optional v3 extensions (all False by default so v2/held-out results stay identical)
    affine_l1: bool = False        # L1 fits temperature + class-prior logit bias (fixes prior shifts)
    prior_check: bool = False      # monitor rolling TV(mean P, realized class freq) -> triggers L1
    ks_escalate: bool = False      # repeated KS alarms within 30 min escalate L1 -> L2 -> L3 (gated)
    # Optional v4 extensions (Batch 1: fair gate, L1 guard, anti-anesthesia surprise+skill, champ-ref KS)
    fair_gate: bool = False        # use each model's own prior + min-support macro-recall check in shadow gate
    guard_l1: bool = False         # causal split-window holdout guard before promoting L1 / L1+
    raw_surprise: bool = False     # track uncalibrated booster surprise + skill + T-inflation (kills L1 anesthesia)
    two_sided_surprise: bool = False  # detect downward surprise shifts (lower-entropy "flat" regimes) -> L1+
    rescale_adwin: bool = False    # clip & map surprise into [0, 1] so ADWIN Bernstein R=1 bound holds
    trim_l1_window: bool = False   # trim L1 fit window to post-change rows when a shift onset is known
    champ_ref_ks: bool = False     # champion-reference KS grouped across the 5 orthogonal feature families
    l1_t_escalate: float = 1.8     # if L1 inflates T > this (or skill collapses), diagnose broken booster -> L2/L3
    skill_floor_frac: float = 0.2  # reserved for older configs, active floor is zero
    # Optional v4 Batch 2 extensions (Multi-head regime bank + Fixed-Share Online Hedge)
    use_hedge: bool = False        # combine Calm + Stressed + Adapted + Defensive heads via Fixed-Share Hedge
    hedge_only: bool = False       # ablation: Fixed-Share Hedge over [Calm, Stressed, Defensive] with L1-L3 disabled
    hedge_eta: float = 0.8         # tempered log-loss learning rate (selected strictly on dev episodes)
    hedge_alpha: float = 0.005     # fixed-share mixing rate (selected strictly on dev episodes)
    def_trust_thresh: float = 0.40 # flag low_trust whenever Hedge places >= this weight on Defensive head

    recover_trust: bool = False  # opt in separately for retrospective comparisons
    trust_recovery_s: int = 120
    trust_resume_weight: float = 0.30

    strict_repairs: bool = False  # retain the published policy for v4 experiments and replays

    @classmethod
    def hardened(cls, name: str = "triage_v4_1", **overrides) -> Policy:
        overrides.setdefault("recover_trust", True)
        return cls.v4_hedge(name=name, strict_repairs=True, **overrides)

    @classmethod
    def frozen_duplicate(cls) -> Policy:
        """Same four slots, prior and weights as the full bank, with Adapted fixed at Calm."""
        return cls.hardened(name="frozen_duplicate", kind="frozen")

    @classmethod
    def v4(cls, name: str = "triage_v4", **overrides) -> Policy:
        kw = dict(
            name=name, kind="triage",
            affine_l1=True,
            fair_gate=True,
            guard_l1=True,
            raw_surprise=True,
            two_sided_surprise=True,
            rescale_adwin=True,
            trim_l1_window=True,
            champ_ref_ks=True,
        )
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def v4_hedge(cls, name: str = "triage_v4_hedge", **overrides) -> Policy:
        """Full TRIAGE v4: Fixed-Share Multi-Head Bank + Batch 1 anti-anesthesia L1+/L2/L3."""
        kw = dict(use_hedge=True)
        kw.update(overrides)
        return cls.v4(name=name, **kw)

    @classmethod
    def v4_hedge_only(cls, name: str = "hedge_only", **overrides) -> Policy:
        """Ablation: Fixed-Share Hedge over [Calm, Stressed, Defensive] with L1-L3 disabled."""
        kw = dict(
            name=name, kind="frozen", use_ks=False, use_surprise=True,
            use_hedge=True, hedge_only=True,
        )
        kw.update(overrides)
        return cls(**kw)


@dataclass
class RunLog:
    P: np.ndarray
    version_idx: np.ndarray
    low_trust: np.ndarray
    sec: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    versions: list = field(default_factory=list)
    ks_history: list = field(default_factory=list)
    ks_evals: list = field(default_factory=list)   # (second, KS stat per feature)


def refresh_ks(ks, samples):
    """Recalibrate only if the L3 holdout spans a full KS window. Otherwise retain the pair."""
    cut = int(len(samples) * .8)
    if len(samples) - cut < ks.recent_s or cut <= 1:
        return "previous_calibration_retained"
    ks.calibrate(samples[:cut - 1], samples[cut:])
    ks.streak = 0
    return "reference_and_thresholds_updated"


def simulate(X: np.ndarray, y: np.ndarray, champ: Champion, ks_thresholds: np.ndarray, tau: float,
             cfg: dict, policy: Policy, prior_tau: float | None = None,
             v4_calib: dict | None = None,
             stressed_head: Champion | None = None, hooks=None) -> RunLog:
    """Run one policy over a feature stream.

    `hooks` (optional, used by the live demo) lets the same code run on a stream that is still
    arriving. `hooks.begin_second(s, bank, champ)` is called once the fixes due at second s are
    active and before its rows are read; it fills X rows of second s and y rows of second s-1 and
    returns False to stop. `hooks.end_second(s, log, bank, champ)` is called after the slow path.
    """
    a = cfg["adapt"]
    n_sec = len(y) // RPS
    n = n_sec * RPS
    P = np.zeros((n, 3), np.float32)
    vidx = np.zeros(n, np.int16)
    lowt = np.zeros(n, bool)
    sec = {k: np.zeros(n_sec, np.float32) for k in
           ("ks_n", "input_alarm", "model_wrong", "ewma", "minute_mean", "prior_tv", "prior_alarm",
            "raw_minute_mean", "skill", "underconfident", "l1_anesthesia",
            "w_calm", "w_stressed", "w_adapted", "w_defensive")}
    recovery = None
    if policy.recover_trust:
        if not (policy.raw_surprise and policy.use_hedge):
            raise ValueError("trust recovery requires Adapted skill and Defensive weights")
        recovery = TrustRecovery(policy.trust_recovery_s, policy.trust_resume_weight, policy.def_trust_thresh)
        for field_name in ("temperature", "trust_blocked", "trust_clear_s", "trust_recovered"):
            sec[field_name] = np.zeros(n_sec, np.float32)
        sec["trust_skill"] = np.full(n_sec, np.nan, np.float32)
    log = RunLog(P, vidx, lowt, sec)
    versions = [champ.version]
    champion_since = 0

    bank: FixedShareBank | None = None
    if policy.use_hedge:
        bank = FixedShareBank(
            calm=champ,
            stressed=stressed_head,
            eta=policy.hedge_eta,
            alpha=policy.hedge_alpha,
            include_adapted=not policy.hedge_only,
        )

    use_champ_ref = policy.champ_ref_ks and (v4_calib is not None) and ("ks_ref" in v4_calib)
    if use_champ_ref:
        kr = v4_calib["ks_ref"]
        ks = ChampionRefKSMonitor(
            X.shape[1], recent_s=a["ks"]["recent_s"], min_families=kr.get("min_families", 2),
            consecutive=a["ks"]["consecutive"], quantile=kr.get("quantile", .95),
        )
        ks.load_calibration(kr["ref_sorted"], kr["feat_scales"], kr["thresholds"], kr["family_thresholds"])
    else:
        ks = KSMonitor(X.shape[1], a["ks"]["ref_s"], a["ks"]["recent_s"], a["ks"]["min_features"],
                       a["ks"]["consecutive"], a["ks"]["quantile"])
        ks.thresholds = ks_thresholds

    def record_ks(second, source):
        import hashlib
        snapshot = dict(second=int(second), source=source, thresholds=np.asarray(ks.thresholds).tolist())
        if use_champ_ref:
            snapshot.update(
                reference_sha256=hashlib.sha256(np.asarray(ks.ref_sorted, dtype="<f8").tobytes()).hexdigest(),
                feature_scales=ks.feat_scales.tolist(), family_thresholds=ks.family_thresholds.tolist(),
                min_families=ks.min_families, windows=ks.calib_windows, quantile=ks.quantile,
            )
        log.ks_history.append(snapshot)

    if use_champ_ref:
        ks.calib_windows = kr.get("calib_windows", 0)
        record_ks(0, "initial_champion")
    elif ks.thresholds is not None:
        record_ks(0, "rolling")

    bounds = ADWIN_SURPRISE_BOUNDS if policy.rescale_adwin else None
    tau_down = (v4_calib["tau_down"] if (v4_calib is not None and "tau_down" in v4_calib)
                else -abs(tau))
    sm = SurpriseMonitor(tau, a["surprise"]["adwin_delta"], a["surprise"]["adwin_clock"],
                         a["surprise"]["ewma_halflife_s"], a["surprise"]["window_s"],
                         rescale_bounds=bounds, two_sided=policy.two_sided_surprise,
                         tau_down=tau_down)
    sm_raw = SurpriseMonitor(tau, a["surprise"]["adwin_delta"], a["surprise"]["adwin_clock"],
                             a["surprise"]["ewma_halflife_s"], a["surprise"]["window_s"],
                             rescale_bounds=bounds, two_sided=False)
    # Normalized relative skill floor: <= 0 means no better than rolling empirical class frequencies
    skill_floor = 0.0
    skill_mon = SkillMonitor(skill_floor=skill_floor, window_s=a["surprise"]["window_s"], consecutive=2)
    pmon = PriorMonitor(prior_tau if prior_tau is not None else 0.12,
                        window_s=a["surprise"]["window_s"], consecutive=2)

    pending: list[tuple[int, str, object, dict]] = []   # (effective_second, action, payload, info)
    shadow = None          # dict(cand, start_row, end_row, P, level)
    cooling_until = -1
    l3_times: list[int] = []
    last_fix = None        # (level, second)
    rejected_level = -1
    ks_recent: list[tuple[int, int]] = []  # (second, level) of recent KS-driven fixes (for v3 ks_escalate)
    ks_rejected_at: tuple[int, int] | None = None  # (second, level)
    input_alarm, model_wrong, prior_alarm = False, False, False
    underconf_alarm, skill_collapsed, l1_anesthesia = False, False, False
    underconf_streak = 0
    ks_onset_s: int | None = None
    p_raw_prev: np.ndarray | None = None
    p_ad_cal_prev: np.ndarray | None = None
    prev_head_P: dict[str, np.ndarray] | None = None

    def event(s, kind, **kw):
        log.events.append(dict(second=int(s), kind=kind, version=champ.version, **kw))

    def _effective_change_t() -> int | None:
        if policy.raw_surprise and sm_raw.change_t is not None:
            return sm_raw.change_t
        if sm.change_t is not None:
            return sm.change_t
        if policy.two_sided_surprise and sm.down_change_t is not None:
            return sm.down_change_t
        return ks_onset_s

    def window(m, w_s, after_change: bool = False, level: str = "l2"):
        """Last w_s seconds of matured rows. For a model-wrong fix with a change point,
        only rows after the change (but at least `min_post_change_s`): training on mostly
        pre-change rows teaches the old relationship again."""
        ct = _effective_change_t() if policy.raw_surprise or policy.trim_l1_window else sm.change_t
        if after_change and ct is not None and a["fixes"].get("since_change", False):
            min_s = a["fixes"]["min_post_change_s"].get(level, 180)
            since = max(m // RPS - ct, min_s)
            w_s = min(w_s, since)
        lo = max(0, m - w_s * RPS)
        return X[lo:m], y[lo:m].astype(int)

    def promote(s, cand, level, info):
        nonlocal champ, cooling_until, last_fix, rejected_level, ks_rejected_at, l1_anesthesia
        nonlocal champion_since
        champion_since = s
        champ = cand
        if recovery is not None:
            recovery.reset()
        if bank is not None:
            bank.set_adapted(champ)
        versions.append(champ.version)
        # Keep up_flag on L1 and L2 so if a cheap fix didn't actually restore surprise below tau,
        # escalation climbs to the next level; only clear on full L3 retrain.
        sm.reset_after_fix(clear_flags=(level == 3 and policy.raw_surprise))
        pmon.reset_after_fix()
        if policy.raw_surprise:
            skill_mon.reset_after_fix()
        if level >= 2:
            if policy.raw_surprise:
                sm_raw.reset_after_fix(clear_flags=(level == 3))
                l1_anesthesia = False
            if level == 3 and use_champ_ref and "train_sec" in info:
                samples = info.pop("train_sec")
                if policy.strict_repairs:
                    info["ks_status"] = refresh_ks(ks, samples)
                else:
                    ks.set_reference(samples)
                    info["ks_status"] = "v4_reference_only"
                record_ks(s, info["ks_status"])
        elif policy.raw_surprise and cand.T > policy.l1_t_escalate:
            # L1 had to inflate T sharply to calibrate -> underlying tree splits are degraded!
            # Keep the damped probabilities as a defensive tourniquet, but flag anesthesia
            # immediately (skipping cooldown) so the next tick escalates to L2/L3.
            l1_anesthesia = True
            info = {**info, "l1_anesthesia": True}
        if level == 1 and l1_anesthesia:
            cooling_until = s  # allow immediate L2/L3 escalation on the next decision tick
        else:
            cooling_until = s + a["cooldown_s"]
        last_fix = (level, s)
        rejected_level = -1
        ks_rejected_at = None
        event(s, "promote", level=level, **info)

    def start_fix(s, level, m, direct: bool):
        """Create the fix; it becomes effective after the configured delay."""
        nonlocal cooling_until, l1_anesthesia
        if level == 3:
            l3_times[:] = [t for t in l3_times if s - t < 3600]
            if len(l3_times) >= a["l3_max_per_hour"]:
                event(s, "l3_budget_exhausted")
                return
            l3_times.append(s)
        if level == 1:
            trim = policy.trim_l1_window and (input_alarm or underconf_alarm or model_wrong)
            Xw, yw = window(m, a["fixes"]["l1_window_s"], after_change=trim, level="l1")
            raw_w = champ.raw(Xw)
            w_prior = np.bincount(yw, minlength=3) / max(len(yw), 1)
            if policy.guard_l1:
                try:
                    ok_l1, T_val, b_val, ginfo = guard_l1_fit(
                        raw_w, yw, champ_T=champ.T, champ_bias=champ.bias,
                        affine=policy.affine_l1, margin=max(a["gate"]["margin"], 0.02),
                        legacy=not policy.strict_repairs,
                    )
                except ArithmeticError:
                    event(s, "l1_reject", level=1, reason="optimizer_failed")
                    return
                if not ok_l1:
                    if policy.raw_surprise and ginfo.get("T_ho", 1.0) > policy.l1_t_escalate:
                        l1_anesthesia = True
                        cooling_until = s
                    else:
                        cooling_until = max(cooling_until, s + a["cooldown_s"])
                    event(s, "l1_reject", level=1, **ginfo)
                    return
                if policy.affine_l1:
                    pending.append((s + a["delay_s"]["l1"], "l1_affine", (T_val, b_val, w_prior), ginfo))
                else:
                    pending.append((s + a["delay_s"]["l1"], "l1", T_val, ginfo))
            elif policy.affine_l1:
                T, bias = fit_affine_l1(raw_w, yw, legacy=not policy.strict_repairs)
                pending.append((s + a["delay_s"]["l1"], "l1_affine", (T, bias, w_prior), {}))
            else:
                T = fit_temperature(raw_w, yw)
                pending.append((s + a["delay_s"]["l1"], "l1", T, {}))
        elif level == 2:
            Xw, yw = window(m, a["fixes"]["l2_window_s"], model_wrong and policy.kind == "triage", "l2")
            decays = a["fixes"]["l2_decay"]
            decays = [decays] if np.isscalar(decays) else list(decays)
            if direct:  # no gate to choose between candidates: use the first decay
                decays = decays[:1]
            cands = [l2_refit(champ, Xw, yw, d) for d in decays]
            pending.append((s + a["delay_s"]["l2"], "direct" if direct else "shadow",
                            cands[0] if direct else cands, {"level": 2, "decays": decays}))
        else:
            Xw, yw = window(m, a["fixes"]["l3_window_s"], model_wrong and policy.kind == "triage", "l3")
            cand = l3_retrain(champ, Xw, yw, cfg, purge_rows=H if policy.strict_repairs else 0)
            extra_info = {"level": 3, "decays": [None]}
            if use_champ_ref:
                extra_info["train_sec"] = Xw[::RPS].copy()
            pending.append((s + a["delay_s"]["l3"], "direct" if direct else "shadow",
                            cand if direct else [cand], extra_info))
        cooling_until = max(cooling_until, s + a["delay_s"]["l3"] + 1)  # no new decision while a fix runs
        event(s, "fix_started", level=level, input_alarm=input_alarm, model_wrong=model_wrong,
              prior_alarm=prior_alarm, underconf_alarm=underconf_alarm, l1_anesthesia=l1_anesthesia)

    for s in range(n_sec):
        r0, r1 = s * RPS, (s + 1) * RPS
        # 1) fixes that finished computing take effect now
        for item in [p for p in pending if p[0] <= s]:
            pending.remove(item)
            _, action, payload, info = item
            if action == "l1":
                nc = Champion(champ.booster, payload, champ.model_no, champ.cal_no + 1, champ.train_prior)
                promote(s, nc, 1, {**info, "T": round(payload, 3)})
            elif action == "l1_affine":
                T_val, b_val, w_prior = payload
                new_prior = w_prior if policy.fair_gate else champ.train_prior
                nc = Champion(champ.booster, T_val, champ.model_no, champ.cal_no + 1, new_prior, bias=b_val)
                promote(s, nc, 1, {**info, "T": round(T_val, 3), "bias": [round(float(v), 3) for v in b_val]})
            elif action == "direct":
                promote(s, payload, info["level"], {k: v for k, v in info.items() if k != "level"} | {"gated": False})
            else:
                shadow = dict(cands=payload, decays=info["decays"], start=r0,
                              end=r0 + a["gate"]["shadow_s"] * RPS, P=[[] for _ in payload],
                              champ_P=[], level=info["level"],
                              train_sec=info.get("train_sec"))
                event(s, "shadow_start", level=info["level"])

        if hooks is not None and not hooks.begin_second(s, bank, champ):
            break

        # 2) fast path: predict this second's rows (logged before outcomes exist)
        Xs = X[r0:r1]
        if not np.isfinite(Xs).all():
            raise ValueError(f"invalid features in second {s}")
        if bank is not None:
            p_ens_cur, p_raw_cur, p_ad_cal_cur = bank.predict(Xs)
            cur_head_P = bank._last_head_P
            P[r0:r1] = p_ens_cur
            wd = bank.weight_dict()
            sec["w_calm"][s] = wd["calm"]
            sec["w_stressed"][s] = wd["stressed"]
            sec["w_adapted"][s] = wd["adapted"]
            sec["w_defensive"][s] = wd["defensive"]
        elif policy.raw_surprise:
            p_raw_cur, p_ad_cal_cur = champ.raw_and_proba(Xs)
            cur_head_P = None
            P[r0:r1] = p_ad_cal_cur
        else:
            p_ad_cal_cur = champ.proba(Xs)
            cur_head_P = None
            P[r0:r1] = p_ad_cal_cur
        vidx[r0:r1] = len(versions) - 1
        # Decide before consuming the next block of labels. A high temperature
        # remains a repair signal even after the display/risk flag recovers.
        high_temp = policy.raw_surprise and champ.T > policy.l1_t_escalate
        defensive = bank.defensive_weight if bank is not None else 0.0
        blocked = (sm.model_wrong() or (policy.raw_surprise and (l1_anesthesia or model_wrong))
                   or defensive >= policy.def_trust_thresh)
        recovered = False
        if recovery is not None:
            # The normal skill log is populated once a minute. Read the rolling
            # window without calling evaluate(), which mutates the alarm streak.
            # Immediately after promotion one old prediction still has to mature.
            age = s - champion_since
            skill = skill_mon.skill if high_temp and age > skill_mon.window_s else np.nan
            recovered = recovery.update(high_temperature=high_temp, blocked=blocked,
                                        defensive_weight=defensive, skill=skill)
            sec["temperature"][s] = champ.T
            sec["trust_skill"][s] = skill
            sec["trust_blocked"][s] = blocked
            sec["trust_clear_s"][s] = recovery.clear_s
            sec["trust_recovered"][s] = recovered
        lowt[r0:r1] = blocked or (high_temp and not recovered)
        if shadow is not None and r0 < shadow["end"]:
            shadow["champ_P"].append(p_ad_cal_cur)
            for k, c in enumerate(shadow["cands"]):
                shadow["P"][k].append(c.proba(Xs))

        # 3) slow path inputs: KS sees inputs at once; outcomes mature 1 s later
        ks.push(Xs[0])
        if s >= 1:
            m0, m1 = r0 - H, r1 - H
            check_labels(y[m0:m1])
            ym = y[m0:m1].astype(int)
            # When Hedge is active, monitors watch the active `adapted` head so Hedge shifting
            # to Defensive cannot anesthetize TRIAGE's slow-path L2/L3 escalation.
            pm = (p_ad_cal_prev if (bank is not None and p_ad_cal_prev is not None)
                  else P[m0:m1].astype(np.float64))
            ll = row_log_loss(ym, pm)
            sig = ll - row_entropy(pm) if policy.use_surprise else ll
            sm.update(float(sig.mean()))
            if policy.raw_surprise and p_raw_prev is not None:
                ll_raw = row_log_loss(ym, p_raw_prev)
                sig_raw = ll_raw - row_entropy(p_raw_prev) if policy.use_surprise else ll_raw
                sm_raw.update(float(sig_raw.mean()))
                skill_mon.update(float(ll.mean()), np.bincount(ym, minlength=3))
            if policy.prior_check:
                yf = np.bincount(ym, minlength=3) / len(ym)
                pmon.update(pm.mean(0), yf)
            if bank is not None and prev_head_P is not None:
                bank.update(ym, prev_head_P=prev_head_P)
        if policy.raw_surprise or bank is not None:
            p_raw_prev = p_raw_cur
            p_ad_cal_prev = p_ad_cal_cur
            prev_head_P = cur_head_P
        m = r1 - H  # rows [0, m) have known outcomes

        # 4) shadow gate once the whole shadow block has matured
        if shadow is not None and m >= shadow["end"]:
            st, en = shadow["start"], shadow["end"]
            champ_shadow_p = (np.vstack(shadow["champ_P"]).astype(np.float64)
                              if (bank is not None and shadow["champ_P"])
                              else P[st:en].astype(np.float64))
            # every candidate is judged on the same unseen block; the best one that passes wins
            best = None
            for k, c in enumerate(shadow["cands"]):
                cp = np.vstack(shadow["P"][k]).astype(np.float64)
                ok_k, info_k = gate(
                    champ_shadow_p, cp, y[st:en].astype(int), champ.train_prior,
                    a["gate"]["margin"], a["gate"]["recall_tol"],
                    fair_prior=policy.fair_gate, cand_prior=c.train_prior,
                    require_directions=policy.strict_repairs,
                )
                if shadow["decays"][k] is not None:
                    info_k["decay"] = shadow["decays"][k]
                if best is None or (ok_k, -info_k["ll_candidate"]) > (best[0], -best[1]["ll_candidate"]):
                    best = (ok_k, info_k, c)
            ok, info = best[0], best[1]
            if len(shadow["cands"]) > 1:
                info["n_candidates"] = len(shadow["cands"])
            if ok:
                if shadow.get("train_sec") is not None:
                    info["train_sec"] = shadow["train_sec"]
                promote(s, best[2], shadow["level"], {"gated": True, **info})
            else:
                rejected_level = shadow["level"]
                last_fix = (shadow["level"], s)
                ks_rejected_at = (s, shadow["level"])
                if shadow["level"] == 3 and l1_anesthesia and not sm.model_wrong():
                    # Full L3 could not beat the damped L1 tourniquet on unseen data (e.g. unlearnable noise):
                    # Stop repeated L3 attempts. Elevated T still needs evidence for trust recovery.
                    l1_anesthesia = False
                cooling_until = max(cooling_until, s + a["cooldown_s"])
                event(s, "reject", level=shadow["level"], **info)
            shadow = None

        # 5) once a minute: checks -> decision
        if s > 0 and s % a["decision_every_s"] == 0:
            ia, nshift, D = ks.evaluate()
            if D is not None:
                log.ks_evals.append((s, [round(float(v), 4) for v in D]))
            prev_ia = input_alarm
            input_alarm = ia and policy.use_ks
            if input_alarm and not prev_ia:
                ks_onset_s = max(0, s - a["ks"]["recent_s"])
            elif not input_alarm:
                ks_onset_s = None

            if policy.raw_surprise:
                skill_collapsed, cur_skill = skill_mon.evaluate()
                sec["skill"][s] = 0.0 if not np.isfinite(cur_skill) else cur_skill
                # Severe skill inversion: model is strictly worse than rolling class frequencies
                # (NLL > 1.05 * H(pi_w)) AND surprise is non-negative (not a pure shift to flat!)
                severe_inversion = (
                    skill_collapsed and np.isfinite(cur_skill)
                    and cur_skill < -0.05 and sm.minute_mean > 0.0
                )
                # Post-L1 anesthesia: L1 inflated T > l1_t_escalate, or calibrated model lost all skill
                post_l1_dead = (
                    (champ.cal_no > 0 and skill_collapsed)
                    or (champ.T > policy.l1_t_escalate and (skill_collapsed or sm_raw.model_wrong()))
                )
                anesthesia_wrong = bool(l1_anesthesia or severe_inversion or post_l1_dead)
            else:
                skill_collapsed = False
                anesthesia_wrong = False

            model_wrong = sm.model_wrong() or anesthesia_wrong
            raw_underconf = policy.two_sided_surprise and sm.underconfident() and (not model_wrong)
            underconf_streak = underconf_streak + 1 if raw_underconf else 0
            underconf_alarm = underconf_streak >= 2

            if policy.prior_check:
                pa, ptv = pmon.evaluate()
                prior_alarm = pa
                sec["prior_tv"][s] = ptv
            else:
                prior_alarm = False
            sec["ks_n"][s] = nshift
            if input_alarm:
                event(s, "input_alarm", n_features=nshift)
            if model_wrong:
                event(s, "model_wrong", minute_mean=round(sm.minute_mean, 4),
                      raw_minute_mean=round(sm_raw.minute_mean, 4) if policy.raw_surprise else None,
                      l1_anesthesia=anesthesia_wrong)
            if underconf_alarm:
                event(s, "underconfident", minute_mean=round(sm.minute_mean, 4))
            if prior_alarm:
                event(s, "prior_alarm", tv=round(float(sec["prior_tv"][s]), 4))
            busy = s < cooling_until or shadow is not None or pending
            if policy.kind == "triage" and not sm.up_flag and not anesthesia_wrong and a.get("forget_when_recovered", False):
                last_fix, rejected_level = None, -1  # surprise back to normal: escalation starts afresh
            if policy.kind == "scheduled":
                if s % a["scheduled_every_s"] == 0 and not pending:
                    start_fix(s, 3, m, direct=True)
            elif policy.kind == "retrain_on_alarm":
                if (input_alarm or model_wrong) and not busy:
                    start_fix(s, 3, m, direct=True)
            elif policy.kind == "triage" and not busy:
                level = {(False, False): 0, (True, False): 1, (False, True): 2, (True, True): 3}[(input_alarm, model_wrong)]
                if (prior_alarm or underconf_alarm) and level == 0:
                    level = 1
                if model_wrong and last_fix is not None and s - last_fix[1] >= a["escalate_after_s"]:
                    level = max(level, min(last_fix[0] + 1, 3))
                if model_wrong and rejected_level >= 0:
                    level = max(level, min(rejected_level + 1, 3))
                if policy.raw_surprise and anesthesia_wrong and level < 2:
                    # L1 already failed / inflated T beyond threshold -> jump straight to L2 (or L3 if inputs also shifted)
                    level = 3 if input_alarm else 2
                if policy.ks_escalate and input_alarm and not model_wrong:
                    ks_recent[:] = [(t, lv) for t, lv in ks_recent if s - t <= 1800]
                    if ks_rejected_at is not None and s - ks_rejected_at[0] <= 1800:
                        if ks_rejected_at[1] < 3:
                            level = max(level, ks_rejected_at[1] + 1)
                    elif ks_recent:
                        level = max(level, min(max(lv for _, lv in ks_recent) + 1, 3))
                if policy.force_l3 and level > 0:
                    level = 3
                if level > 0:
                    if policy.ks_escalate and input_alarm and not model_wrong:
                        ks_recent.append((s, level))
                    start_fix(s, level, m, direct=not policy.use_gate)

        sec["input_alarm"][s] = input_alarm
        sec["model_wrong"][s] = model_wrong
        sec["prior_alarm"][s] = prior_alarm
        sec["underconfident"][s] = underconf_alarm
        sec["l1_anesthesia"][s] = l1_anesthesia
        sec["ewma"][s] = sm.ewma
        sec["minute_mean"][s] = sm.minute_mean
        if policy.raw_surprise:
            sec["raw_minute_mean"][s] = sm_raw.minute_mean
        if hooks is not None:
            hooks.end_second(s, log, bank, champ)

    log.versions = versions
    return log
