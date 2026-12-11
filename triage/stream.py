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

from triage.adapt import Champion, fit_affine_l1, fit_temperature, gate, l2_refit, l3_retrain
from triage.checks import KSMonitor, PriorMonitor, SurpriseMonitor
from triage.models import row_entropy, row_log_loss

H = 10  # label horizon in rows (1 s)
RPS = 10  # rows per second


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


@dataclass
class RunLog:
    P: np.ndarray
    version_idx: np.ndarray
    low_trust: np.ndarray
    sec: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    versions: list = field(default_factory=list)
    ks_evals: list = field(default_factory=list)   # (second, KS stat per feature)


def simulate(X: np.ndarray, y: np.ndarray, champ: Champion, ks_thresholds: np.ndarray, tau: float,
             cfg: dict, policy: Policy, prior_tau: float | None = None) -> RunLog:
    a = cfg["adapt"]
    n_sec = len(y) // RPS
    n = n_sec * RPS
    P = np.zeros((n, 3), np.float32)
    vidx = np.zeros(n, np.int16)
    lowt = np.zeros(n, bool)
    sec = {k: np.zeros(n_sec, np.float32) for k in
           ("ks_n", "input_alarm", "model_wrong", "ewma", "minute_mean", "prior_tv", "prior_alarm")}
    log = RunLog(P, vidx, lowt, sec)
    versions = [champ.version]

    ks = KSMonitor(X.shape[1], a["ks"]["ref_s"], a["ks"]["recent_s"], a["ks"]["min_features"],
                   a["ks"]["consecutive"], a["ks"]["quantile"])
    ks.thresholds = ks_thresholds
    sm = SurpriseMonitor(tau, a["surprise"]["adwin_delta"], a["surprise"]["adwin_clock"],
                         a["surprise"]["ewma_halflife_s"], a["surprise"]["window_s"])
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

    def event(s, kind, **kw):
        log.events.append(dict(second=int(s), kind=kind, version=champ.version, **kw))

    def window(m, w_s, after_change: bool = False, level: str = "l2"):
        """Last w_s seconds of matured rows. For a model-wrong fix with a change point,
        only rows after the change (but at least `min_post_change_s`): training on mostly
        pre-change rows teaches the old relationship again."""
        if after_change and sm.change_t is not None and a["fixes"].get("since_change", False):
            since = max(m // RPS - sm.change_t, a["fixes"]["min_post_change_s"][level])
            w_s = min(w_s, since)
        lo = max(0, m - w_s * RPS)
        return X[lo:m], y[lo:m].astype(int)

    def promote(s, cand, level, info):
        nonlocal champ, cooling_until, last_fix, rejected_level, ks_rejected_at
        champ = cand
        versions.append(champ.version)
        sm.reset_after_fix()
        pmon.reset_after_fix()
        cooling_until = s + a["cooldown_s"]
        last_fix = (level, s)
        rejected_level = -1
        ks_rejected_at = None
        event(s, "promote", level=level, **info)

    def start_fix(s, level, m, direct: bool):
        """Create the fix; it becomes effective after the configured delay."""
        nonlocal cooling_until
        if level == 3:
            l3_times[:] = [t for t in l3_times if s - t < 3600]
            if len(l3_times) >= a["l3_max_per_hour"]:
                event(s, "l3_budget_exhausted")
                return
            l3_times.append(s)
        if level == 1:
            Xw, yw = window(m, a["fixes"]["l1_window_s"])
            if policy.affine_l1:
                T, bias = fit_affine_l1(champ.raw(Xw), yw)
                pending.append((s + a["delay_s"]["l1"], "l1_affine", (T, bias), {}))
            else:
                T = fit_temperature(champ.raw(Xw), yw)
                pending.append((s + a["delay_s"]["l1"], "l1", T, {}))
        elif level == 2:
            Xw, yw = window(m, a["fixes"]["l2_window_s"], model_wrong and policy.kind == "triage")
            decays = a["fixes"]["l2_decay"]
            decays = [decays] if np.isscalar(decays) else list(decays)
            if direct:  # no gate to choose between candidates: use the first decay
                decays = decays[:1]
            cands = [l2_refit(champ, Xw, yw, d) for d in decays]
            pending.append((s + a["delay_s"]["l2"], "direct" if direct else "shadow",
                            cands[0] if direct else cands, {"level": 2, "decays": decays}))
        else:
            Xw, yw = window(m, a["fixes"]["l3_window_s"], model_wrong and policy.kind == "triage", "l3")
            cand = l3_retrain(champ, Xw, yw, cfg)
            pending.append((s + a["delay_s"]["l3"], "direct" if direct else "shadow",
                            cand if direct else [cand], {"level": 3, "decays": [None]}))
        cooling_until = max(cooling_until, s + a["delay_s"]["l3"] + 1)  # no new decision while a fix runs
        event(s, "fix_started", level=level, input_alarm=input_alarm, model_wrong=model_wrong,
              prior_alarm=prior_alarm)

    for s in range(n_sec):
        r0, r1 = s * RPS, (s + 1) * RPS
        # 1) fixes that finished computing take effect now
        for item in [p for p in pending if p[0] <= s]:
            pending.remove(item)
            _, action, payload, info = item
            if action == "l1":
                nc = Champion(champ.booster, payload, champ.model_no, champ.cal_no + 1, champ.train_prior)
                promote(s, nc, 1, {"T": round(payload, 3)})
            elif action == "l1_affine":
                T_val, b_val = payload
                nc = Champion(champ.booster, T_val, champ.model_no, champ.cal_no + 1, champ.train_prior, bias=b_val)
                promote(s, nc, 1, {"T": round(T_val, 3), "bias": [round(float(v), 3) for v in b_val]})
            elif action == "direct":
                promote(s, payload, info["level"], {"gated": False})
            else:
                shadow = dict(cands=payload, decays=info["decays"], start=r0,
                              end=r0 + a["gate"]["shadow_s"] * RPS, P=[[] for _ in payload], level=info["level"])
                event(s, "shadow_start", level=info["level"])

        # 2) fast path: predict this second's rows (logged before outcomes exist)
        Xs = X[r0:r1]
        P[r0:r1] = champ.proba(Xs)
        vidx[r0:r1] = len(versions) - 1
        lowt[r0:r1] = sm.model_wrong()  # low trust while surprise is confirmed high
        if shadow is not None and r0 < shadow["end"]:
            for k, c in enumerate(shadow["cands"]):
                shadow["P"][k].append(c.proba(Xs))

        # 3) slow path inputs: KS sees inputs at once; outcomes mature 1 s later
        ks.push(Xs[0])
        if s >= 1:
            m0, m1 = r0 - H, r1 - H
            pm, ym = P[m0:m1].astype(np.float64), y[m0:m1].astype(int)
            ll = row_log_loss(ym, pm)
            sig = ll - row_entropy(pm) if policy.use_surprise else ll
            sm.update(float(sig.mean()))
            if policy.prior_check:
                yf = np.bincount(ym, minlength=3) / len(ym)
                pmon.update(pm.mean(0), yf)
        m = r1 - H  # rows [0, m) have known outcomes

        # 4) shadow gate once the whole shadow block has matured
        if shadow is not None and m >= shadow["end"]:
            st, en = shadow["start"], shadow["end"]
            # every candidate is judged on the same unseen block; the best one that passes wins
            best = None
            for k, c in enumerate(shadow["cands"]):
                cp = np.vstack(shadow["P"][k]).astype(np.float64)
                ok_k, info_k = gate(P[st:en].astype(np.float64), cp, y[st:en].astype(int), champ.train_prior,
                                    a["gate"]["margin"], a["gate"]["recall_tol"])
                if shadow["decays"][k] is not None:
                    info_k["decay"] = shadow["decays"][k]
                if best is None or (ok_k, -info_k["ll_candidate"]) > (best[0], -best[1]["ll_candidate"]):
                    best = (ok_k, info_k, c)
            ok, info = best[0], best[1]
            if len(shadow["cands"]) > 1:
                info["n_candidates"] = len(shadow["cands"])
            if ok:
                promote(s, best[2], shadow["level"], {"gated": True, **info})
            else:
                rejected_level = shadow["level"]
                last_fix = (shadow["level"], s)
                ks_rejected_at = (s, shadow["level"])
                cooling_until = max(cooling_until, s + a["cooldown_s"])
                event(s, "reject", level=shadow["level"], **info)
            shadow = None

        # 5) once a minute: checks -> decision
        if s > 0 and s % a["decision_every_s"] == 0:
            ia, nshift, D = ks.evaluate()
            if D is not None:
                log.ks_evals.append((s, [round(float(v), 4) for v in D]))
            input_alarm = ia and policy.use_ks
            model_wrong = sm.model_wrong()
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
                event(s, "model_wrong", minute_mean=round(sm.minute_mean, 4))
            if prior_alarm:
                event(s, "prior_alarm", tv=round(float(sec["prior_tv"][s]), 4))
            busy = s < cooling_until or shadow is not None or pending
            if policy.kind == "triage" and not sm.up_flag and a.get("forget_when_recovered", False):
                last_fix, rejected_level = None, -1  # surprise back to normal: escalation starts afresh
            if policy.kind == "scheduled":
                if s % a["scheduled_every_s"] == 0 and not pending:
                    start_fix(s, 3, m, direct=True)
            elif policy.kind == "retrain_on_alarm":
                if (input_alarm or model_wrong) and not busy:
                    start_fix(s, 3, m, direct=True)
            elif policy.kind == "triage" and not busy:
                level = {(False, False): 0, (True, False): 1, (False, True): 2, (True, True): 3}[(input_alarm, model_wrong)]
                if prior_alarm and level == 0:
                    level = 1
                if model_wrong and last_fix is not None and s - last_fix[1] >= a["escalate_after_s"]:
                    level = max(level, min(last_fix[0] + 1, 3))
                if model_wrong and rejected_level >= 0:
                    level = max(level, min(rejected_level + 1, 3))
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
        sec["ewma"][s] = sm.ewma
        sec["minute_mean"][s] = sm.minute_mean

    log.versions = versions
    return log
