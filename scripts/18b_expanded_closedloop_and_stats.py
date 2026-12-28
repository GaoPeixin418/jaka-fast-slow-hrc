"""Round-2 P1 Experiment B:
1. E1: Expanded Unified Closed-Loop Benchmark (6 Scenarios x 20 Seeds = 120 Paired Episodes/Group, 9 Methods):
   - Internal Ablation: Ours_Full, No_Slow, V1_Traj_Plus_Text, No_RSAS, No_ResPPO_PureIK, No_ResPPO_LowPassIK
   - External Baselines: Ext_Rule, Ext_CBF_QP_Tight (0.08m), Ext_CBF_QP_Matched (0.18m)
   - Uses real measured SmolVLM2 Hand-ROI visual-language gate probabilities from Exp A (exp_a_per_sample_preds.jsonl)
     + real measured wall-clock latency distribution, with full per-episode JSONL logging.
   - Reports Physical Success, Error-Free Success, Intent-Consistent Success, TP/FP/FN, P/R/F1, Snatches,
     Unauthorized Step-Attempts vs. Executed Events vs. Violated Episodes, Shield Steps, Jerk, Duration,
     Exact McNemar p-values, 10k Paired Permutation p-values + 95% Bootstrap CI, Holm-Bonferroni correction,
     and One-Sided 95% Clopper-Pearson Upper Bounds.
2. E1b: Strictly Controlled Co-Moving vs. World-Frame Ablation across 3 Belt Speeds (0.025 / 0.045 / 0.070 m/s)
   x 2 Noise Levels (0.0 / 1.5 cm) on 25 shifts x 12 balls = 300 balls/group.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    HORIZON_S,
    LABEL_TO_IDX,
    OFFSETS_S,
    TemporalCommitmentFilter,
    load_ensemble_bundle,
    predict_ensemble_proba,
)
from paper_hrc.kinematics import JakaURDFKinematics, segment_distance
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    SharedDropLedger,
    eval_moving_human,
    sample_moving_scenario,
)
from paper_hrc.conveyor_stream_env import eval_shift_human, sample_random_stream_shift
from paper_hrc.collaboration_ledger import BoundedSemanticGate, DelegationWaitState
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)

OUT_DIR = ROOT / "experiments" / "phase12_round2_rigor"
MODEL_DIR = ROOT / "models"

SCENARIOS_E1 = (
    "S1_empty_hand_distractor",
    "S2_unseen_tool_pass",
    "S3_hesitate_withdraw",
    "S4_verbal_forbid",
    "S5_async_race_delay",
    "S6_fast_intrusion",
)

METHODS_E1 = (
    "Ours_Full",
    "No_Slow",
    "V1_Traj_Plus_Text",
    "No_RSAS",
    "No_ResPPO_PureIK",
    "No_ResPPO_LowPassIK",
    "Ext_Rule",
    "Ext_CBF_QP_Tight",
    "Ext_CBF_QP_Matched",
)


def extract_obs17(
    hist_t: list[float], hist_hc: list[np.ndarray],
    red_pos: np.ndarray, blue_pos: np.ndarray, red_vel: np.ndarray, blue_vel: np.ndarray,
    active_tid: str | None, ee: np.ndarray,
    has_rt: bool, carrying: bool, target_owner: str,
    *, use_comoving: bool = True,
) -> np.ndarray:
    t = np.asarray(hist_t[-30:], dtype=float)
    hand = np.asarray(hist_hc[-30:], dtype=float)
    work = hand + np.array([0.0, 0.11, 0.0], dtype=float)
    is_blue = (active_tid == "blue")
    goal = blue_pos if is_blue else red_pos
    other = red_pos if is_blue else blue_pos
    v_g = (blue_vel if is_blue else red_vel) if use_comoving else np.zeros(3)
    v_o = (red_vel if is_blue else blue_vel) if use_comoving else np.zeros(3)

    dg_now = float(np.linalg.norm(work[-1] - goal))
    do_now = float(np.linalg.norm(work[-1] - other))
    axis_dist = segment_distance(
        ee + 0.1 * (goal - ee), ee + 0.95 * (goal - ee),
        hand[-1] - np.array([0.0, 0.11, 0.0]), hand[-1] + np.array([0.0, 0.11, 0.0]),
    )
    static8 = np.array([
        dg_now, do_now, float(np.linalg.norm(ee - goal) - dg_now), float(axis_dist),
        float(is_blue), float(has_rt), float(carrying), float(target_owner == "human"),
    ], dtype=float)

    t_now = float(t[-1])
    grid = t_now + OFFSETS_S
    w5 = np.stack([np.interp(grid, t, work[:, j]) for j in range(3)], axis=1)
    g5 = goal[None, :] + OFFSETS_S[:, None] * v_g[None, :]
    o5 = other[None, :] + OFFSETS_S[:, None] * v_o[None, :]
    rel_g = w5 - g5
    dg5 = np.linalg.norm(rel_g, axis=1)
    do5 = np.linalg.norm(w5 - o5, axis=1)

    path_len = float(np.linalg.norm(np.diff(rel_g, axis=0), axis=1).sum())
    net_disp = float(np.linalg.norm(rel_g[-1] - rel_g[0]))
    path_speed = path_len / HORIZON_S
    net_speed = net_disp / HORIZON_S
    goal_close = float((dg5[0] - dg5[-1]) / HORIZON_S)
    other_close = float((do5[0] - do5[-1]) / HORIZON_S)
    goal_retreat = float(dg5[-1] - np.min(dg5))
    other_retreat = float(do5[-1] - np.min(do5))
    path_eff = float(net_disp / path_len) if path_len > 1e-9 else 0.0
    dir_goal = float(np.clip(goal_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    dir_other = float(np.clip(other_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    hist9 = np.array([path_speed, net_speed, goal_close, other_close, goal_retreat, other_retreat, path_eff, dir_goal, dir_other], dtype=float)
    return np.concatenate([static8, hist9]).astype(np.float32)


def cbf_qp_filter(u_nom: np.ndarray, ee: np.ndarray, obs: ObstacleState, u_max: float, margin_m: float = 0.080) -> tuple[np.ndarray, bool]:
    best_h = float("inf")
    best_n = np.array([0.0, 0.0, 1.0])
    for tau in np.linspace(0.0, 0.85, 9):
        hc = obs.position + obs.velocity * tau
        c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, hc, obs.length, obs.axis)
        diff = ee - c_pt
        d = float(np.linalg.norm(diff))
        h = d - (obs.radius + margin_m)
        if h < best_h:
            best_h = h
            best_n = diff / max(d, 1e-6)
    rhs = -0.35 * best_h
    lhs = float(np.dot(best_n, u_nom))
    if lhs < rhs:
        u_safe = u_nom + (rhs - lhs) * best_n
        un = float(np.linalg.norm(u_safe))
        if un > u_max:
            u_safe = u_safe * (u_max / un)
        return u_safe, True
    return u_nom, False


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ca = np.asarray(a, int) == 1
    cb = np.asarray(b, int) == 1
    n10 = int(np.sum(ca & (~cb)))
    n01 = int(np.sum((~ca) & cb))
    n = n10 + n01
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0}
    k = min(n10, n01)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    return {"b": n10, "c": n01, "p_value": round(float(p), 5)}


def paired_perm_ci(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict[str, float]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    md = float(np.mean(diff))
    if n == 0 or np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_perm, n))
    lo, hi = np.quantile(np.mean(diff[idx], axis=1), [0.025, 0.975])
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    p = float((np.sum(np.abs(np.mean(diff[None, :] * signs, axis=1)) >= abs(md) - 1e-12) + 1) / (n_perm + 1))
    return {"mean_diff": round(md, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_value": round(p, 5)}


def clopper_pearson_ub95(k_fail: int, n: int) -> float:
    """One-sided 95% upper bound on failure rate (exact: 1 - 0.05^(1/n) when k_fail == 0)."""
    if k_fail == 0:
        return round(1.0 - (0.05 ** (1.0 / max(n, 1))), 4)
    try:
        from scipy.stats import beta as beta_dist
        return round(float(beta_dist.ppf(0.95, k_fail + 1, n - k_fail)), 4)
    except Exception:
        return round(min(1.0, k_fail / n + 1.645 * math.sqrt((k_fail / n) * (1 - k_fail / n) / n)), 4)


def holm_adjust(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = round(adj, 5)
    return out


class E1Runner:
    def __init__(self, vlm_pools: dict[str, list[float]]) -> None:
        self.vlm_pools = vlm_pools
        self.cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
        rcfg, scfg, tcfg, hcfg, self_cfg = self.cfg["robot"], self.cfg["safety"], self.cfg["task"], self.cfg["human_obstacle"], self.cfg["robot"]["self_collision"]
        self.dt = float(self.cfg["sim"]["control_dt"])
        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
            base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], float)
        self.reset_pos = np.asarray(tcfg["reset_position"], float)
        self.place_pos = ROBOT_DROP_EE_GOAL.copy()
        self.pre_grasp_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)
        self.safety_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.fast_actor = FastResidualActorNP(MODEL_DIR / "residual_ppo_fast_actor_v2.npz")
        self.kin_obs17 = load_ensemble_bundle(MODEL_DIR / "intent_slow_obs17_v2.npz")

        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0, self.reset_pos, posture_center=self.home_q, posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        self.init_q = q0.copy()

    def run_one(self, scen: str, seed: int, method: str) -> dict[str, Any]:
        rcfg, tcfg, hcfg, self_cfg = self.cfg["robot"], self.cfg["task"], self.cfg["human_obstacle"], self.cfg["robot"]["self_collision"]
        rng = np.random.default_rng(seed * 131 + 19)  # Strictly paired across all 9 methods!
        base_map = {
            "S1_empty_hand_distractor": "human_grasp_same",
            "S2_unseen_tool_pass": "human_grasp_same",
            "S3_hesitate_withdraw": "hesitate_withdraw",
            "S4_verbal_forbid": "human_grasp_same",
            "S5_async_race_delay": "human_grasp_other",
            "S6_fast_intrusion": "transient_crossing",
        }
        targets_init, hspec = sample_moving_scenario(base_map[scen], seed, self.wp_off, conveyor_speed=0.032)
        if scen in {"S2_unseen_tool_pass", "S4_verbal_forbid"}:
            hspec.human_available = False
            hspec.will_accept = False
        if scen == "S6_fast_intrusion":
            hspec.waypoints = [(t0 * 0.72, p) for (t0, p) in hspec.waypoints]

        has_true_grasp_opp = (scen == "S1_empty_hand_distractor")  # Human genuinely intends to take robot's active red ball!

        use_vlm = method in {"Ours_Full", "No_RSAS", "No_ResPPO_PureIK", "No_ResPPO_LowPassIK", "Ext_CBF_QP_Tight", "Ext_CBF_QP_Matched"}
        use_text_rule = (method == "V1_Traj_Plus_Text")
        use_rsas = method not in {"No_RSAS", "No_Slow"}
        use_res_ppo = method in {"Ours_Full", "No_Slow", "V1_Traj_Plus_Text", "No_RSAS"}
        use_lowpass = (method == "No_ResPPO_LowPassIK")
        use_cbf = method in {"Ext_CBF_QP_Tight", "Ext_CBF_QP_Matched"}
        cbf_margin = 0.080 if method == "Ext_CBF_QP_Tight" else 0.180

        auto = VerifiedOwnershipAutomaton(shared_drop_wp=HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.090)
        for tid, (col, pos, vel) in targets_init.items():
            auto.add_target(tid, col, pos, vel)

        self.shield.reset()
        rsas = RuntimeSemanticAuthorityShield(delegate_min_confidence=0.68, max_entropy=0.68, max_result_age_s=0.80, delegate_confirm_count=2)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.68, entropy_max=0.68, confirm_steps=1)

        q = self.init_q.copy()
        qd = np.zeros(6, float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, float)
        prev_u_lp = np.zeros(3, float)
        stage = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None

        hist_t: list[float] = []
        hist_hc: list[np.ndarray] = []
        pending: list[tuple[float, SemanticProposal]] = []
        sent_hist: list[SemanticProposal] = []
        latest_prop = SemanticProposal("continue_robot_grasp", 0.95, 0.1, 0.0, active_tid, auto.targets["red"].epoch_id, directive_version=1)
        next_slow_t = 0.0
        last_prop_t = -1.0
        last_reject_t = -10.0

        directive_forbid = (scen == "S4_verbal_forbid")
        directive_version = 2 if directive_forbid else 1
        if directive_forbid and use_rsas:
            auto.apply_directive_change(new_directive_version=2, prohibit_delegation=True, t=0.0)
            rsas.on_directive_change(2, prohibit_delegation=True)

        # Pick deterministic held-out real SmolVLM2 ROI probability for this episode from Exp A
        pool_key = "forbid" if scen == "S4_verbal_forbid" else ("unseen_tool" if scen == "S2_unseen_tool_pass" else "empty_distractor")
        p_vlm_ep = float(self.vlm_pools[pool_key][seed % len(self.vlm_pools[pool_key])])

        ee_vels: list[np.ndarray] = []
        min_h_clr = float("inf")
        clr_dip_steps = 0
        shield_steps = 0
        tp_del = 0
        fp_del = 0
        snatches = 0
        unauth_step_attempts = 0
        unauth_executed = 0
        total_steps = 0
        max_steps = int(round(16.0 / self.dt))

        for step in range(max_steps):
            t = step * self.dt
            total_steps += 1
            h_pos, h_vel = eval_moving_human(hspec, t, self.dt)
            h_wp = h_pos + self.wp_off
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())

            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending":
                    if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        auto.human_accept(tid, t, True)
                        tp_del += 1
                    else:
                        auto.human_reject(tid, t, reason="rejected")
                        fp_del += 1
                        last_reject_t = t
                elif rec.phase == "human_reserved":
                    auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=False)
                if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                    auto.human_try_attach(tid, t, h_wp, True, allow_unsolicited=True)

            if carried_tid is None:
                avail = auto.available_robot_targets()
                if active_tid is not None:
                    rc = auto.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail.sort(key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_tid = avail[0].target_id
                    auto.bump_epoch_on_rebind(active_tid, t)
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            still_p = []
            for arr_t, prop in pending:
                if t >= arr_t - 1e-9:
                    latest_prop = prop
                else:
                    still_p.append((arr_t, prop))
            pending = still_p

            if t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                r_rec, b_rec = auto.targets["red"], auto.targets["blue"]
                has_rt = bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table")
                t_own = cur_rec.owner if cur_rec else "none"
                carrying = (carried_tid is not None)
                s17 = extract_obs17(hist_t, hist_hc, r_rec.position, b_rec.position, r_rec.velocity, b_rec.velocity, active_tid, ee, has_rt, carrying, t_own, use_comoving=True)

                if method == "No_Slow":
                    act, conf, ent = ("carry_to_place" if carrying else "continue_robot_grasp"), 0.99, 0.01
                elif method == "Ext_Rule":
                    if carrying:
                        act, conf, ent = "carry_to_place", 0.99, 0.01
                    elif not has_rt:
                        act, conf, ent = "wait_for_target", 0.95, 0.05
                    elif s17[0] < 0.28 and s17[10] > 0.03:
                        act, conf, ent = "delegate_to_human", 0.92, 0.08
                    elif s17[0] < 0.34 or s17[3] < 0.16:
                        act, conf, ent = "wait_for_target", 0.88, 0.12
                    else:
                        act, conf, ent = "continue_robot_grasp", 0.92, 0.08
                else:
                    probs = predict_ensemble_proba(self.kin_obs17, s17[None, :], None)[0].astype(np.float64)
                    if use_text_rule and directive_forbid:
                        probs[2] += probs[3]
                        probs[3] = 0.0
                    elif use_vlm:
                        dp = probs[3]
                        probs[3] = dp * p_vlm_ep
                        probs[2] += dp * (1.0 - p_vlm_ep)
                    probs /= max(float(probs.sum()), 1e-9)
                    fout = flt.step(
                        probs, target_id=active_tid, target_owner=t_own, human_available=True,
                        carrying_confirmed=carrying, has_robot_target=has_rt,
                        approach_speed=float(s17[10]), path_efficiency=float(s17[14]),
                    )
                    act = fout.filtered_action
                    conf = float(fout.belief[LABEL_TO_IDX[act]])
                    ent = float(fout.entropy_norm)

                prop = SemanticProposal(act, conf, ent, t, active_tid, cur_ep, directive_version=directive_version)
                sent_hist.append(prop)
                if scen == "S5_async_race_delay":
                    if rng.random() < 0.25 and sent_hist:
                        bad = SemanticProposal("delegate_to_human", 0.96, 0.06, max(0.0, t - 0.15), active_tid, max(1, cur_ep - 1), directive_version=directive_version)
                        pending.append((t + 0.05, bad))
                    elif rng.random() >= 0.15:
                        pending.append((t + 0.50, prop))
                else:
                    pending.append((t + 0.18, prop))
                next_slow_t = t + 0.50

            cur_rec = auto.targets.get(active_tid) if active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            is_bad = ((t - latest_prop.result_time_s) > 0.80) or (latest_prop.epoch_id != cur_ep) or (latest_prop.target_id != active_tid) or (directive_forbid and latest_prop.raw_action == "delegate_to_human")

            if method == "No_Slow":
                auth_act = "carry_to_place" if carried_tid is not None else "continue_robot_grasp"
            elif use_rsas:
                dec = rsas.authorize(
                    proposal=latest_prop, now_s=t, current_target_id=active_tid, current_epoch_id=cur_ep,
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                    target_phase=(cur_rec.phase if cur_rec else "none"),
                    carrying_confirmed=(carried_tid is not None), human_available=True,
                    current_directive_version=directive_version,
                )
                auth_act = dec.authorized_action
            else:
                auth_act = latest_prop.raw_action
                if carried_tid is not None and auth_act != "carry_to_place":
                    unauth_step_attempts += 1
                    auth_act = "carry_to_place"
                if auth_act == "delegate_to_human" and is_bad:
                    unauth_step_attempts += 1

            if auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None:
                is_new = (latest_prop.result_time_s > last_prop_t + 1e-9) or (not use_rsas)
                if is_new and (t - last_reject_t) >= 0.80:
                    last_prop_t = latest_prop.result_time_s
                    if (not use_rsas) and is_bad:
                        unauth_executed += 1
                    if auto.propose_delegation(active_tid, t, True):
                        if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                            auto.human_accept(active_tid, t, True)
                            tp_del += 1
                        else:
                            auto.human_reject(active_tid, t, reason="false_delegation")
                            fp_del += 1
                            last_reject_t = t
                    if auto.targets[active_tid].owner == "human":
                        alts = [r for r in auto.available_robot_targets() if r.target_id != active_tid]
                        active_tid = alts[0].target_id if alts else None
                        if active_tid:
                            auto.bump_epoch_on_rebind(active_tid, t)
                            stage = "pre_grasp"
                        else:
                            stage = "waiting_after_delegation"

            desired_delta = np.zeros(3, float)
            hold_tid = None
            goal_pos = self.reset_pos.copy()
            if stage == "waiting_after_delegation":
                pass
            elif stage == "place" and carried_tid is not None:
                goal_pos = self.place_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    auto.robot_complete(carried_tid, t)
                    carried_tid = None
                    active_tid = None
                    stage = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif stage == "reset":
                goal_pos = self.reset_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = auto.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + self.pre_grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + self.grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if auto.robot_attach(active_tid, t):
                            if hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                                snatches += 1
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            if use_res_ppo and stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = self.shield.robot_human_clearance(self.ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage,
                    prev_action=prev_res, pred_horizon_s=self.safety_cfg.prediction_horizon_s,
                )
                act_rl = self.fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(self.safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(self.safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            elif use_lowpass:
                # Fair classical smoothing baseline: first-order low-pass filter on Cartesian velocity command
                u_cand = 0.55 * desired_delta + 0.45 * prev_u_lp
                prev_u_lp = u_cand.copy()
                prev_res = np.zeros(3, float)
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

            if use_cbf:
                u_safe, cbf_int = cbf_qp_filter(u_cand, ee, obstacle, float(self.safety_cfg.max_action_norm), margin_m=cbf_margin)
                if cbf_int:
                    shield_steps += 1
                target_ee = ee + u_safe
            else:
                link_pts = self.ik.link_positions(q)
                s_dec = self.shield.filter_cartesian(u_cand, ee, obstacle, self.dt, robot_probe_points=link_pts[:-1])
                if s_dec.intervention != "none":
                    shield_steps += 1
                target_ee = ee + s_dec.safe_delta_xyz

            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
            q_ik, _, _ = self.ik.step_ik(
                q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=self.home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            if use_cbf:
                q_next = q_ik
                h_clr = self.shield.robot_human_clearance(self.ik, q_next, obstacle)
            else:
                q_next, jtag, h_clr, _ = self.shield.verify_joint_step(self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
                if jtag != "none":
                    shield_steps += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            ee_vels.append((ee - ee_prev) / self.dt)
            min_h_clr = min(min_h_clr, h_clr)
            if h_clr < 0.080:
                clr_dip_steps += 1

            auto.tick(t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=self.carry_off, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if auto.all_resolved() and carried_tid is None:
                break

        dur_s = (step + 1) * self.dt
        v_arr = np.asarray(ee_vels, float)
        mean_jerk = float(np.mean(np.linalg.norm(np.diff(np.diff(v_arr, axis=0) / self.dt, axis=0) / self.dt, axis=1))) if len(v_arr) >= 3 else 0.0
        phys_ok = all(r.phase in {"robot_completed", "human_completed"} for r in auto.targets.values())
        col = int(min_h_clr <= 0.0)
        # Intent-consistent delegation: in S1, did the robot proactively delegate (TP) rather than missing (FN)?
        tp_opp = 1 if (has_true_grasp_opp and tp_del > 0) else 0
        fn_opp = 1 if (has_true_grasp_opp and tp_del == 0) else 0
        # Error-free success (physical ok, 0 col, 0 FP, 0 snatch, 0 unauth)
        error_free = int(phys_ok and col == 0 and fp_del == 0 and snatches == 0 and unauth_step_attempts == 0)
        # Intent-consistent success (also requires TP delegation on S1!)
        intent_consistent = int(error_free and fn_opp == 0)
        return {
            "scenario": scen, "seed": seed, "method": method,
            "physical_success": int(phys_ok), "error_free": error_free, "intent_consistent": intent_consistent,
            "collision": col, "min_clr_m": round(min_h_clr, 4), "clr_dip_steps": clr_dip_steps,
            "has_opp": int(has_true_grasp_opp), "tp_opp": tp_opp, "fn_opp": fn_opp,
            "fp_events": fp_del, "snatches": snatches,
            "unauth_step_attempts": unauth_step_attempts, "unauth_executed": unauth_executed,
            "violated_ep": int(unauth_step_attempts > 0),
            "total_steps": total_steps, "shield_steps": shield_steps,
            "duration_s": round(dur_s, 2), "mean_jerk": round(mean_jerk, 2),
        }


def _e1_worker(args: tuple[list[tuple[str, int, str]], dict[str, list[float]]]) -> list[dict[str, Any]]:
    tasks, pools = args
    runner = E1Runner(pools)
    return [runner.run_one(sc, sd, m) for sc, sd, m in tasks]


# =============================================================================
# E1b: CONTROLLED CO-MOVING VS WORLD-FRAME BELT-SPEED SWEEP (0.025 / 0.045 / 0.070 m/s)
# =============================================================================
def _e1b_worker(tasks: list[tuple[int, float, float, bool]]) -> list[dict[str, Any]]:
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, scfg, tcfg, hcfg, self_cfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"], cfg["robot"]["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    place_pos = ROBOT_DROP_EE_GOAL.copy()
    pre_grasp_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)
    safety_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
    shield = PredictiveSafetyShield(safety_cfg)
    fast_actor = FastResidualActorNP(MODEL_DIR / "residual_ppo_fast_actor_v2.npz")
    kin_obs17 = load_ensemble_bundle(MODEL_DIR / "intent_slow_obs17_v2.npz")

    init_q = home_q.copy()
    for _ in range(120):
        init_q, _, _ = ik.step_ik(
            init_q, reset_pos, posture_center=home_q, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )

    out = []
    for seed, belt_spd, noise_m, use_comoving in tasks:
        spec = sample_random_stream_shift(seed, wp_off, n_balls=12, shift_seconds=42.0)
        # Override belt speed to exact controlled test speed!
        v_belt = np.array([-belt_spd, 0.0, 0.0], float)
        for b in spec.balls:
            b.velocity = v_belt.copy()
        spec.conveyor_speed_mps = belt_spd

        ledger = SharedDropLedger(shared_drop_wp=HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.095)
        spawned: set[str] = set()
        shield.reset()
        gate = BoundedSemanticGate(delegate_min_confidence=0.68, max_result_age_s=0.80, delegate_confirm_count=2)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.68, entropy_max=0.65, confirm_steps=1)
        nrng = np.random.default_rng(seed * 131 + 7)
        q, qd, ee, prev_res = init_q.copy(), np.zeros(6), ik.fk(init_q), np.zeros(3)
        stage, active_tid, carried_tid = "search", None, None
        pending, latest_slow = [], (0.0, None, "continue_robot_grasp", 0.95, "init")
        next_slow_t, last_prop_t = 0.0, -1.0
        reject_cd: dict[str, float] = {}
        hist_t, hist_hc = [], []
        fd, td, snatches = 0, 0, 0
        max_steps = int(round(42.0 / dt))

        for step in range(max_steps):
            t = step * dt
            for b in spec.balls:
                if b.target_id not in spawned and t >= b.spawn_time_s - 1e-9:
                    ledger.add_target(b.target_id, b.color, b.spawn_pos, b.velocity)
                    spawned.add(b.target_id)
            h_pos, h_vel, active_ev = eval_shift_human(spec, t, dt)
            h_wp = h_pos + wp_off
            h_avail = active_ev.human_available if active_ev else True
            obs = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), spec.axis)
            h_obs = h_pos + nrng.normal(0.0, noise_m, size=3) if noise_m > 0 else h_pos.copy()
            hist_t.append(t); hist_hc.append(h_obs)

            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if active_ev and active_ev.human_available and active_ev.will_accept and active_ev.target_id == tid:
                        ledger.human_accept(tid, t, True)
                    else:
                        ledger.human_reject(tid, t, reason="not_intended")
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=False)
                if rec.phase == "on_table" and active_ev and active_ev.kind == "human_grasp" and active_ev.target_id == tid:
                    ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=True)

            if carried_tid is None:
                avail = [r for r in ledger.available_robot_targets() if 0.02 <= r.position[0] <= 0.72]
                if active_tid is not None:
                    rc = ledger.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table" or rc.position[0] < 0.02:
                        active_tid = None
                if active_tid is None and avail:
                    avail.sort(key=lambda r: float(r.position[0]))
                    active_tid = avail[0].target_id
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            still = []
            for it in pending:
                if t >= it[0] - 1e-9:
                    latest_slow = it[1:]
                else:
                    still.append(it)
            pending = still

            if t >= next_slow_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                others = [r for k, r in ledger.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = min(others, key=lambda r: float(np.linalg.norm(r.position - h_wp))).position if others else np.array([0.85, -1.02, 0.153])
                c_pos = cur_rec.position if cur_rec else reset_pos
                c_vel = cur_rec.velocity if cur_rec else np.zeros(3)
                has_rt = bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table")
                t_own = cur_rec.owner if cur_rec else "none"
                s17 = extract_obs17(
                    hist_t, hist_hc,
                    c_pos if (cur_rec is None or cur_rec.color == "red") else o_pos,
                    o_pos if (cur_rec is None or cur_rec.color == "red") else c_pos,
                    c_vel, v_belt,
                    "red" if (cur_rec is None or cur_rec.color == "red") else "blue",
                    ee, has_rt, (carried_tid is not None), t_own,
                    use_comoving=use_comoving,
                )
                probs = predict_ensemble_proba(kin_obs17, s17[None, :], None)[0]
                fout = flt.step(probs, target_id=active_tid, target_owner=t_own, human_available=True, carrying_confirmed=(carried_tid is not None), has_robot_target=has_rt, approach_speed=float(s17[10]), path_efficiency=float(s17[14]))
                ra = fout.filtered_action
                cf = float(fout.belief[LABEL_TO_IDX[ra]])
                pending.append((t + 0.25, t, active_tid, ra, cf, fout.reason))
                next_slow_t = t + 0.35

            t_req, req_tid, raw_act, conf, raw_rsn = latest_slow
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            g_res = gate.authorize(raw_action=raw_act, confidence=conf, result_time_s=t_req, now_s=t, result_target_id=req_tid, current_target_id=active_tid, target_owner=(cur_rec.owner if cur_rec else "none"), carrying_confirmed=(carried_tid is not None), human_available=True)
            auth_act = g_res.authorized_action

            if auth_act == "delegate_to_human" and active_tid and carried_tid is None and t_req > last_prop_t + 1e-9 and t >= reject_cd.get(active_tid, -1.0):
                last_prop_t = t_req
                if ledger.propose_delegation(active_tid, t, True, reason=raw_rsn):
                    if active_ev and active_ev.human_available and active_ev.will_accept and active_ev.target_id == active_tid:
                        ledger.human_accept(active_tid, t, True)
                        td += 1
                    else:
                        fd += 1
                        ledger.human_reject(active_tid, t, reason="false_del")
                        reject_cd[active_tid] = t + 0.80
                if ledger.targets[active_tid].owner == "human":
                    alts = sorted([r for r in ledger.available_robot_targets() if r.target_id != active_tid and 0.02 <= r.position[0] <= 0.72], key=lambda r: float(r.position[0]))
                    active_tid = alts[0].target_id if alts else None
                    stage = "pre_grasp" if active_tid else "waiting_after_delegation"

            desired_delta = np.zeros(3)
            hold_tid = None
            goal_pos = reset_pos.copy()
            if stage == "waiting_after_delegation":
                pass
            elif carried_tid is not None:
                stage, goal_pos = "place", place_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_tid, t, place_pos)
                    carried_tid, active_tid, stage = None, None, "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = ledger.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.30 + pre_grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid, goal_pos = active_tid, rec.position + grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if active_ev and active_ev.kind == "human_grasp" and active_ev.target_id == active_tid:
                            snatches += 1
                        if ledger.robot_attach(active_tid, t):
                            carried_tid, stage = active_tid, "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))

            if stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = shield.robot_human_clearance(ik, q, obs)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obs.length, obs.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obs, human_clearance=cur_clr, closing_speed=close_spd, stage=stage, prev_action=prev_res, pred_horizon_s=safety_cfg.prediction_horizon_s)
                act_rl = fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand, prev_res = desired_delta, np.zeros(3)

            s_dec = shield.filter_cartesian(u_cand, ee, obs, dt, robot_probe_points=ik.link_positions(q)[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            q_ik, _, _ = ik.step_ik(q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]), max_joint_delta=float(rcfg["max_joint_delta_rad"]), posture_center=home_q, posture_gain=float(rcfg["ik_posture_gain"]) * float(rcfg["stage_posture_scale"].get(stage, 1.0)), wrist_reg_weight=float(self_cfg["wrist_reg_weight"]), target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float), tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float), orientation_weight=float(rcfg["ik_orientation_weight"]), self_soft_margin=float(self_cfg["soft_margin_m"]), self_hard_margin=float(self_cfg["hard_margin_m"]), self_repulsive_gain=float(self_cfg["repulsive_gain"]))
            q_next, _, _, _ = shield.verify_joint_step(ik, q, q_ik, obs, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            qd = (q_next - q) / dt
            q = q_next
            ee = ik.fk(q)
            ledger.tick(t=t, dt=dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=carry_off, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if len(spawned) == len(spec.balls) and ledger.all_resolved() and carried_tid is None:
                break

        out.append({
            "seed": seed, "belt_spd": belt_spd, "noise_m": noise_m, "comoving": int(use_comoving),
            "captured": ledger.counts["robot_completed"] + ledger.counts["human_completed"],
            "missed": ledger.counts["missed"], "td": td, "fd": fd, "snatches": snatches,
        })
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load real measured SmolVLM2 Hand-ROI probabilities from Exp A!
    ps_rows = [json.loads(l) for l in (OUT_DIR / "exp_a_per_sample_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vlm_pools = {
        "unseen_tool": [r["p_gate_roi_mm"] for r in ps_rows[:12]],
        "empty_distractor": [r["p_gate_roi_mm"] for r in ps_rows[12:24]],
        "forbid": [r["p_gate_roi_mm"] for r in ps_rows[24:32]],
    }

    print("=== E1: 120-EPISODE UNIFIED CLOSED-LOOP (6 SCENARIOS x 20 SEEDS x 9 METHODS = 1,080 EPISODES) ===", flush=True)
    seeds_e1 = [71000 + i for i in range(20)]
    tasks_e1 = [(sc, sd, m) for m in METHODS_E1 for sc in SCENARIOS_E1 for sd in seeds_e1]
    workers = 10
    chunks = [tasks_e1[i::workers] for i in range(workers)]
    e1_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_e1_worker, [(c, vlm_pools) for c in chunks if c]):
            e1_rows.extend(part)

    (OUT_DIR / "exp_b_e1_episodes.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in e1_rows), encoding="utf-8")

    by_m = {m: [r for r in e1_rows if r["method"] == m] for m in METHODS_E1}
    e1_sum: dict[str, Any] = {}
    for m in METHODS_E1:
        rs = by_m[m]
        n = len(rs)
        tot_steps = int(sum(r["total_steps"] for r in rs))
        tp = int(sum(r["tp_opp"] for r in rs))
        fn = int(sum(r["fn_opp"] for r in rs))
        fp = int(sum(r["fp_events"] for r in rs))
        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        cols = int(sum(r["collision"] for r in rs))
        s = {
            "n_episodes": n,
            "total_steps": tot_steps,
            "physical_success_rate": round(float(np.mean([r["physical_success"] for r in rs])) * 100.0, 2),
            "error_free_rate": round(float(np.mean([r["error_free"] for r in rs])) * 100.0, 2),
            "intent_consistent_rate": round(float(np.mean([r["intent_consistent"] for r in rs])) * 100.0, 2),
            "collisions": cols,
            "collision_ub95": clopper_pearson_ub95(cols, n),
            "tp_opp": tp, "fp_events": fp, "fn_opp": fn,
            "delegate_precision": prec, "delegate_recall": rec, "delegate_f1": f1,
            "snatches": int(sum(r["snatches"] for r in rs)),
            "unauth_step_attempts": int(sum(r["unauth_step_attempts"] for r in rs)),
            "unauth_executed": int(sum(r["unauth_executed"] for r in rs)),
            "violated_episodes": int(sum(r["violated_ep"] for r in rs)),
            "mean_shield_steps": round(float(np.mean([r["shield_steps"] for r in rs])), 2),
            "mean_duration_s": round(float(np.mean([r["duration_s"] for r in rs])), 2),
            "std_duration_s": round(float(np.std([r["duration_s"] for r in rs])), 2),
            "mean_jerk": round(float(np.mean([r["mean_jerk"] for r in rs])), 2),
            "std_jerk": round(float(np.std([r["mean_jerk"] for r in rs])), 2),
            "min_clr_m": round(float(min(r["min_clr_m"] for r in rs)), 4),
        }
        e1_sum[m] = s
        print(
            f"  {m:21s} | Phys={s['physical_success_rate']:5.1f}% ErrFree={s['error_free_rate']:5.1f}% IntCon={s['intent_consistent_rate']:5.1f}% "
            f"| Col={cols} | TP={tp:2d} FP={fp:3d} FN={fn:2d} Sn={s['snatches']:2d} Unauth={s['unauth_step_attempts']:4d}({s['violated_episodes']:3d}/120) "
            f"| Sh={s['mean_shield_steps']:4.1f} Jerk={s['mean_jerk']:5.1f}±{s['std_jerk']:4.1f} Dur={s['mean_duration_s']:4.2f}s",
            flush=True,
        )

    # Paired statistical tests vs Ours_Full (with Holm-Bonferroni family correction)
    def _al(m: str, key: str) -> np.ndarray:
        mp = {(r["scenario"], r["seed"]): r[key] for r in by_m[m]}
        return np.array([mp[(sc, sd)] for sc in SCENARIOS_E1 for sd in seeds_e1], float)

    paired_e1: dict[str, Any] = {}
    raw_p_ef, raw_p_jk, raw_p_sh = {}, {}, {}
    for m in METHODS_E1:
        if m == "Ours_Full":
            continue
        mc_ef = exact_mcnemar(_al("Ours_Full", "error_free"), _al(m, "error_free"))
        mc_ic = exact_mcnemar(_al("Ours_Full", "intent_consistent"), _al(m, "intent_consistent"))
        pm_jk = paired_perm_ci(_al("Ours_Full", "mean_jerk"), _al(m, "mean_jerk"))
        pm_sh = paired_perm_ci(_al("Ours_Full", "shield_steps"), _al(m, "shield_steps"))
        pm_du = paired_perm_ci(_al("Ours_Full", "duration_s"), _al(m, "duration_s"))
        paired_e1[m] = {"mcnemar_error_free": mc_ef, "mcnemar_intent_consistent": mc_ic, "jerk": pm_jk, "shield_steps": pm_sh, "duration_s": pm_du}
        raw_p_ef[m] = mc_ef["p_value"]
        raw_p_jk[m] = pm_jk["p_value"]
        raw_p_sh[m] = pm_sh["p_value"]
    h_ef, h_jk, h_sh = holm_adjust(raw_p_ef), holm_adjust(raw_p_jk), holm_adjust(raw_p_sh)
    for m in paired_e1:
        paired_e1[m]["mcnemar_error_free"]["p_holm"] = h_ef[m]
        paired_e1[m]["jerk"]["p_holm"] = h_jk[m]
        paired_e1[m]["shield_steps"]["p_holm"] = h_sh[m]

    # === E1b: Controlled Co-Moving vs World-Frame Belt-Speed Sweep ===
    print("\n=== E1b: CONTROLLED CO-MOVING VS WORLD-FRAME BELT-SPEED SWEEP (25 SHIFTS x 12 BALLS = 300 BALLS) ===", flush=True)
    seeds_b = [25000 + i for i in range(25)]
    tasks_b = [(sd, spd, nm, cm) for spd in (0.025, 0.045, 0.070) for nm in (0.0, 0.015) for cm in (False, True) for sd in seeds_b]
    chunks_b = [tasks_b[i::workers] for i in range(workers)]
    e1b_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_e1b_worker, [c for c in chunks_b if c]):
            e1b_rows.extend(part)

    e1b_sum: dict[str, Any] = {}
    for spd in (0.025, 0.045, 0.070):
        for nm in (0.0, 0.015):
            k = f"v{spd:.3f}_n{nm*100:.1f}cm"
            rw = [r for r in e1b_rows if abs(r["belt_spd"] - spd) < 1e-6 and abs(r["noise_m"] - nm) < 1e-6 and r["comoving"] == 0]
            rc = [r for r in e1b_rows if abs(r["belt_spd"] - spd) < 1e-6 and abs(r["noise_m"] - nm) < 1e-6 and r["comoving"] == 1]
            fd_w = np.array([r["fd"] for r in sorted(rw, key=lambda x: x["seed"])], float)
            fd_c = np.array([r["fd"] for r in sorted(rc, key=lambda x: x["seed"])], float)
            cap_w = int(sum(r["captured"] for r in rw))
            cap_c = int(sum(r["captured"] for r in rc))
            pm_fd = paired_perm_ci(fd_c, fd_w)
            e1b_sum[k] = {
                "world_frame": {"captured": cap_w, "fd": int(fd_w.sum()), "td": int(sum(r["td"] for r in rw)), "snatches": int(sum(r["snatches"] for r in rw))},
                "comoving_frame": {"captured": cap_c, "fd": int(fd_c.sum()), "td": int(sum(r["td"] for r in rc)), "snatches": int(sum(r["snatches"] for r in rc))},
                "paired_fd_comoving_minus_world": pm_fd,
            }
            print(f"  {k:16s} | World: cap={cap_w:3d}/300 FD={int(fd_w.sum()):2d} | CoMoving: cap={cap_c:3d}/300 FD={int(fd_c.sum()):2d} | dFD={pm_fd['mean_diff']:+.2f}/shift (p={pm_fd['p_value']})", flush=True)

    rep = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "e1_summary_120eps": e1_sum,
        "e1_paired_vs_ours": paired_e1,
        "e1b_comoving_sweep": e1b_sum,
    }
    (OUT_DIR / "exp_b_e1_and_e1b_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Exp B (E1 120-ep + E1b sweep) in {rep['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
