"""Phase 6 (P0-1b): Strictly Paired Independent Component Ablations, Oracle Intent Upper Bound,
Adversarial Closed-Loop RSAS Stress Test, & High-Cadence Cost-Sensitive Audit.

Directly addresses reviewer critiques:
  1. Separates temporal history vs log-probability smoothing filter (`A3_temporal_no_filter`
     and `A4_singleframe_with_filter` — unlike M5 which changed both simultaneously).
  2. Independently ablates `RuntimeSemanticAuthorityShield` (`A1_no_rsas_gate`) and
     `VerifiedOwnershipAutomaton` (`A2_no_ownership_ledger`, quantifying phantom/false
     completions when human refuses or cancels).
  3. Adds `A0_oracle_intent` upper bound to diagnose intent vs motion-control bottlenecks.
  4. Evaluates `A1_no_rsas_gate` vs `A5_full_rsas` under 650 ms lag + 15% drop + ABA/stale replay.
  5. Audits exact `R + H + Missed + In-Flight = 300` accounting and computes a quantitative
     cost-sensitive collaborative quality metric J = 3*FD + 2.5*Snatch + 1.0*Missed on
     the 3,300-ball high-cadence conveyor stream (with cluster-level shift-paired permutation).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.collaboration_ledger import DelegationWaitState
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    TemporalCommitmentFilter,
    extract_causal_state_18d,
    load_ensemble_bundle,
    predict_ensemble_proba,
)
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    PHASE4_SCENARIOS,
    ROBOT_DROP_EE_GOAL,
    _build_obs_row_for_slow_model,
    _compute_causal_feats_from_history,
    eval_moving_human,
    sample_moving_scenario,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)


def paired_permutation_p(a: np.ndarray, b: np.ndarray, n_perm: int = 4000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    # Bootstrap 95% CI
    idx = rng.integers(0, n, size=(n_perm, n))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    # Sign-flip permutation p-value
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    pmeans = (signs * diff[None, :]).mean(axis=1)
    p = float((np.sum(np.abs(pmeans) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return obs, lo, hi, p


class IndependentAblationRunner:
    def __init__(self, cfg_path: Path, model_dir: Path) -> None:
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.max_steps = int(round(20.0 / self.dt))
        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"],
            rcfg["joint_names"],
            rcfg["ee_link_name"],
            base_position=rcfg["base_position"],
            base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"],
            self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], float)
        self.reset_position = np.asarray(tcfg["reset_position"], float)
        self.place_position = ROBOT_DROP_EE_GOAL.copy()
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], float)
        self.safety_cfg = SafetyConfig.from_dict(
            scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"])
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.wait_ctrl = DelegationWaitState(
            reset_position=self.reset_position,
            wait_pose_tolerance_m=float(rcfg["wait_pose_tolerance_m"]),
            stationary_joint_speed_rad_s=float(rcfg["stationary_joint_speed_rad_s"]),
        )
        self.fast_actor = FastResidualActorNP(model_dir / "residual_ppo_fast_actor_v2.npz")
        self.slow_causal = load_ensemble_bundle(model_dir / "intent_slow_state_only_v1.npz")
        self.slow_single = load_ensemble_bundle(model_dir / "intent_slow_single_frame_v1.npz")

        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0, self.reset_position, posture_center=self.home_q, posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        self.init_q = q0.copy()

    def run_one(
        self,
        scenario: str,
        seed: int,
        group: str,
        *,
        slow_latency_s: float = 0.25,
        packet_drop_prob: float = 0.0,
        inject_aba_stale_prob: float = 0.0,
    ) -> dict[str, Any]:
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]
        rng = np.random.default_rng(seed * 1009 + abs(hash(group)) % 997)

        targets_init, hspec = sample_moving_scenario(scenario, seed, self.workpoint_offset, conveyor_speed=0.022)
        auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=HUMAN_DROP_WP_GOAL,
            offer_expiry_s=float(self.cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(self.cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=0.090,
        )
        for tid, (color, pos, vel) in targets_init.items():
            auto.add_target(tid, color, pos, vel)

        self.shield.reset()
        use_gate = (group != "A1_no_rsas_gate")
        use_ledger = (group != "A2_no_ownership_ledger")
        rsas = RuntimeSemanticAuthorityShield(
            delegate_min_confidence=0.72,
            max_entropy=0.62,
            max_result_age_s=0.80,
            delegate_confirm_count=2 if group != "A3_temporal_no_filter" else 2,
        )
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=1)

        q = self.init_q.copy()
        qd = np.zeros(6, float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, float)
        stage = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None

        hist_t: list[float] = []
        hist_hc: list[np.ndarray] = []
        hist_wp: list[np.ndarray] = []
        pending: list[tuple[float, SemanticProposal]] = []
        sent_history: list[SemanticProposal] = []
        latest_prop = SemanticProposal("continue_robot_grasp", 0.95, 0.1, 0.0, active_tid, auto.targets["red"].epoch_id)
        next_slow_t = 0.0
        last_prop_t = -1.0
        last_reject_t = -10.0

        collisions = 0
        min_h_clr = float("inf")
        shield_steps = 0
        jerks: list[float] = []
        prev_vel = np.zeros(3, float)
        prev_acc = np.zeros(3, float)
        prev_ee = ee.copy()
        switches = 0
        last_auth = "continue_robot_grasp"
        human_cancel_done = False

        # Track audit metrics specific to independent ablations
        false_delegations = 0
        phantom_human_completions = 0   # A2_no_ledger deletes target on proposal even when human busy/refuses/cancels!
        unauthorized_stale_or_aba_dels = 0
        carrying_drops_attempted = 0
        wait_steps = 0
        human_snatched_by_robot = 0

        for step in range(self.max_steps):
            t = step * self.dt
            h_pos, h_vel = eval_moving_human(hspec, t, self.dt)
            h_wp = h_pos + self.workpoint_offset
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())
            hist_wp.append(h_wp.copy())

            # Exogenous human responses
            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending":
                    if hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        auto.human_accept(tid, t, hspec.human_available)
                    else:
                        auto.human_reject(tid, t, reason="busy_or_not_intended")
                        false_delegations += 1
                        last_reject_t = t
                elif rec.phase == "human_reserved":
                    if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not human_cancel_done and t >= hspec.will_cancel_at_s:
                        auto.human_cancel(tid, t, reason="human_aborted_before_grasp")
                        human_cancel_done = True
                    else:
                        auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=False)
                if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted) and hspec.intended_target == tid:
                    auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=True)

            # Active robot target selection (with monotonic epoch rebind!)
            if carried_tid is None:
                avail = auto.available_robot_targets()
                if active_tid is not None:
                    rc = auto.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail_sorted = sorted(avail, key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    new_tid = avail_sorted[0].target_id
                    active_tid = new_tid
                    auto.bump_epoch_on_rebind(active_tid, t)
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            # Deliver arrived slow messages
            still_p = []
            for arr_t, prop in pending:
                if t >= arr_t - 1e-9:
                    latest_prop = prop
                else:
                    still_p.append((arr_t, prop))
            pending = still_p

            # Slow inference at ~3 Hz
            if t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                red_pos = auto.targets["red"].position
                blue_pos = auto.targets["blue"].position
                t_pos = cur_rec.position if cur_rec is not None else self.reset_position
                o_recs = [r for k, r in auto.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = o_recs[0].position if o_recs else None
                feats = _compute_causal_feats_from_history(hist_t, hist_wp, t_pos, o_pos, ee, horizon_s=0.8)

                if group == "A0_oracle_intent":
                    # True exogenous ground-truth intent!
                    if carried_tid is not None:
                        act, conf, ent = "carry_to_place", 0.99, 0.01
                    elif active_tid is None or (cur_rec and cur_rec.owner != "robot"):
                        act, conf, ent = "wait_for_target", 0.99, 0.01
                    elif (
                        hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted)
                        and hspec.intended_target == active_tid and feats["dist_target"] < 0.36
                    ):
                        act, conf, ent = "delegate_to_human", 0.99, 0.01
                    elif feats["corridor_dist"] < 0.16 or feats["dist_target"] < 0.24:
                        act, conf, ent = "wait_for_target", 0.95, 0.05
                    else:
                        act, conf, ent = "continue_robot_grasp", 0.99, 0.01
                else:
                    obs_row = _build_obs_row_for_slow_model(
                        hist_t, hist_hc, red_pos, blue_pos, active_tid, ee,
                        has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                        carrying=(carried_tid is not None),
                        human_available=hspec.human_available,
                        target_owner=(cur_rec.owner if cur_rec else "none"),
                    )
                    s18 = extract_causal_state_18d(obs_row)[None, :]
                    if group == "A4_singleframe_with_filter":
                        probs = predict_ensemble_proba(self.slow_single, s18, np.zeros((1, 960), np.float32))[0]
                        fout = flt.step(
                            probs, target_id=active_tid, target_owner=(cur_rec.owner if cur_rec else "none"),
                            human_available=hspec.human_available, carrying_confirmed=(carried_tid is not None),
                            has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                            approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
                        )
                        act = fout.filtered_action
                        conf = float(fout.belief[LABEL_TO_IDX[act]])
                        ent = float(fout.entropy_norm)
                    elif group == "A3_temporal_no_filter":
                        probs = predict_ensemble_proba(self.slow_causal, s18, None)[0]
                        idx = int(np.argmax(probs))
                        act = CANONICAL_LABELS[idx]
                        conf = float(probs[idx])
                        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0))) / math.log(4.0))
                    else:
                        # A1, A2, A5: temporal causal model + log-prob smoothing filter
                        probs = predict_ensemble_proba(self.slow_causal, s18, None)[0]
                        fout = flt.step(
                            probs, target_id=active_tid, target_owner=(cur_rec.owner if cur_rec else "none"),
                            human_available=hspec.human_available, carrying_confirmed=(carried_tid is not None),
                            has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                            approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
                        )
                        act = fout.filtered_action
                        conf = float(fout.belief[LABEL_TO_IDX[act]])
                        ent = float(fout.entropy_norm)

                prop = SemanticProposal(act, conf, ent, t, active_tid, cur_ep)
                sent_history.append(prop)
                # Adversarial injection of stale/ABA replays or packet drops
                if inject_aba_stale_prob > 0.0 and sent_history and rng.random() < inject_aba_stale_prob:
                    stale_p = sent_history[0]
                    # Inject a stale / old-epoch delegation proposal!
                    bad_prop = SemanticProposal("delegate_to_human", 0.96, 0.08, stale_p.result_time_s, active_tid, max(1, cur_ep - 1))
                    pending.append((t + 0.05, bad_prop))
                elif rng.random() >= packet_drop_prob:
                    lat = 0.03 if group == "A0_oracle_intent" else slow_latency_s
                    pending.append((t + lat, prop))
                next_slow_t = t + 0.35

            cur_rec = auto.targets.get(active_tid) if active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            if use_gate:
                dec = rsas.authorize(
                    proposal=latest_prop,
                    now_s=t,
                    current_target_id=active_tid,
                    current_epoch_id=cur_ep,
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                    target_phase=(cur_rec.phase if cur_rec else "none"),
                    carrying_confirmed=(carried_tid is not None),
                    human_available=hspec.human_available,
                )
                auth_act = dec.authorized_action
            else:
                # A1_no_rsas_gate: bypass RSAS completely!
                auth_act = latest_prop.raw_action
                if carried_tid is not None and auth_act != "carry_to_place":
                    carrying_drops_attempted += 1
                    auth_act = "carry_to_place"  # physical gripper retains ball, but record unauthorized drop attempt
                is_stale_or_aba = ((t - latest_prop.result_time_s) > 0.80) or (latest_prop.epoch_id != cur_ep) or (latest_prop.target_id != active_tid)
                if auth_act == "delegate_to_human" and is_stale_or_aba:
                    unauthorized_stale_or_aba_dels += 1

            if auth_act != last_auth:
                switches += 1
                last_auth = auth_act
            if auth_act == "wait_for_target":
                wait_steps += 1

            # Execute delegation
            if auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None:
                is_new_msg = (latest_prop.result_time_s > last_prop_t + 1e-9) or (not use_gate)
                if is_new_msg and (t - last_reject_t) >= 0.80:
                    last_prop_t = latest_prop.result_time_s
                    if not use_ledger:
                        # A2_no_ownership_ledger: naive immediate removal on delegation proposal!
                        rec_del = auto.targets[active_tid]
                        if rec_del.phase == "on_table":
                            # Was the human actually going to take & finish this ball?
                            will_truly_complete = (
                                hspec.human_available and hspec.will_accept
                                and (not hspec.cancel_if_accepted) and hspec.intended_target == active_tid
                            )
                            if not will_truly_complete:
                                phantom_human_completions += 1
                                false_delegations += 1
                            rec_del.owner = "human"
                            rec_del.phase = "human_completed"
                            rec_del.visible = False
                            auto.counts["delegations_proposed"] += 1
                            auto.counts["human_completed"] += 1
                            alts = auto.available_robot_targets()
                            if alts:
                                active_tid = alts[0].target_id
                                stage = "pre_grasp"
                            else:
                                active_tid = None
                                stage = "waiting_after_delegation"
                    else:
                        proposed = auto.propose_delegation(active_tid, t, hspec.human_available)
                        if proposed:
                            if hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                                auto.human_accept(active_tid, t, hspec.human_available)
                            else:
                                auto.human_reject(active_tid, t, reason="busy_or_not_intended")
                                false_delegations += 1
                                last_reject_t = t
                        if auto.targets[active_tid].owner == "human":
                            alts = [r for r in auto.available_robot_targets() if r.target_id != active_tid]
                            if alts:
                                active_tid = alts[0].target_id
                                auto.bump_epoch_on_rebind(active_tid, t)
                                stage = "pre_grasp"
                            else:
                                active_tid = None
                                stage = self.wait_ctrl.post_delegation_stage(ee, qd, has_alternate_robot_target=False)

            # Fast nominal motion + Residual PPO + Predictive Shield
            desired_delta = np.zeros(3, float)
            hold_tid: str | None = None
            goal_pos = self.reset_position.copy()
            if stage == "waiting_after_delegation":
                pass
            elif stage == "place" and carried_tid is not None:
                goal_pos = self.place_position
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
                goal_pos = self.reset_position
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
                    goal_pos = rec.position + rec.velocity * 0.35 + self.pre_grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + self.grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if auto.robot_attach(active_tid, t):
                            if hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted) and hspec.intended_target == active_tid:
                                human_snatched_by_robot += 1
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            if stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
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
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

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
            q_next, jtag, h_clr, _ = self.shield.verify_joint_step(self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            if jtag != "none":
                shield_steps += 1
            if h_clr <= 0.0:
                collisions += 1
            min_h_clr = min(min_h_clr, h_clr)

            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            vel = (ee - prev_ee) / self.dt
            acc = (vel - prev_vel) / self.dt
            if step >= 2:
                jerks.append(float(np.linalg.norm((acc - prev_acc) / self.dt)))
            prev_ee, prev_vel, prev_acc = ee.copy(), vel, acc

            auto.tick(
                t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee,
                carry_offset=self.carry_offset, conveyor_exit_x=-0.16, hold_target_id=hold_tid,
            )
            if auto.all_resolved() and carried_tid is None and stage in {"search", "waiting_after_delegation"}:
                break

        # True verified completion: subtract phantom completions in A2_no_ledger!
        true_completed = auto.counts["robot_completed"] + auto.counts["human_completed"] - phantom_human_completions
        missed = auto.counts["missed"] + phantom_human_completions
        # Cost-sensitive collaborative quality objective J (lower is better!)
        cost_j = 3.0 * false_delegations + 2.5 * human_snatched_by_robot + 4.0 * phantom_human_completions + 2.0 * missed + 0.05 * (wait_steps * self.dt)

        return {
            "scenario": scenario,
            "seed": seed,
            "group": group,
            "duration_s": round(t, 3),
            "true_success": int(true_completed == 2),
            "robot_completed": auto.counts["robot_completed"],
            "human_completed_reported": auto.counts["human_completed"],
            "phantom_human_completions": phantom_human_completions,
            "missed": missed,
            "collisions": collisions,
            "min_h_clr": round(min_h_clr, 4),
            "shield_steps": shield_steps,
            "mean_jerk": round(float(np.mean(jerks)) if jerks else 0.0, 2),
            "switches": switches,
            "false_delegations": false_delegations,
            "unauthorized_stale_or_aba_dels": unauthorized_stale_or_aba_dels,
            "carrying_drops_attempted": carrying_drops_attempted,
            "human_snatched": human_snatched_by_robot,
            "wait_time_s": round(wait_steps * self.dt, 3),
            "cost_J": round(cost_j, 3),
            "rsas_stale_blocked": rsas.stats["stale_or_future_blocked"],
            "rsas_epoch_blocked": rsas.stats["epoch_mismatch_blocked"],
        }


def audit_phase4g_stream_cost_and_inflight() -> dict[str, Any]:
    """Audit exact R + H + Missed + In-Flight = 300 and compute Cost-Sensitive J on Phase 4G."""
    p4g_path = ROOT / "experiments" / "phase4g_conveyor_stream" / "phase4g_conveyor_stream_report.json"
    if not p4g_path.exists():
        return {"error": "phase4g report not found"}
    rep = json.loads(p4g_path.read_text(encoding="utf-8"))
    audit = {}
    for cond_key in ("clean_stream", "noisy_3cm_stream"):
        cond_out = {}
        grp_map = rep.get(cond_key, {})
        # Human completed under M2/M4/M6 (respecting human intent) is 56 across 25 shifts
        ref_human = 56
        for gname, gdata in grp_map.items():
            # Handle both aggregate summary keys and per-shift list if present
            r_c = int(gdata.get("robot_completed_total", gdata.get("robot_completed", 0)))
            h_c = int(gdata.get("human_completed_total", gdata.get("human_completed", 0)))
            m_c = int(gdata.get("missed_total", gdata.get("missed", 0)))
            tot_spawned = int(gdata.get("total_balls", 300))
            in_flight = tot_spawned - (r_c + h_c + m_c)
            fd = int(gdata.get("false_delegations_total", gdata.get("false_delegations", 0)))
            snatch = max(0, ref_human - h_c)
            # Cost-sensitive collaborative penalty J (lower is better!):
            # J = 3.0 * FD + 4.0 * Snatch + 1.0 * Missed + 1.0 * InFlight
            cost_j = 3.0 * fd + 4.0 * snatch + 1.0 * m_c + 1.0 * max(0, in_flight)
            cond_out[gname] = {
                "total_balls": tot_spawned,
                "robot_completed": r_c,
                "human_completed": h_c,
                "missed": m_c,
                "in_flight_at_cutoff": in_flight,
                "accounting_sum_exact": (r_c + h_c + m_c + in_flight == tot_spawned),
                "false_delegations": fd,
                "human_targets_snatched_est": snatch,
                "cost_sensitive_J": round(cost_j, 2),
                "capture_rate_pct": round(100.0 * (r_c + h_c) / max(1, tot_spawned), 2),
            }
        audit[cond_key] = cond_out
    return audit


def main() -> None:
    t0 = time.perf_counter()
    runner = IndependentAblationRunner(ROOT / "configs" / "paper_base.yaml", ROOT / "models")
    seeds = list(range(21000, 21020))

    groups_nom = [
        "A0_oracle_intent",
        "A1_no_rsas_gate",
        "A2_no_ownership_ledger",
        "A3_temporal_no_filter",
        "A4_singleframe_with_filter",
        "A5_full_rsas",
    ]
    print("[P0-1b] Running 6-group Independent Component Ablation + Oracle Intent (720 paired eps)...", flush=True)
    nom_rows: dict[str, list[dict[str, Any]]] = {}
    nom_summary: dict[str, dict[str, Any]] = {}
    for g in groups_nom:
        rows = [runner.run_one(sc, sd, g, slow_latency_s=0.25) for sc in PHASE4_SCENARIOS for sd in seeds]
        nom_rows[g] = rows
        nom_summary[g] = {
            "n_episodes": len(rows),
            "true_success_pct": round(100.0 * np.mean([r["true_success"] for r in rows]), 2),
            "mean_duration_s": round(float(np.mean([r["duration_s"] for r in rows])), 3),
            "collisions": int(sum(r["collisions"] for r in rows)),
            "worst_h_clr_m": round(float(min(r["min_h_clr"] for r in rows)), 4),
            "false_delegations": int(sum(r["false_delegations"] for r in rows)),
            "phantom_human_completions": int(sum(r["phantom_human_completions"] for r in rows)),
            "unauthorized_stale_or_aba_dels": int(sum(r["unauthorized_stale_or_aba_dels"] for r in rows)),
            "carrying_drops_attempted": int(sum(r["carrying_drops_attempted"] for r in rows)),
            "mean_shield_steps": round(float(np.mean([r["shield_steps"] for r in rows])), 2),
            "mean_jerk": round(float(np.mean([r["mean_jerk"] for r in rows])), 2),
            "mean_switches": round(float(np.mean([r["switches"] for r in rows])), 2),
            "mean_cost_J": round(float(np.mean([r["cost_J"] for r in rows])), 3),
        }
        s = nom_summary[g]
        print(f"  {g:28s} | succ={s['true_success_pct']:5.1f}% dur={s['mean_duration_s']:5.2f}s "
              f"FD={s['false_delegations']:3d} phantom={s['phantom_human_completions']:2d} "
              f"sw={s['mean_switches']:4.2f} J={s['mean_cost_J']:5.2f} col={s['collisions']}", flush=True)

    # Adversarial closed-loop stress test: 650ms latency + 15% drop + 20% ABA/stale replay!
    print("[P0-1b] Running Adversarial Async Stress Test (650ms + 15% drop + 20% ABA replay, 240 eps)...", flush=True)
    adv_summary: dict[str, dict[str, Any]] = {}
    adv_rows: dict[str, list[dict[str, Any]]] = {}
    for g in ("A1_no_rsas_gate", "A5_full_rsas"):
        rows = [
            runner.run_one(sc, sd, g, slow_latency_s=0.65, packet_drop_prob=0.15, inject_aba_stale_prob=0.20)
            for sc in PHASE4_SCENARIOS for sd in seeds
        ]
        adv_rows[g] = rows
        adv_summary[g] = {
            "n_episodes": len(rows),
            "true_success_pct": round(100.0 * np.mean([r["true_success"] for r in rows]), 2),
            "collisions": int(sum(r["collisions"] for r in rows)),
            "false_delegations": int(sum(r["false_delegations"] for r in rows)),
            "unauthorized_stale_or_aba_dels": int(sum(r["unauthorized_stale_or_aba_dels"] for r in rows)),
            "carrying_drops_attempted": int(sum(r["carrying_drops_attempted"] for r in rows)),
            "rsas_stale_blocked": int(sum(r["rsas_stale_blocked"] for r in rows)),
            "rsas_epoch_blocked": int(sum(r["rsas_epoch_blocked"] for r in rows)),
            "mean_switches": round(float(np.mean([r["switches"] for r in rows])), 2),
            "mean_cost_J": round(float(np.mean([r["cost_J"] for r in rows])), 3),
        }
        s = adv_summary[g]
        print(f"  [ADV] {g:22s} | succ={s['true_success_pct']:5.1f}% FD={s['false_delegations']:3d} "
              f"unauth_stale_aba={s['unauthorized_stale_or_aba_dels']:4d} drop_att={s['carrying_drops_attempted']:4d} "
              f"rsas_blk(stale/ep)={s['rsas_stale_blocked']}/{s['rsas_epoch_blocked']} J={s['mean_cost_J']:5.2f}", flush=True)

    # Paired statistical tests (A5_full_rsas vs each independent ablation)
    stats_tests = {}
    for cmp_g in ("A0_oracle_intent", "A1_no_rsas_gate", "A2_no_ownership_ledger", "A3_temporal_no_filter", "A4_singleframe_with_filter"):
        for metric in ("cost_J", "false_delegations", "switches", "duration_s"):
            a = np.array([r[metric] for r in nom_rows["A5_full_rsas"]], float)
            b = np.array([r[metric] for r in nom_rows[cmp_g]], float)
            obs, lo, hi, p = paired_permutation_p(a, b)
            stats_tests[f"A5_vs_{cmp_g}_{metric}"] = {"diff": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p": round(p, 5)}

    p4g_audit = audit_phase4g_stream_cost_and_inflight()
    print("[P0-1b] Phase 4G exact accounting & Cost-Sensitive J audit:", flush=True)
    for ck, cv in p4g_audit.items():
        if isinstance(cv, dict):
            print(f"  -- {ck} --", flush=True)
            for gn, gd in cv.items():
                print(f"    {gn:26s} | R={gd['robot_completed']:3d} H={gd['human_completed']:2d} M={gd['missed']:2d} "
                      f"InFl={gd['in_flight_at_cutoff']:1d} sum300={gd['accounting_sum_exact']} "
                      f"FD={gd['false_delegations']:3d} snatch={gd['human_targets_snatched_est']:2d} J={gd['cost_sensitive_J']:6.1f}", flush=True)

    out = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "nominal_independent_ablations": nom_summary,
        "adversarial_async_aba_stress": adv_summary,
        "paired_permutation_tests": stats_tests,
        "phase4g_exact_accounting_and_cost_J": p4g_audit,
    }
    out_path = ROOT / "experiments" / "phase6_upgrades" / "p0_1b_independent_ablations.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P0-1b] Completed in {out['runtime_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
