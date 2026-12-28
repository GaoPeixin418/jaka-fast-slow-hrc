from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from paper_hrc.collaboration_ledger import (
    BoundedSemanticGate,
    DelegationWaitState,
    TargetOwnershipLedger,
)
from paper_hrc.kinematics import JakaURDFKinematics, point_segment_distance, segment_distance
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


SCENARIO_FAMILIES = (
    "clear_dual",
    "transient_pass",
    "hesitate_withdraw",
    "human_grasp_same",
    "human_grasp_other",
    "human_busy_blocking",
    "human_cancel_after_accept",
)


@dataclass
class ExogenousHumanSpec:
    scenario: str
    seed: int
    human_available: bool
    waypoints: list[tuple[float, np.ndarray]]  # (time_s, arm_center_xyz)
    axis: np.ndarray
    intended_target: str | None = None          # "red" | "blue" | None
    will_accept: bool = False
    will_cancel_at_s: float | None = None
    cancel_if_accepted: bool = False


def sample_exogenous_scenario(
    scenario: str,
    seed: int,
    workpoint_offset: np.ndarray,
) -> tuple[dict[str, tuple[str, np.ndarray, np.ndarray]], ExogenousHumanSpec]:
    """Generate deterministic, exogenous target placements and human trajectory for a given (scenario, seed).

    Crucially, the human trajectory is strictly exogenous to the robot controller
    (except for explicit ledger accept/attach/cancel transitions triggered at the
    target workpoint), guaranteeing 100% matched paired comparisons across controllers.
    """
    rng = np.random.default_rng(seed)
    # Dual-target collaborative workspace on the conveyor/table (red near left-center, blue near right-center)
    red_x = float(rng.uniform(0.24, 0.36))
    blue_x = float(rng.uniform(0.50, 0.62))
    red_y = float(rng.uniform(-1.045, -0.995))
    blue_y = float(rng.uniform(-1.045, -0.995))
    z_obj = 0.153
    # Stationary tabletop targets in dual-target mode (cleanly matches 11-26/27 collaboration setup)
    # Optional slow drift can be enabled for single-target conveyor stream mode.
    red_pos = np.array([red_x, red_y, z_obj], dtype=float)
    blue_pos = np.array([blue_x, blue_y, z_obj], dtype=float)
    targets = {
        "red": ("red", red_pos, np.zeros(3, dtype=float)),
        "blue": ("blue", blue_pos, np.zeros(3, dtype=float)),
    }

    wp_off = np.asarray(workpoint_offset, dtype=float)
    # Human home position (far side of conveyor, safe clearance > 0.35 m)
    h_home = np.array([float(rng.uniform(0.32, 0.48)), -1.46, 0.44], dtype=float)
    h_collect = np.array([float(rng.uniform(0.28, 0.44)), -1.52, 0.42], dtype=float)
    # Center needed so workpoint (center + wp_off) reaches target
    red_reach = red_pos - wp_off + np.array([0.0, 0.0, 0.03])
    blue_reach = blue_pos - wp_off + np.array([0.0, 0.0, 0.03])

    axis = np.array([float(rng.uniform(-0.12, 0.12)), 1.0, float(rng.uniform(-0.08, 0.08))], dtype=float)
    axis = axis / np.linalg.norm(axis)

    if scenario == "clear_dual":
        wps = [
            (0.0, h_home),
            (5.0, h_home + np.array([0.06, 0.04, 0.02])),
            (12.0, h_home + np.array([-0.05, 0.03, -0.01])),
            (25.0, h_home),
        ]
        spec = ExogenousHumanSpec(scenario, seed, True, wps, axis, None, False)
    elif scenario == "transient_pass":
        # Human crosses briefly near red corridor (t=1.2..3.0 s) and departs to far side
        mid_pass = np.array([red_x + 0.04, -1.16, 0.34], dtype=float)
        far_side = np.array([0.66, -1.38, 0.44], dtype=float)
        wps = [
            (0.0, h_home),
            (1.2, np.array([0.16, -1.24, 0.38])),
            (2.2, mid_pass),
            (3.4, far_side),
            (25.0, h_home),
        ]
        spec = ExogenousHumanSpec(scenario, seed, True, wps, axis, None, False)
    elif scenario == "hesitate_withdraw":
        # Human moves into shared zone, oscillates sideways/hesitates without sustained commit, then withdraws
        near_red = red_reach + np.array([0.07, -0.18, 0.14])
        osc_a = red_reach + np.array([0.11, -0.17, 0.15])
        osc_b = red_reach + np.array([-0.05, -0.20, 0.13])
        wps = [
            (0.0, h_home),
            (1.4, near_red),
            (2.2, osc_a),
            (3.0, osc_b),
            (3.8, osc_a),
            (5.2, h_home),
            (25.0, h_home),
        ]
        spec = ExogenousHumanSpec(scenario, seed, True, wps, axis, None, False)
    elif scenario == "human_grasp_same":
        # Human persistently approaches red target (robot's primary target), grasps it around t=3.8s, takes to collection zone!
        approach_mid = red_reach + np.array([0.0, -0.18, 0.12])
        wps = [
            (0.0, h_home),
            (1.0, approach_mid),
            (2.8, red_reach + np.array([0.0, -0.04, 0.04])),
            (3.8, red_reach),
            (4.5, red_reach + np.array([0.0, 0.0, 0.12])),
            (6.5, h_collect),
            (25.0, h_collect),
        ]
        spec = ExogenousHumanSpec(scenario, seed, True, wps, axis, "red", True)
    elif scenario == "human_grasp_other":
        # Human persistently approaches blue target while robot targets red -> robot should continue red!
        approach_mid = blue_reach + np.array([0.0, -0.18, 0.12])
        wps = [
            (0.0, h_home),
            (1.0, approach_mid),
            (2.8, blue_reach + np.array([0.0, -0.04, 0.04])),
            (3.8, blue_reach),
            (4.5, blue_reach + np.array([0.0, 0.0, 0.12])),
            (6.5, h_collect),
            (25.0, h_collect),
        ]
        spec = ExogenousHumanSpec(scenario, seed, True, wps, axis, "blue", True)
    elif scenario == "human_busy_blocking":
        # Human is busy/unavailable (e.g. holding tool/another task) and temporarily enters corridor then leaves
        busy_mid = red_reach + np.array([0.0, -0.10, 0.14])
        wps = [
            (0.0, h_home),
            (1.5, busy_mid),
            (3.8, busy_mid + np.array([0.04, -0.02, 0.02])),
            (5.5, h_home),
            (25.0, h_home),
        ]
        spec = ExogenousHumanSpec(scenario, seed, False, wps, axis, None, False)
    elif scenario == "human_cancel_after_accept":
        # Human commits toward red, accepts delegation around t=2.2s, then aborts/cancels at t=4.2s and retreats!
        approach_mid = red_reach + np.array([0.0, -0.18, 0.12])
        near_red = red_reach + np.array([0.0, -0.08, 0.06])
        wps = [
            (0.0, h_home),
            (1.0, approach_mid),
            (2.6, near_red),
            (3.8, near_red + np.array([0.0, -0.02, 0.02])),
            (5.5, h_home),
            (25.0, h_home),
        ]
        spec = ExogenousHumanSpec(
            scenario, seed, True, wps, axis, "red", True,
            will_cancel_at_s=4.2, cancel_if_accepted=True,
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return targets, spec


def eval_human_trajectory(spec: ExogenousHumanSpec, t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear continuous position + finite-difference velocity."""
    def _pos(ts: float) -> np.ndarray:
        wps = spec.waypoints
        if ts <= wps[0][0]:
            return wps[0][1].copy()
        for (t0, p0), (t1, p1) in zip(wps[:-1], wps[1:]):
            if ts <= t1:
                alpha = (ts - t0) / max(t1 - t0, 1e-9)
                # Smoothstep blend for realistic human acceleration
                s = alpha * alpha * (3.0 - 2.0 * alpha)
                return p0 + s * (p1 - p0)
        return wps[-1][1].copy()

    p_now = _pos(t)
    p_next = _pos(t + dt)
    vel = (p_next - p_now) / max(dt, 1e-6)
    return p_now, vel


def compute_causal_history_features(
    history_t: list[float],
    history_wp: list[np.ndarray],
    target_pos: np.ndarray,
    other_pos: np.ndarray | None,
    ee_pos: np.ndarray,
    horizon_s: float = 0.8,
) -> dict[str, float]:
    """Unified causal 0.8s / 5-point observable motion features (no future leakage)."""
    t_arr = np.asarray(history_t, dtype=float)
    wp_arr = np.asarray(history_wp, dtype=float)
    t_now = float(t_arr[-1])
    span = t_now - float(t_arr[0])
    d_now = float(np.linalg.norm(wp_arr[-1] - target_pos))
    d_other = float(np.linalg.norm(wp_arr[-1] - other_pos)) if other_pos is not None else 1.5
    corridor_d = point_segment_distance(wp_arr[-1], ee_pos, target_pos)

    if len(t_arr) < 3 or span < horizon_s - 1e-6:
        return {
            "valid": 0.0,
            "dist_target": d_now,
            "dist_other": d_other,
            "corridor_dist": corridor_d,
            "path_speed": 0.0,
            "net_speed": 0.0,
            "approach_speed": 0.0,
            "other_approach_speed": 0.0,
            "retreat_from_min": 0.0,
            "path_efficiency": 1.0,
            "monotonic_approach_frac": 0.0,
        }

    grid = np.linspace(t_now - horizon_s, t_now, 5)
    pts = np.stack([np.interp(grid, t_arr, wp_arr[:, j]) for j in range(3)], axis=1)
    step_vecs = np.diff(pts, axis=0)
    step_lens = np.linalg.norm(step_vecs, axis=1)
    path_len = float(np.sum(step_lens))
    net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
    d_seq = np.linalg.norm(pts - target_pos[None, :], axis=1)
    d_other_seq = np.linalg.norm(pts - other_pos[None, :], axis=1) if other_pos is not None else np.full(5, 1.5)
    closing = -np.diff(d_seq) / np.diff(grid)

    return {
        "valid": 1.0,
        "dist_target": float(d_seq[-1]),
        "dist_other": float(d_other_seq[-1]),
        "corridor_dist": float(corridor_d),
        "path_speed": path_len / horizon_s,
        "net_speed": net_disp / horizon_s,
        "approach_speed": float((d_seq[0] - d_seq[-1]) / horizon_s),
        "other_approach_speed": float((d_other_seq[0] - d_other_seq[-1]) / horizon_s),
        "retreat_from_min": float(d_seq[-1] - np.min(d_seq)),
        "path_efficiency": float(net_disp / max(path_len, 1e-6)) if path_len > 1e-4 else 1.0,
        "monotonic_approach_frac": float(np.mean(closing > 0.015)),
    }


def heuristic_intent_slow_policy(
    feats: dict[str, float],
    *,
    carrying: bool,
    target_owner: str,
    human_available: bool,
    has_robot_target: bool,
) -> tuple[str, float, str]:
    """Phase-1 causal intent slow policy placeholder (replaced in Phase 3 by learned Intent-Aware VLM+CoT)."""
    if carrying:
        return "carry_to_place", 0.99, "carrying_confirmed"
    if not has_robot_target or target_owner == "human":
        return "wait_for_target", 0.95, "no_owned_robot_target"
    if feats["valid"] < 0.5:
        if feats["dist_target"] < 0.28 or feats["corridor_dist"] < 0.16:
            return "wait_for_target", 0.80, "insufficient_history_in_shared_zone"
        return "continue_robot_grasp", 0.92, "startup_clear"

    # High-confidence sustained commitment toward robot's current target
    sustained_commit = (
        human_available
        and feats["dist_target"] < 0.28
        and feats["approach_speed"] > 0.035
        and feats["monotonic_approach_frac"] >= 0.75
        and feats["path_efficiency"] >= 0.75
        and feats["retreat_from_min"] < 0.015
        and (feats["dist_other"] - feats["dist_target"]) > 0.08
    )
    if sustained_commit:
        return "delegate_to_human", 0.94, "sustained_human_commitment_to_current_target"

    # Hesitation, oscillation, withdrawal inside shared zone, or busy human blocking corridor -> wait!
    in_shared = feats["dist_target"] < 0.34 or feats["corridor_dist"] < 0.16
    if in_shared:
        # If human is clearly committed to the OTHER target and outside robot's pick corridor, robot can continue!
        human_on_other = (
            feats["dist_other"] < 0.28
            and feats["other_approach_speed"] > 0.03
            and feats["corridor_dist"] >= 0.16
            and feats["dist_target"] >= 0.24
        )
        if not human_on_other:
            return "wait_for_target", 0.88, "shared_zone_ambiguous_or_yielding"

    return "continue_robot_grasp", 0.93, "clear_to_continue"


class CollaborativeHRCClosedLoopEnv:
    """Unified closed-loop simulator integrating:
    - Self-collision-aware JAKA URDF IK
    - Repaired PredictiveSafetyShield (Safety-v3.2-r2 + joint-space self-clearance & floor guard)
    - TargetOwnershipLedger (explicit proposal/accept/attach/human_complete/cancel)
    - BoundedSemanticGate (asynchronous freshness/ID/owner/busy/hysteresis gate)
    - DelegationWaitState (no redundant reset if already at verified wait pose)
    """

    def __init__(self, config_path: str | Path) -> None:
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        gcfg = self.cfg["semantic_gate"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.episode_seconds = float(self.cfg["sim"]["episode_seconds"])
        self.max_steps = int(round(self.episode_seconds / self.dt))

        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"],
            rcfg["joint_names"],
            rcfg["ee_link_name"],
            base_position=rcfg["base_position"],
            base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"],
            self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], dtype=float)
        self.reset_position = np.asarray(tcfg["reset_position"], dtype=float)
        self.place_position = (
            np.asarray(tcfg["place_bins"][tcfg["destination"]], dtype=float)
            + np.asarray(tcfg["place_offset_xyz"], dtype=float)
        )
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], dtype=float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], dtype=float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], dtype=float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], dtype=float)

        self.safety_cfg = SafetyConfig.from_dict(
            scfg,
            self_hard_margin_m=float(self_cfg["hard_margin_m"]),
            ee_floor_z=float(rcfg["ee_floor_z"]),
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.gate = BoundedSemanticGate(
            delegate_min_confidence=float(gcfg["delegate_min_confidence"]),
            max_result_age_s=float(gcfg["max_result_age_s"]),
            delegate_confirm_count=int(gcfg["delegate_confirm_count"]),
        )
        self.wait_ctrl = DelegationWaitState(
            reset_position=self.reset_position,
            wait_pose_tolerance_m=float(rcfg["wait_pose_tolerance_m"]),
            stationary_joint_speed_rad_s=float(rcfg["stationary_joint_speed_rad_s"]),
        )

    def run_episode(
        self,
        scenario: str,
        seed: int,
        *,
        slow_policy_fn: Callable[..., tuple[str, float, str]] | None = None,
        residual_action_fn: Callable[[dict[str, Any]], np.ndarray] | None = None,
        residual_scale: float = 0.0,
        slow_period_s: float = 0.40,
        slow_latency_s: float = 0.25,
        record_frames: bool = True,
    ) -> dict[str, Any]:
        """Run one complete closed-loop collaborative episode and return full metrics & optional trajectory."""
        slow_fn = slow_policy_fn or heuristic_intent_slow_policy
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        targets_init, hspec = sample_exogenous_scenario(scenario, seed, self.workpoint_offset)
        ledger = TargetOwnershipLedger(
            offer_expiry_s=float(self.cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(self.cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=float(hcfg["grasp_radius_m"]),
            human_collection_y_threshold=float(tcfg["human_collection_y_threshold"]),
            human_collection_z_min=float(tcfg["human_collection_z_min"]),
        )
        for tid, (color, pos, vel) in targets_init.items():
            ledger.add_target(tid, color, pos, vel)

        self.shield.reset()
        self.gate.reset()
        self.wait_ctrl.redundant_resets_avoided = 0
        self.wait_ctrl.resets_triggered_after_delegation = 0

        # Solve initial upright pose at reset_position
        q = self.home_q.copy()
        for _ in range(120):
            q, _, _ = self.ik.step_ik(
                q,
                self.reset_position,
                posture_center=self.home_q,
                posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        qd = np.zeros(6, dtype=float)
        ee = self.ik.fk(q)

        # Robot task state machine
        stage = "pre_grasp"
        active_target_id: str | None = "red"
        carried_target_id: str | None = None

        # Asynchronous slow-system pipeline (request at t_req -> result arrives at t_req + slow_latency_s)
        pending_slow: list[tuple[float, float, str | None, str, float, str]] = []
        latest_result: tuple[float, str | None, str, float, str] = (0.0, active_target_id, "continue_robot_grasp", 0.95, "init")
        next_slow_query_t = 0.0

        history_t: list[float] = []
        history_wp: list[np.ndarray] = []

        min_human_clearance = float("inf")
        min_self_point_clearance = float("inf")
        min_self_capsule_clearance = float("inf")
        safety_interventions = 0
        active_retreat_steps = 0
        self_guard_steps = 0
        wait_steps = 0
        ee_acc_norms: list[float] = []
        prev_ee_vel = np.zeros(3, dtype=float)
        frames: list[dict[str, Any]] = []
        human_cancel_done = False

        for step in range(self.max_steps):
            t = step * self.dt
            h_pos, h_vel = eval_human_trajectory(hspec, t, self.dt)
            h_wp = h_pos + self.workpoint_offset
            obstacle = ObstacleState(
                position=h_pos,
                velocity=h_vel,
                radius=float(hcfg["radius"]),
                length=float(hcfg["length"]),
                axis=hspec.axis,
            )

            history_t.append(t)
            history_wp.append(h_wp.copy())

            # 1) Exogenous human agent responds to pending offers / grasps reserved targets / cancels
            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if hspec.human_available and hspec.will_accept and (hspec.intended_target == tid):
                        ledger.human_accept(tid, t, hspec.human_available)
                    elif not hspec.human_available:
                        ledger.human_reject(tid, t, reason="human_busy")
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not human_cancel_done and t >= hspec.will_cancel_at_s:
                        ledger.human_cancel(tid, t, reason="human_aborted_before_grasp")
                        human_cancel_done = True
                    else:
                        ledger.human_try_attach(tid, t, h_wp, hspec.human_available)

            # 2) Ensure robot has a valid unassigned target when idle/searching
            if carried_target_id is None:
                avail = ledger.available_robot_targets()
                if active_target_id is not None:
                    rec_cur = ledger.targets.get(active_target_id)
                    if rec_cur is None or rec_cur.owner != "robot" or rec_cur.phase != "on_table":
                        active_target_id = None
                if active_target_id is None and avail:
                    # Prefer "red" first if available, else nearest available target
                    avail_sorted = sorted(avail, key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_target_id = avail_sorted[0].target_id
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            # 3) Deliver completed asynchronous slow-system responses
            still_pending = []
            for item in pending_slow:
                t_arrive, t_req, req_tid, raw_act, conf, rsn = item
                if t >= t_arrive - 1e-9:
                    latest_result = (t_req, req_tid, raw_act, conf, rsn)
                else:
                    still_pending.append(item)
            pending_slow = still_pending

            # 4) Trigger new asynchronous slow-system query periodically
            if t >= next_slow_query_t - 1e-9:
                cur_rec = ledger.targets.get(active_target_id) if active_target_id else None
                other_recs = [r for k, r in ledger.targets.items() if k != active_target_id and r.visible]
                t_pos = cur_rec.position if cur_rec is not None else self.reset_position
                o_pos = other_recs[0].position if other_recs else None
                feats = compute_causal_history_features(history_t, history_wp, t_pos, o_pos, ee, horizon_s=0.8)
                raw_act, conf, rsn = slow_fn(
                    feats,
                    carrying=(carried_target_id is not None),
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    human_available=hspec.human_available,
                    has_robot_target=(cur_rec is not None and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                )
                pending_slow.append((t + slow_latency_s, t, active_target_id, raw_act, conf, rsn))
                next_slow_query_t = t + slow_period_s

            # 5) Bounded Semantic Gate authorization (runs every fast control step!)
            t_req, req_tid, raw_act, conf, raw_rsn = latest_result
            cur_rec = ledger.targets.get(active_target_id) if active_target_id else None
            gate_res = self.gate.authorize(
                raw_action=raw_act,
                confidence=conf,
                result_time_s=t_req,
                now_s=t,
                result_target_id=req_tid,
                current_target_id=active_target_id,
                target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                carrying_confirmed=(carried_target_id is not None),
                human_available=hspec.human_available,
            )

            # 6) Handle authorized delegation proposal & DelegationWaitState
            if gate_res.authorized_action == "delegate_to_human" and active_target_id is not None and carried_target_id is None:
                proposed = ledger.propose_delegation(active_target_id, t, hspec.human_available, reason=raw_rsn)
                # Immediate human acceptance check if exogenous agent intends this target
                if proposed and hspec.human_available and hspec.will_accept and hspec.intended_target == active_target_id:
                    ledger.human_accept(active_target_id, t, hspec.human_available)
                # Switch to alternate robot target if available, else wait/reset cleanly
                if ledger.targets[active_target_id].owner == "human":
                    alts = [r for r in ledger.available_robot_targets() if r.target_id != active_target_id]
                    if alts:
                        active_target_id = alts[0].target_id
                        stage = "pre_grasp"
                    else:
                        active_target_id = None
                        stage = self.wait_ctrl.post_delegation_stage(ee, qd, has_alternate_robot_target=False)

            # 7) Compute fast-system nominal Cartesian command
            desired_delta = np.zeros(3, dtype=float)
            hold_tid = None
            if stage == "waiting_after_delegation":
                desired_delta = np.zeros(3, dtype=float)
                wait_steps += 1
            elif carried_target_id is not None:
                stage = "place"
                vec = self.place_position - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_target_id, t, self.place_position)
                    carried_target_id = None
                    active_target_id = None
                    stage = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif stage == "reset":
                vec = self.reset_position - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif gate_res.authorized_action == "wait_for_target" or active_target_id is None:
                desired_delta = np.zeros(3, dtype=float)
                wait_steps += 1
            else:
                rec = ledger.targets[active_target_id]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal = rec.position + self.pre_grasp_offset
                    vec = goal - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_target_id
                    goal = rec.position + self.grasp_offset
                    vec = goal - ee
                    dist = float(np.linalg.norm(vec))
                    xy_d = float(np.linalg.norm(vec[:2]))
                    z_d = float(abs(vec[2]))
                    if (
                        dist <= float(tcfg["grasp_tolerance_m"])
                        and xy_d <= float(tcfg["grasp_xy_tolerance_m"])
                        and z_d <= float(tcfg["grasp_z_tolerance_m"])
                    ):
                        if ledger.robot_attach(active_target_id, t):
                            carried_target_id = active_target_id
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            # Optional Residual RL Cartesian/Joint hook (used in Phase 2 & 4)
            residual_dq = np.zeros(6, dtype=float)
            if residual_action_fn is not None and residual_scale > 0.0 and stage in {"pre_grasp", "descend"}:
                res_out = np.asarray(residual_action_fn({
                    "q": q, "qd": qd, "ee": ee, "stage": stage, "obstacle": obstacle,
                    "active_target": ledger.targets[active_target_id].position if active_target_id else self.reset_position,
                }), dtype=float)
                if res_out.shape == (6,):
                    residual_dq = np.clip(res_out, -1.0, 1.0) * residual_scale

            # 8) Predictive Safety Shield (Cartesian filter)
            link_pts = self.ik.link_positions(q)
            s_dec = self.shield.filter_cartesian(
                desired_delta, ee, obstacle, self.dt, robot_probe_points=link_pts[:-1]
            )
            if s_dec.intervention != "none":
                safety_interventions += 1
            if s_dec.retreat_active:
                active_retreat_steps += 1

            # 9) Self-collision-aware IK step + final joint-space safety verification
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
            q_ik, _, _ = self.ik.step_ik(
                q,
                target_ee,
                damping=float(rcfg["ik_damping"]),
                gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=self.home_q,
                posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            q_cand = self.ik.clamp(q_ik + residual_dq)
            q_next, jtag, h_clear, _ = self.shield.verify_joint_step(
                self.ik, q, q_cand, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"])
            )
            if jtag == "self_collision_guard":
                self_guard_steps += 1
            if jtag != "none":
                safety_interventions += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            ee_vel = (ee - ee_prev) / self.dt
            if step > 0:
                ee_acc_norms.append(float(np.linalg.norm((ee_vel - prev_ee_vel) / self.dt)))
            prev_ee_vel = ee_vel

            # Exact self-clearance & human-clearance audit
            sc_rep = self.ik.self_clearance_report(q)
            min_human_clearance = min(min_human_clearance, h_clear)
            min_self_point_clearance = min(min_self_point_clearance, sc_rep.min_point_clearance_m)
            min_self_capsule_clearance = min(min_self_capsule_clearance, sc_rep.min_capsule_clearance_m)

            # 10) Advance target ownership ledger
            ledger.tick(
                t=t,
                dt=self.dt,
                human_workpoint=h_wp,
                robot_ee=ee,
                carry_offset=self.carry_offset,
                conveyor_exit_x=float(tcfg["conveyor"]["exit_x"]),
                hold_target_id=hold_tid,
            )

            if record_frames and (step % 2 == 0 or step == self.max_steps - 1):
                frames.append({
                    "step": step,
                    "t": round(t, 3),
                    "stage": stage,
                    "active_target": active_target_id,
                    "carried": carried_target_id,
                    "raw_action": raw_act,
                    "auth_action": gate_res.authorized_action,
                    "gate_reason": gate_res.reason,
                    "safety": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
                    "h_clear": round(h_clear, 4),
                    "self_pt_clear": round(sc_rep.min_point_clearance_m, 4),
                    "self_cap_clear": round(sc_rep.min_capsule_clearance_m, 4),
                    "links": np.round(self.ik.link_positions(q), 4).tolist(),
                    "human_center": np.round(h_pos, 4).tolist(),
                    "human_wp": np.round(h_wp, 4).tolist(),
                    "human_axis": np.round(hspec.axis, 4).tolist(),
                    "targets": ledger.snapshot(),
                })

            # Early stop once all targets are resolved and robot is back in search/waiting
            if ledger.all_resolved() and carried_target_id is None and stage in {"search", "waiting_after_delegation"}:
                break

        return {
            "scenario": scenario,
            "seed": seed,
            "human_available": hspec.human_available,
            "steps_executed": step + 1,
            "duration_s": round((step + 1) * self.dt, 2),
            "counts": dict(ledger.counts),
            "team_completed_verified": ledger.counts["robot_completed"] + ledger.counts["human_completed"],
            "min_human_clearance_m": round(min_human_clearance, 5),
            "min_self_point_clearance_m": round(min_self_point_clearance, 5),
            "min_self_capsule_clearance_m": round(min_self_capsule_clearance, 5),
            "passed_human_clearance_gate": bool(min_human_clearance >= float(self.cfg["safety"]["publishable_clearance_gate_m"])),
            "passed_self_clearance_gate": bool(min_self_point_clearance >= 0.035 and min_self_capsule_clearance >= 0.035),
            "safety_interventions": safety_interventions,
            "active_retreat_steps": active_retreat_steps,
            "self_guard_steps": self_guard_steps,
            "wait_steps": wait_steps,
            "mean_ee_acc_mps2": round(float(np.mean(ee_acc_norms)) if ee_acc_norms else 0.0, 4),
            "redundant_resets_avoided": self.wait_ctrl.redundant_resets_avoided,
            "gate_stats": dict(self.gate.stats),
            "events": ledger.events,
            "final_targets": ledger.snapshot(),
            "frames": frames,
        }
