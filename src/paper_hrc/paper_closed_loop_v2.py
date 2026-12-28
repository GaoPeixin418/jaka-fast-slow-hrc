"""Phase 4 Unified Moving-Conveyor + Shared-Drop-Zone Collaborative Closed-Loop Environment.

Upgrades the Phase 1-2.5 verified Elbow-Up JAKA + Residual PPO v2 + PredictiveSafetyShield stack with:
1. Continuously moving conveyor targets (v = -0.022 m/s along -X).
2. Unified Shared Drop Zone ([0.14, -1.20, 0.14]) where BOTH robot and human physically carry
   and deposit grasped targets (balls remain visibly parked inside the shared drop zone).
3. Six moving-conveyor collaborative scenario families with strictly exogenous human motion.
4. Seven preregistered controller groups (M1..M6, including BOTH Naive Rule M3a and Strong
   Temporal Geometric Rule M3b) supporting clean & realistic 3D hand-tracking noise (sigma=3 cm)
   and asynchronous latency stress tests (0..800 ms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from paper_hrc.collaboration_ledger import (
    BoundedSemanticGate,
    DelegationWaitState,
    TargetOwnershipLedger,
)
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    TemporalCommitmentFilter,
    extract_causal_state_18d,
    load_ensemble_bundle,
    predict_ensemble_proba,
)
from paper_hrc.kinematics import JakaURDFKinematics, point_segment_distance
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


PHASE4_SCENARIOS = (
    "clear_moving",
    "transient_crossing",
    "hesitate_withdraw",
    "human_grasp_same",
    "human_grasp_other",
    "human_busy_or_cancel",
)

CONTROLLER_GROUPS = (
    "M1_fast_only",
    "M2_slow_wait_only",
    "M3a_naive_rule",
    "M3b_strong_rule",
    "M4_ours_no_rl",
    "M5_single_frame_no_filter",
    "M6_ours_full",
)

# Shared Drop Zone geometry (accessible by both JAKA elbow-up and human collaborator without conflict)
SHARED_DROP_CENTER = np.array([0.14, -1.20, 0.14], dtype=float)
ROBOT_DROP_EE_GOAL = np.array([0.14, -1.14, 0.36], dtype=float)
HUMAN_DROP_WP_GOAL = np.array([0.14, -1.24, 0.25], dtype=float)
DROP_SLOTS = (
    np.array([0.09, -1.16, 0.175], dtype=float),
    np.array([0.19, -1.16, 0.175], dtype=float),
    np.array([0.09, -1.24, 0.175], dtype=float),
    np.array([0.19, -1.24, 0.175], dtype=float),
)


class SharedDropLedger(TargetOwnershipLedger):
    """Extends TargetOwnershipLedger so human & robot physically deposit grasped targets into Shared Drop Zone."""

    def __init__(
        self,
        *,
        shared_drop_wp: np.ndarray = HUMAN_DROP_WP_GOAL,
        drop_radius_m: float = 0.11,
        offer_expiry_s: float = 2.0,
        reserved_lease_s: float = 4.5,
        human_grasp_radius_m: float = 0.085,
    ) -> None:
        super().__init__(
            offer_expiry_s=offer_expiry_s,
            reserved_lease_s=reserved_lease_s,
            human_grasp_radius_m=human_grasp_radius_m,
        )
        self.shared_drop_wp = np.asarray(shared_drop_wp, dtype=float)
        self.drop_radius_m = float(drop_radius_m)
        self._deposited_count = 0

    def _next_slot(self) -> np.ndarray:
        idx = self._deposited_count % len(DROP_SLOTS)
        self._deposited_count += 1
        return DROP_SLOTS[idx].copy()

    def robot_complete(self, target_id: str, t: float, place_pos: np.ndarray | None = None) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.phase != "robot_attached":
            return False
        rec.phase = "robot_completed"
        rec.visible = True  # Remains visibly parked in the Shared Drop Zone!
        rec.position = self._next_slot()
        rec.velocity = np.zeros(3, dtype=float)
        self._log("robot_completed", target_id, t, drop_zone="shared_bin")
        return True

    def human_try_attach(
        self,
        target_id: str,
        t: float,
        workpoint: np.ndarray,
        human_available: bool,
        allow_unsolicited: bool = False,
    ) -> bool:
        """Allow human to physically pick up target if reserved OR (when allow_unsolicited) in M1/M2 where human reaches it anyway."""
        rec = self.targets.get(target_id)
        if rec is None or not human_available:
            return False
        if rec.phase == "human_reserved" and rec.owner == "human":
            pass
        elif allow_unsolicited and rec.phase == "on_table":
            pass
        else:
            return False
        if float(np.linalg.norm(np.asarray(workpoint, float) - rec.position)) > self.human_grasp_radius_m:
            return False
        rec.owner = "human"
        rec.phase = "human_attached"
        rec.velocity = np.zeros(3, dtype=float)
        rec.position = np.asarray(workpoint, float).copy()
        self._log("human_attached", target_id, t, unsolicited=(allow_unsolicited and rec.accepted_at is None))
        return True

    def tick(
        self,
        t: float,
        dt: float,
        human_workpoint: np.ndarray,
        robot_ee: np.ndarray,
        carry_offset: np.ndarray,
        conveyor_exit_x: float,
        hold_target_id: str | None = None,
    ) -> None:
        wp = np.asarray(human_workpoint, dtype=float)
        ee = np.asarray(robot_ee, dtype=float)
        for tid, rec in self.targets.items():
            if rec.phase == "on_table":
                if tid != hold_target_id:
                    rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    self._log("missed", tid, t)
                    continue
                if rec.owner == "robot" and rec.proposal_at is not None and (t - rec.proposal_at) > self.offer_expiry_s:
                    rec.proposal_at = None
                    self._log("offer_expired", tid, t)
            elif rec.phase == "human_reserved":
                rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    self._log("missed", tid, t)
                    continue
                if rec.accepted_at is not None and (t - rec.accepted_at) > self.reserved_lease_s and not rec.lease_expired_reported:
                    rec.lease_expired_reported = True
                    self._log("lease_expired", tid, t, reason="keep_human_owner_until_explicit_cancel")
            elif rec.phase == "human_attached":
                rec.position = wp.copy()
                if float(np.linalg.norm(wp - self.shared_drop_wp)) <= self.drop_radius_m:
                    rec.phase = "human_completed"
                    rec.visible = True  # Stays visibly parked inside Shared Drop Zone!
                    rec.position = self._next_slot()
                    rec.velocity = np.zeros(3, dtype=float)
                    self._log("human_completed", tid, t, drop_zone="shared_bin")
            elif rec.phase == "robot_attached":
                rec.position = ee + carry_offset


@dataclass
class MovingHumanSpec:
    scenario: str
    sub_mode: str
    seed: int
    human_available: bool
    waypoints: list[tuple[float, np.ndarray]]
    axis: np.ndarray
    intended_target: str | None = None
    will_accept: bool = False
    will_cancel_at_s: float | None = None
    cancel_if_accepted: bool = False
    conveyor_speed_mps: float = 0.022


@dataclass
class OperatorInput:
    position: np.ndarray
    velocity: np.ndarray
    action: str | None = None
    available: bool = True


def sample_moving_scenario(
    scenario: str,
    seed: int,
    workpoint_offset: np.ndarray,
    conveyor_speed: float = 0.022,
) -> tuple[dict[str, tuple[str, np.ndarray, np.ndarray]], MovingHumanSpec]:
    """Generate deterministic moving-conveyor targets and exogenous human trajectory leading to Shared Drop Zone."""
    rng = np.random.default_rng(seed)
    v_belt = np.array([-float(conveyor_speed), 0.0, 0.0], dtype=float)

    # Spawn upstream on conveyor so targets smoothly travel through JAKA reachable window [0.05, 0.70]
    red_x0 = float(rng.uniform(0.36, 0.44))
    blue_x0 = float(rng.uniform(0.58, 0.66))
    red_y = float(rng.uniform(-1.04, -1.00))
    blue_y = float(rng.uniform(-1.04, -1.00))
    z_obj = 0.153

    red_p0 = np.array([red_x0, red_y, z_obj], dtype=float)
    blue_p0 = np.array([blue_x0, blue_y, z_obj], dtype=float)
    targets = {
        "red": ("red", red_p0, v_belt.copy()),
        "blue": ("blue", blue_p0, v_belt.copy()),
    }

    wp_off = np.asarray(workpoint_offset, dtype=float)
    h_home = np.array([float(rng.uniform(0.36, 0.48)), -1.48, 0.44], dtype=float)
    h_drop_center = HUMAN_DROP_WP_GOAL - wp_off
    h_drop_lift = h_drop_center + np.array([0.0, -0.04, 0.14], dtype=float)
    h_home_after = np.array([0.36, -1.50, 0.44], dtype=float)

    # Predicted target position along moving conveyor at time t
    def target_at(p0: np.ndarray, ts: float) -> np.ndarray:
        return p0 + v_belt * ts

    axis = np.array([float(rng.uniform(-0.10, 0.10)), 1.0, float(rng.uniform(-0.06, 0.06))], dtype=float)
    axis = axis / np.linalg.norm(axis)

    sub_mode = scenario
    if scenario == "clear_moving":
        wps = [
            (0.0, h_home),
            (6.0, h_home + np.array([0.05, 0.03, 0.01])),
            (14.0, h_home + np.array([-0.04, 0.02, -0.01])),
            (25.0, h_home),
        ]
        spec = MovingHumanSpec(scenario, sub_mode, seed, True, wps, axis, None, False, conveyor_speed_mps=conveyor_speed)

    elif scenario == "transient_crossing":
        p_mid = target_at(red_p0, 2.2)
        wps = [
            (0.0, h_home),
            (1.1, np.array([p_mid[0] - 0.16, -1.26, 0.36])),
            (2.2, np.array([p_mid[0] + 0.05, -1.16, 0.32])),
            (3.4, np.array([0.66, -1.36, 0.42])),
            (5.0, h_home),
            (25.0, h_home),
        ]
        spec = MovingHumanSpec(scenario, sub_mode, seed, True, wps, axis, None, False, conveyor_speed_mps=conveyor_speed)

    elif scenario == "hesitate_withdraw":
        p_t2 = target_at(red_p0, 2.2) - wp_off + np.array([0.0, 0.0, 0.03])
        near = p_t2 + np.array([0.06, -0.14, 0.12])
        osc_a = p_t2 + np.array([0.10, -0.13, 0.13])
        osc_b = p_t2 + np.array([-0.05, -0.16, 0.11])
        wps = [
            (0.0, h_home),
            (1.3, near),
            (2.1, osc_a),
            (2.9, osc_b),
            (3.7, osc_a),
            (5.1, h_home),
            (25.0, h_home),
        ]
        spec = MovingHumanSpec(scenario, sub_mode, seed, True, wps, axis, None, False, conveyor_speed_mps=conveyor_speed)

    elif scenario == "human_grasp_same":
        # Human tracks moving red ball, grasps at t=3.4s, lifts, carries to SHARED DROP ZONE (t=5.8s), returns home!
        p_26 = target_at(red_p0, 2.6) - wp_off + np.array([0.0, -0.05, 0.05])
        p_34 = target_at(red_p0, 3.4) - wp_off + np.array([0.0, 0.0, 0.015])
        wps = [
            (0.0, h_home),
            (1.0, p_26 + np.array([0.0, -0.16, 0.10])),
            (2.6, p_26),
            (3.4, p_34),
            (4.1, p_34 + np.array([0.0, -0.06, 0.15])),
            (5.2, h_drop_lift),
            (6.0, h_drop_center),
            (6.6, h_drop_lift),
            (7.8, h_home_after),
            (25.0, h_home_after),
        ]
        spec = MovingHumanSpec(scenario, sub_mode, seed, True, wps, axis, "red", True, conveyor_speed_mps=conveyor_speed)

    elif scenario == "human_grasp_other":
        # Human tracks moving blue ball, grasps at t=3.4s, carries to SHARED DROP ZONE while robot picks red!
        p_26 = target_at(blue_p0, 2.6) - wp_off + np.array([0.0, -0.05, 0.05])
        p_34 = target_at(blue_p0, 3.4) - wp_off + np.array([0.0, 0.0, 0.015])
        wps = [
            (0.0, h_home),
            (1.0, p_26 + np.array([0.0, -0.16, 0.10])),
            (2.6, p_26),
            (3.4, p_34),
            (4.2, p_34 + np.array([0.0, -0.08, 0.16])),
            (5.6, h_drop_lift + np.array([0.05, -0.04, 0.04])),
            (6.5, h_drop_center),
            (7.1, h_drop_lift),
            (8.4, h_home_after),
            (25.0, h_home_after),
        ]
        spec = MovingHumanSpec(scenario, sub_mode, seed, True, wps, axis, "blue", True, conveyor_speed_mps=conveyor_speed)

    elif scenario == "human_busy_or_cancel":
        if seed % 2 == 0:
            sub_mode = "human_busy_blocking"
            p_25 = target_at(red_p0, 2.5) - wp_off + np.array([0.0, -0.10, 0.13])
            wps = [
                (0.0, h_home),
                (1.4, p_25),
                (3.6, p_25 + np.array([-0.03, -0.02, 0.02])),
                (5.2, h_home),
                (25.0, h_home),
            ]
            spec = MovingHumanSpec(scenario, sub_mode, seed, False, wps, axis, None, False, conveyor_speed_mps=conveyor_speed)
        else:
            sub_mode = "human_cancel_after_accept"
            p_26 = target_at(red_p0, 2.6) - wp_off + np.array([0.0, -0.07, 0.06])
            wps = [
                (0.0, h_home),
                (1.0, p_26 + np.array([0.0, -0.16, 0.10])),
                (2.6, p_26),
                (3.8, p_26 + np.array([-0.02, -0.03, 0.03])),
                (5.2, h_home),
                (25.0, h_home),
            ]
            spec = MovingHumanSpec(
                scenario, sub_mode, seed, True, wps, axis, "red", True,
                will_cancel_at_s=4.0, cancel_if_accepted=True, conveyor_speed_mps=conveyor_speed,
            )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return targets, spec


def eval_moving_human(spec: MovingHumanSpec, t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    def _pos(ts: float) -> np.ndarray:
        wps = spec.waypoints
        if ts <= wps[0][0]:
            return wps[0][1].copy()
        for (t0, p0), (t1, p1) in zip(wps[:-1], wps[1:]):
            if ts <= t1:
                a = (ts - t0) / max(t1 - t0, 1e-9)
                s = a * a * (3.0 - 2.0 * a)
                return p0 + s * (p1 - p0)
        return wps[-1][1].copy()

    p0 = _pos(t)
    p1 = _pos(t + dt)
    return p0, (p1 - p0) / max(dt, 1e-6)


def _compute_causal_feats_from_history(
    hist_t: list[float],
    hist_wp: list[np.ndarray],
    target_pos: np.ndarray,
    other_pos: np.ndarray | None,
    ee_pos: np.ndarray,
    horizon_s: float = 0.8,
) -> dict[str, float]:
    t_arr = np.asarray(hist_t, dtype=float)
    wp_arr = np.asarray(hist_wp, dtype=float)
    t_now = float(t_arr[-1])
    span = t_now - float(t_arr[0])
    d_now = float(np.linalg.norm(wp_arr[-1] - target_pos))
    d_other = float(np.linalg.norm(wp_arr[-1] - other_pos)) if other_pos is not None else 1.5
    corridor_d = point_segment_distance(wp_arr[-1], ee_pos, target_pos)
    if len(t_arr) < 3 or span < horizon_s - 1e-6:
        return {
            "valid": 0.0, "dist_target": d_now, "dist_other": d_other, "corridor_dist": corridor_d,
            "path_speed": 0.0, "net_speed": 0.0, "approach_speed": 0.0, "other_approach_speed": 0.0,
            "retreat_from_min": 0.0, "path_efficiency": 1.0, "monotonic_approach_frac": 0.0,
        }
    grid = np.linspace(t_now - horizon_s, t_now, 5)
    pts = np.stack([np.interp(grid, t_arr, wp_arr[:, j]) for j in range(3)], axis=1)
    step_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    path_len = float(np.sum(step_lens))
    net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
    d_seq = np.linalg.norm(pts - target_pos[None, :], axis=1)
    do_seq = np.linalg.norm(pts - other_pos[None, :], axis=1) if other_pos is not None else np.full(5, 1.5)
    closing = -np.diff(d_seq) / np.diff(grid)
    return {
        "valid": 1.0,
        "dist_target": float(d_seq[-1]),
        "dist_other": float(do_seq[-1]),
        "corridor_dist": float(corridor_d),
        "path_speed": path_len / horizon_s,
        "net_speed": net_disp / horizon_s,
        "approach_speed": float((d_seq[0] - d_seq[-1]) / horizon_s),
        "other_approach_speed": float((do_seq[0] - do_seq[-1]) / horizon_s),
        "retreat_from_min": float(d_seq[-1] - np.min(d_seq)),
        "path_efficiency": float(net_disp / max(path_len, 1e-6)) if path_len > 1e-4 else 1.0,
        "monotonic_approach_frac": float(np.mean(closing > 0.015)),
    }


def _build_obs_row_for_slow_model(
    hist_t: list[float],
    hist_hcenter: list[np.ndarray],
    red_pos: np.ndarray,
    blue_pos: np.ndarray,
    active_tid: str | None,
    ee_pos: np.ndarray,
    *,
    has_robot_target: bool,
    carrying: bool,
    human_available: bool,
    target_owner: str,
) -> dict[str, Any]:
    return {
        "times_s": hist_t[-30:],
        "human_positions": [p.tolist() for p in hist_hcenter[-30:]],
        "target_a": red_pos.tolist(),
        "target_b": blue_pos.tolist(),
        "task_target": active_tid if active_tid in {"red", "blue"} else "red",
        "robot_tcp": ee_pos.tolist(),
        "has_robot_target": bool(has_robot_target),
        "carrying_confirmed": bool(carrying),
        "human_available": bool(human_available),
        "target_owner": str(target_owner),
    }


class MovingConveyorHRCEnv:
    """Full Phase 4 closed-loop environment supporting all 7 controller groups + noise + latency tests."""

    def __init__(self, config_path: str | Path, model_dir: str | Path) -> None:
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.model_dir = Path(model_dir)
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        gcfg = self.cfg["semantic_gate"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.episode_seconds = 20.0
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
        self.place_position = ROBOT_DROP_EE_GOAL.copy()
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
            delegate_min_confidence=0.68,
            max_result_age_s=float(gcfg["max_result_age_s"]),
            delegate_confirm_count=int(gcfg["delegate_confirm_count"]),
        )
        self.wait_ctrl = DelegationWaitState(
            reset_position=self.reset_position,
            wait_pose_tolerance_m=float(rcfg["wait_pose_tolerance_m"]),
            stationary_joint_speed_rad_s=float(rcfg["stationary_joint_speed_rad_s"]),
        )

        # Load locked production models (all pure NumPy, deterministic!)
        self.fast_actor = FastResidualActorNP(self.model_dir / "residual_ppo_fast_actor_v2.npz")
        self.slow_causal_bundle = load_ensemble_bundle(self.model_dir / "intent_slow_state_only_v1.npz")
        self.slow_single_bundle = load_ensemble_bundle(self.model_dir / "intent_slow_single_frame_v1.npz")

        # Precompute exact upright elbow-up init_q at reset_position
        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0,
                self.reset_position,
                posture_center=self.home_q,
                posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        self.init_q = q0.copy()

    def _query_slow(
        self,
        group: str,
        flt: TemporalCommitmentFilter,
        hist_t: list[float],
        hist_hcenter_obs: list[np.ndarray],
        hist_wp_obs: list[np.ndarray],
        red_pos: np.ndarray,
        blue_pos: np.ndarray,
        active_tid: str | None,
        ee_pos: np.ndarray,
        *,
        carrying: bool,
        target_owner: str,
        human_available: bool,
        has_robot_target: bool,
        directive: str = "balanced",
    ) -> tuple[str, float, str, np.ndarray, float, float, str]:
        """Return (action, conf, reason, probs4, commit, entropy, cot_zh)."""
        t_pos = red_pos if active_tid == "red" else (blue_pos if active_tid == "blue" else self.reset_position)
        o_pos = blue_pos if active_tid == "red" else (red_pos if active_tid == "blue" else None)
        feats = _compute_causal_feats_from_history(hist_t, hist_wp_obs, t_pos, o_pos, ee_pos, horizon_s=0.8)

        # Operator natural-language directive override (e.g., robot_only_human_busy)
        eff_human_avail = bool(human_available) and (directive != "robot_only_human_busy")

        if group == "M1_fast_only":
            act = "carry_to_place" if carrying else "continue_robot_grasp"
            p = np.array([1.0, 0.0, 0.0, 0.0]) if not carrying else np.array([0.0, 1.0, 0.0, 0.0])
            return act, 0.99, "fast_only_no_slow", p, 0.0, 0.0, "无慢系统(纯快系统直接执行)。"

        if group == "M3a_naive_rule":
            # Instantaneous proximity/corridor threshold rule (no temporal velocity / commitment check)
            if carrying:
                return "carry_to_place", 0.99, "carrying", np.array([0, 1, 0, 0], float), 0.0, 0.0, "规则: 搬运中。"
            if not has_robot_target or target_owner == "human":
                return "wait_for_target", 0.95, "no_target", np.array([0, 0, 1, 0], float), 0.0, 0.0, "规则: 等待。"
            if eff_human_avail and feats["dist_target"] < 0.30 and feats["dist_target"] < feats["dist_other"] - 0.04:
                return "delegate_to_human", 0.92, "naive_proximity_delegate", np.array([0.04, 0, 0.04, 0.92]), 0.92, 0.25, "瞬时距离规则: 人手靠近即委派。"
            if feats["dist_target"] < 0.35 or feats["corridor_dist"] < 0.16:
                return "wait_for_target", 0.85, "naive_wait", np.array([0.1, 0, 0.85, 0.05]), 0.05, 0.35, "瞬时距离规则: 共享区等待。"
            return "continue_robot_grasp", 0.92, "naive_clear", np.array([0.92, 0, 0.08, 0]), 0.0, 0.20, "瞬时距离规则: 通道清晰。"

        if group == "M3b_strong_rule":
            # Strong hand-crafted temporal geometric rule (0.8s approach speed + efficiency + monotonicity)
            if carrying:
                return "carry_to_place", 0.99, "carrying", np.array([0, 1, 0, 0], float), 0.0, 0.0, "强时序规则: 搬运中。"
            if not has_robot_target or target_owner == "human":
                return "wait_for_target", 0.95, "no_target", np.array([0, 0, 1, 0], float), 0.0, 0.0, "强时序规则: 等待。"
            if feats["valid"] < 0.5:
                act = "wait_for_target" if (feats["dist_target"] < 0.28 or feats["corridor_dist"] < 0.16) else "continue_robot_grasp"
                return act, 0.85, "startup", np.array([0.85, 0, 0.15, 0]) if act == "continue_robot_grasp" else np.array([0.15, 0, 0.85, 0]), 0.0, 0.3, "强时序规则: 初始化窗口。"
            commit_rule = (
                eff_human_avail
                and feats["dist_target"] < 0.29
                and feats["approach_speed"] > 0.040
                and feats["monotonic_approach_frac"] >= 0.75
                and feats["path_efficiency"] >= 0.72
                and feats["retreat_from_min"] < 0.018
                and (feats["dist_other"] - feats["dist_target"]) > 0.07
            )
            if commit_rule:
                return "delegate_to_human", 0.94, "strong_rule_commit", np.array([0.02, 0, 0.04, 0.94]), 0.94, 0.20, "强时序规则: 满足速度/单调性阈值委派。"
            in_shared = feats["dist_target"] < 0.34 or feats["corridor_dist"] < 0.16
            if in_shared:
                on_other = feats["dist_other"] < 0.28 and feats["other_approach_speed"] > 0.03 and feats["corridor_dist"] >= 0.16 and feats["dist_target"] >= 0.24
                if not on_other:
                    return "wait_for_target", 0.88, "strong_rule_wait", np.array([0.10, 0, 0.88, 0.02]), 0.02, 0.30, "强时序规则: 共享区等待。"
            return "continue_robot_grasp", 0.92, "strong_rule_clear", np.array([0.92, 0, 0.08, 0]), 0.0, 0.20, "强时序规则: 继续抓取。"

        # Learned neural slow models: M2, M4, M5, M6
        obs_row = _build_obs_row_for_slow_model(
            hist_t, hist_hcenter_obs, red_pos, blue_pos, active_tid, ee_pos,
            has_robot_target=has_robot_target, carrying=carrying,
            human_available=eff_human_avail, target_owner=target_owner,
        )
        s18 = extract_causal_state_18d(obs_row)[None, :]

        if group == "M5_single_frame_no_filter":
            # Single-frame static MLP (no temporal history & no TemporalCommitmentFilter)
            dummy_emb = np.zeros((1, 960), dtype=np.float32)
            probs = predict_ensemble_proba(self.slow_single_bundle, s18, dummy_emb)[0]
            idx = int(np.argmax(probs))
            act = CANONICAL_LABELS[idx]
            conf = float(probs[idx])
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0))) / math.log(4.0))
            return act, conf, "single_frame_raw", probs, float(probs[3]), ent, f"单帧模型原始输出: {act} ({conf:.2f})。"

        # Learned causal slow head (M2, M4, M6) + Bayesian TemporalCommitmentFilter
        probs = predict_ensemble_proba(self.slow_causal_bundle, s18, None)[0]
        # Optional natural-language directive bias (e.g., human_priority_red boosts delegation prior on red)
        if directive == "human_priority_red" and active_tid == "red" and eff_human_avail and feats["dist_target"] < 0.36:
            probs = probs * np.array([0.75, 1.0, 0.85, 1.55])
            probs = probs / np.sum(probs)

        fout = flt.step(
            probs,
            target_id=active_tid,
            target_owner=target_owner,
            human_available=eff_human_avail,
            carrying_confirmed=carrying,
            has_robot_target=has_robot_target,
            approach_speed=feats["approach_speed"],
            path_efficiency=feats["path_efficiency"],
        )
        act = fout.filtered_action
        conf = float(fout.belief[LABEL_TO_IDX[act]])
        if group == "M2_slow_wait_only" and act == "delegate_to_human":
            act = "wait_for_target"
            return act, conf, "wait_only_downgraded", fout.belief, fout.commitment_score, fout.entropy_norm, "仅等待消融组: 禁用委派，转为等待。"
        return act, conf, fout.reason, fout.belief, fout.commitment_score, fout.entropy_norm, fout.cot_summary_zh

    def run_episode(
        self,
        scenario: str,
        seed: int,
        group: str = "M6_ours_full",
        *,
        obs_noise_std_m: float = 0.0,
        slow_period_s: float = 0.35,
        slow_latency_s: float = 0.25,
        packet_drop_prob: float = 0.0,
        directive: str = "balanced",
        conveyor_speed: float = 0.022,
        record_frames: bool = False,
        operator_input: Callable[[float], OperatorInput | None] | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        targets_init, hspec = sample_moving_scenario(scenario, seed, self.workpoint_offset, conveyor_speed=conveyor_speed)
        ledger = SharedDropLedger(
            shared_drop_wp=HUMAN_DROP_WP_GOAL,
            offer_expiry_s=float(self.cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(self.cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=0.090,
        )
        for tid, (color, pos, vel) in targets_init.items():
            ledger.add_target(tid, color, pos, vel)

        self.shield.reset()
        # M5 disables hysteresis (confirm=1) to isolate temporal commitment filter + gate hysteresis gain;
        # M3a also uses confirm=1 (naive instantaneous rule); M3b/M2/M4/M6 use confirm=2.
        confirm_cnt = 1 if group in {"M3a_naive_rule", "M5_single_frame_no_filter"} else 2
        self.gate = BoundedSemanticGate(
            delegate_min_confidence=0.72 if group in {"M4_ours_no_rl", "M6_ours_full", "M2_slow_wait_only"} else 0.72,
            max_result_age_s=float(self.cfg["semantic_gate"]["max_result_age_s"]),
            delegate_confirm_count=confirm_cnt,
        )
        self.wait_ctrl.redundant_resets_avoided = 0
        self.wait_ctrl.resets_triggered_after_delegation = 0
        # Bayesian log-odds smoothing with Phase 3 calibrated uncertainty thresholds (entropy <= 0.62, commit >= 0.72)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=1)

        use_rl = group not in {"M4_ours_no_rl"}
        residual_scale = 0.011 if use_rl else 0.0

        noise_rng = np.random.default_rng(seed * 97 + 13)
        q = self.init_q.copy()
        qd = np.zeros(6, dtype=float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, dtype=float)

        stage = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None

        pending_slow: list[tuple[float, float, str | None, str, float, str, np.ndarray, float, float, str]] = []
        latest_slow = (0.0, active_tid, "continue_robot_grasp", 0.95, "init", np.array([0.95, 0.0, 0.05, 0.0]), 0.0, 0.15, "初始化协作任务。")
        next_slow_t = 0.0
        last_proposed_msg_t = -1.0
        reject_cooldown_until: dict[str, float] = {}

        hist_t: list[float] = []
        hist_hcenter_obs: list[np.ndarray] = []
        hist_wp_obs: list[np.ndarray] = []

        min_h_clr = float("inf")
        min_s_pt = float("inf")
        min_s_cap = float("inf")
        shield_steps = 0
        retreat_steps = 0
        wait_steps = 0
        false_delegations = 0
        semantic_switches = 0
        prev_auth_act: str | None = None
        ee_vels: list[np.ndarray] = []
        frames: list[dict[str, Any]] = []
        human_cancel_done = False
        first_delegation_t: float | None = None

        for step in range(self.max_steps):
            t = step * self.dt
            scripted = operator_input is None
            if scripted:
                h_pos, h_vel = eval_moving_human(hspec, t, self.dt)
                h_available = hspec.human_available
            else:
                manual = operator_input(t)
                if manual is None:
                    break
                h_pos, h_vel, h_available = manual.position, manual.velocity, manual.available
            h_wp = h_pos + self.workpoint_offset
            obstacle = ObstacleState(
                position=h_pos, velocity=h_vel,
                radius=float(hcfg["radius"]), length=float(hcfg["length"]), axis=hspec.axis,
            )

            # Noisy 3D hand-tracker observation (only affects slow-system perception; physical safety shield uses exact geometry)
            if obs_noise_std_m > 0.0:
                h_pos_obs = h_pos + noise_rng.normal(0.0, obs_noise_std_m, size=3)
            else:
                h_pos_obs = h_pos.copy()
            hist_t.append(t)
            hist_hcenter_obs.append(h_pos_obs)
            hist_wp_obs.append(h_pos_obs + self.workpoint_offset)

            if scripted:
                # 1) Exogenous human agent responds to offers / physically attaches / cancels
                for tid, rec in ledger.targets.items():
                    if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                        if hspec.human_available and hspec.will_accept and (hspec.intended_target == tid):
                            ledger.human_accept(tid, t, hspec.human_available)
                        else:
                            # Human declines unsolicited or wrong-target delegation!
                            ledger.human_reject(tid, t, reason="not_intended_or_busy")
                    elif rec.owner == "human" and rec.phase == "human_reserved":
                        if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not human_cancel_done and t >= hspec.will_cancel_at_s:
                            ledger.human_cancel(tid, t, reason="human_aborted_before_grasp")
                            human_cancel_done = True
                        else:
                            ledger.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=False)
                    # Even without delegation (e.g., M1/M2 or human_grasp_other), if human reaches its intended target physically, human grabs it!
                    if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted) and hspec.intended_target == tid:
                        ledger.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=True)
            elif manual.action:
                for tid, rec in ledger.targets.items():
                    if manual.action == "accept" and rec.phase == "on_table" and rec.proposal_at is not None:
                        ledger.human_accept(tid, t, h_available)
                        break
                    if manual.action == "cancel":
                        if ledger.human_cancel(tid, t) or ledger.human_reject(tid, t):
                            break
                    if manual.action == "grasp" and ledger.human_try_attach(tid, t, h_wp, h_available):
                        break

            # 2) Target assignment for robot
            if carried_tid is None:
                avail = ledger.available_robot_targets()
                if active_tid is not None:
                    rc = ledger.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail_sorted = sorted(avail, key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_tid = avail_sorted[0].target_id
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            # 3) Deliver completed asynchronous slow responses
            still_p = []
            for item in pending_slow:
                if t >= item[0] - 1e-9:
                    latest_slow = item[1:]
                else:
                    still_p.append(item)
            pending_slow = still_p

            # 4) Periodically trigger async slow query (with optional packet drop)
            if t >= next_slow_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                raw_act, conf, rsn, probs4, commit, ent, cot_zh = self._query_slow(
                    group, flt, hist_t, hist_hcenter_obs, hist_wp_obs,
                    ledger.targets["red"].position, ledger.targets["blue"].position,
                    active_tid, ee,
                    carrying=(carried_tid is not None),
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    human_available=h_available,
                    has_robot_target=(cur_rec is not None and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    directive=directive,
                )
                if packet_drop_prob <= 0.0 or noise_rng.random() >= packet_drop_prob:
                    pending_slow.append((t + slow_latency_s, t, active_tid, raw_act, conf, rsn, probs4, commit, ent, cot_zh))
                next_slow_t = t + slow_period_s

            # 5) Bounded Semantic Gate authorization
            t_req, req_tid, raw_act, conf, raw_rsn, probs4, commit, ent, cot_zh = latest_slow
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            if group == "M1_fast_only":
                auth_act = "carry_to_place" if carried_tid is not None else "continue_robot_grasp"
                gate_reason = "fast_only"
            else:
                g_res = self.gate.authorize(
                    raw_action=raw_act, confidence=conf,
                    result_time_s=t_req, now_s=t,
                    result_target_id=req_tid, current_target_id=active_tid,
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    carrying_confirmed=(carried_tid is not None),
                    human_available=h_available,
                )
                auth_act = g_res.authorized_action
                gate_reason = g_res.reason

            if prev_auth_act is not None and auth_act != prev_auth_act:
                semantic_switches += 1
            prev_auth_act = auth_act

            # 6) Handle authorized delegation proposal (strictly deduplicated per fresh slow-system message)
            if (
                auth_act == "delegate_to_human"
                and active_tid is not None
                and carried_tid is None
                and t_req > last_proposed_msg_t + 1e-9
                and t >= reject_cooldown_until.get(active_tid, -1.0)
            ):
                last_proposed_msg_t = t_req
                proposed = ledger.propose_delegation(active_tid, t, h_available, reason=raw_rsn)
                if proposed:
                    if first_delegation_t is None:
                        first_delegation_t = t
                    if scripted:
                        if not (h_available and hspec.will_accept and hspec.intended_target == active_tid):
                            false_delegations += 1
                            ledger.human_reject(active_tid, t, reason="false_delegation_declined")
                            reject_cooldown_until[active_tid] = t + 0.80
                        else:
                            ledger.human_accept(active_tid, t, h_available)
                if ledger.targets[active_tid].owner == "human":
                    alts = [r for r in ledger.available_robot_targets() if r.target_id != active_tid]
                    if alts:
                        active_tid = alts[0].target_id
                        stage = "pre_grasp"
                    else:
                        active_tid = None
                        stage = self.wait_ctrl.post_delegation_stage(ee, qd, has_alternate_robot_target=False)

            # 7) Nominal fast-system Cartesian command (tracking moving target!)
            desired_delta = np.zeros(3, dtype=float)
            hold_tid = None
            goal_pos = self.reset_position.copy()
            stage_code = 0
            if stage == "waiting_after_delegation":
                wait_steps += 1
                stage_code = 3
            elif carried_tid is not None:
                stage = "place"
                stage_code = 2
                goal_pos = self.place_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_tid, t, self.place_position)
                    carried_tid = None
                    active_tid = None
                    stage = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif stage == "reset":
                stage_code = 3
                goal_pos = self.reset_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                wait_steps += 1
                stage_code = 3
            else:
                rec = ledger.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    stage_code = 0
                    # Predictive lead slightly ahead of moving conveyor target
                    goal_pos = rec.position + rec.velocity * 0.25 + self.pre_grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    stage_code = 1
                    hold_tid = active_tid
                    goal_pos = rec.position + self.grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    xy_d = float(np.linalg.norm(vec[:2]))
                    z_d = float(abs(vec[2]))
                    if (
                        dist <= float(tcfg["grasp_tolerance_m"])
                        and xy_d <= float(tcfg["grasp_xy_tolerance_m"])
                        and z_d <= float(tcfg["grasp_z_tolerance_m"])
                    ):
                        if ledger.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            # 8) Residual PPO v2 3-D Cartesian residual BEFORE Safety Shield
            if use_rl and residual_scale > 0.0 and stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = self.shield.robot_human_clearance(self.ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, np.asarray(obstacle.position, float), obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(obstacle.velocity, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee,
                    goal_pos=goal_pos,
                    u_nom=desired_delta,
                    obstacle=obstacle,
                    human_clearance=cur_clr,
                    closing_speed=close_spd,
                    stage=stage,
                    prev_action=prev_res,
                    pred_horizon_s=self.safety_cfg.prediction_horizon_s,
                )
                act_rl = self.fast_actor.predict(obs_rl)
                u_res = np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
                u_cand = desired_delta + u_res
                un = float(np.linalg.norm(u_cand))
                if un > float(self.safety_cfg.max_action_norm) and un > 1e-9:
                    u_cand = u_cand * (float(self.safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, dtype=float)

            # 9) Predictive Safety Shield + Self-Collision-Aware IK + Joint Verification
            link_pts = self.ik.link_positions(q)
            s_dec = self.shield.filter_cartesian(u_cand, ee, obstacle, self.dt, robot_probe_points=link_pts[:-1])
            if s_dec.intervention != "none":
                shield_steps += 1
            if s_dec.retreat_active:
                retreat_steps += 1

            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
            q_ik, _, _ = self.ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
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
            q_next, jtag, h_clr, _ = self.shield.verify_joint_step(
                self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"])
            )
            if jtag != "none":
                shield_steps += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            ee_vels.append((ee - ee_prev) / self.dt)

            sc_rep = self.ik.self_clearance_report(q)
            min_h_clr = min(min_h_clr, h_clr)
            min_s_pt = min(min_s_pt, sc_rep.min_point_clearance_m)
            min_s_cap = min(min_s_cap, sc_rep.min_capsule_clearance_m)

            # 10) Advance moving conveyor & Shared Drop Zone ledger
            ledger.tick(
                t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee,
                carry_offset=self.carry_offset,
                conveyor_exit_x=-0.16,
                hold_target_id=hold_tid,
            )

            if record_frames and (step % 2 == 0 or step == self.max_steps - 1):
                frames.append({
                    "step": step, "t": round(t, 3), "stage": stage,
                    "active_target": active_tid, "carried": carried_tid,
                    "raw_action": raw_act, "auth_action": auth_act, "gate_reason": gate_reason,
                    "probs": np.round(probs4, 3).tolist(), "commit": round(commit, 3), "entropy": round(ent, 3),
                    "cot_zh": cot_zh, "h_clear": round(h_clr, 4), "s_cap": round(sc_rep.min_capsule_clearance_m, 4),
                    "targets": ledger.snapshot(),
                })

            if on_step is not None:
                on_step({
                    "t": t, "stage": stage, "active_target": active_tid,
                    "suggestion": raw_act, "authorized": auth_act, "gate_reason": gate_reason,
                    "probabilities": probs4.copy(), "confidence": conf, "observation_time": t_req,
                    "clearance": h_clr, "safety": s_dec.intervention, "joint_check": jtag,
                    "robot": np.vstack([self.ik.link_positions(q), ee]), "operator": h_pos.copy(),
                    "workpoint": h_wp.copy(), "targets": ledger.snapshot(),
                    "offers": [tid for tid, rec in ledger.targets.items()
                               if rec.phase == "on_table" and rec.proposal_at is not None],
                })

            if ledger.all_resolved() and carried_tid is None and stage in {"search", "waiting_after_delegation"}:
                break

        # Compute mean jerk (m/s^3)
        if len(ee_vels) >= 3:
            v_arr = np.asarray(ee_vels, dtype=float)
            acc = np.diff(v_arr, axis=0) / self.dt
            jerk = np.linalg.norm(np.diff(acc, axis=0) / self.dt, axis=1)
            mean_jerk = float(np.mean(jerk))
        else:
            mean_jerk = 0.0

        rob_c = ledger.counts["robot_completed"]
        hum_c = ledger.counts["human_completed"]
        team_c = rob_c + hum_c
        return {
            "scenario": scenario,
            "sub_mode": hspec.sub_mode,
            "seed": seed,
            "group": group,
            "obs_noise_std_m": obs_noise_std_m,
            "slow_latency_s": slow_latency_s,
            "duration_s": round((step + 1) * self.dt, 2),
            "robot_completed": rob_c,
            "human_completed": hum_c,
            "team_completed": team_c,
            "full_success": int(team_c == 2 and min_h_clr >= 0.08),
            "missed": ledger.counts["missed"],
            "delegations_proposed": ledger.counts["delegations_proposed"],
            "delegations_accepted": ledger.counts["delegations_accepted"],
            "delegations_rejected": ledger.counts["delegations_rejected"],
            "delegations_cancelled": ledger.counts["delegations_cancelled"],
            "false_delegations": false_delegations if operator_input is None else None,
            "semantic_switches": semantic_switches,
            "collision": int(min_h_clr <= 0.0),
            "min_human_clearance_m": round(min_h_clr, 5),
            "min_self_capsule_m": round(min_s_cap, 5),
            "shield_steps": shield_steps,
            "retreat_steps": retreat_steps,
            "wait_steps": wait_steps,
            "mean_jerk_mps3": round(mean_jerk, 3),
            "stale_blocked": self.gate.stats["stale_or_future_blocked"],
            "target_mismatch_blocked": self.gate.stats["target_mismatch_blocked"],
            "busy_human_blocked": self.gate.stats["busy_human_blocked"],
            "frames": frames,
        }
