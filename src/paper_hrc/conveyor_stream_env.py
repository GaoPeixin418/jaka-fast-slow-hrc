"""Exp 4G: Sustained Continuous Random Multi-Ball Conveyor Stream Environment (45 s Shift, 10 Random Balls).

Evaluates non-saturated industrial line KPIs across all 7 preregistered controller groups (M1..M6):
- Collision-Free Avoidance Rate & Safe Clearance Gate Rate (>= 0.08 m)
- Overall Capture Success Rate = (robot_completed + human_completed) / total_spawned_balls
- Conveyor Miss Rate = missed_balls / total_spawned_balls
- Robot vs Human Individual Completions (strictly separated!)
- Sustained Throughput (balls / minute)
- False Delegations, Safety-Shield Interventions per ball, Active Retreats, and Trajectory Jerk
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from paper_hrc.collaboration_ledger import BoundedSemanticGate, DelegationWaitState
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
    CONTROLLER_GROUPS,
    DROP_SLOTS,
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    SharedDropLedger,
    _compute_causal_feats_from_history,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


@dataclass
class StreamBallSpec:
    target_id: str
    color: str
    spawn_time_s: float
    spawn_pos: np.ndarray
    velocity: np.ndarray


@dataclass
class HumanShiftEvent:
    kind: str                  # "human_grasp" | "hesitate" | "transient_cross" | "busy_block" | "cancel_after_accept"
    target_id: str | None
    start_s: float
    end_s: float
    human_available: bool
    will_accept: bool
    cancel_at_s: float | None
    waypoints: list[tuple[float, np.ndarray]]


@dataclass
class StreamShiftSpec:
    seed: int
    shift_seconds: float
    conveyor_speed_mps: float
    balls: list[StreamBallSpec]
    events: list[HumanShiftEvent]
    axis: np.ndarray
    h_home: np.ndarray


def sample_random_stream_shift(
    seed: int,
    workpoint_offset: np.ndarray,
    *,
    n_balls: int = 12,
    shift_seconds: float = 42.0,
) -> StreamShiftSpec:
    """Generate a deterministic, strictly exogenous 12-ball high-cadence random conveyor stream + mixed human shift."""
    rng = np.random.default_rng(seed)
    v_spd = float(rng.uniform(0.062, 0.078))  # High-cadence industrial sorting belt (0.78m window in ~10-12s!)
    v_belt = np.array([-v_spd, 0.0, 0.0], dtype=float)
    wp_off = np.asarray(workpoint_offset, dtype=float)
    h_home = np.array([0.40, -1.50, 0.44], dtype=float)
    h_drop = HUMAN_DROP_WP_GOAL - wp_off
    h_drop_lift = h_drop + np.array([0.0, -0.04, 0.14], dtype=float)
    axis = np.array([float(rng.uniform(-0.08, 0.08)), 1.0, float(rng.uniform(-0.05, 0.05))], dtype=float)
    axis = axis / np.linalg.norm(axis)

    # Spawn 12 random red/blue balls continuously every ~1.8..2.6 s (~26 balls/min arrival pressure!)
    balls: list[StreamBallSpec] = []
    t_cur = 0.0
    for i in range(n_balls):
        if i == 0:
            t_sp = 0.0
            x_sp = float(rng.uniform(0.46, 0.56))
        elif i == 1:
            t_sp = 0.0
            x_sp = float(rng.uniform(0.64, 0.72))
        else:
            t_cur += float(rng.uniform(1.85, 2.55))
            t_sp = t_cur
            x_sp = float(rng.uniform(0.66, 0.74))
        y_sp = float(rng.uniform(-1.045, -0.995))
        color = "red" if (rng.random() < 0.5) else "blue"
        balls.append(StreamBallSpec(
            target_id=f"ball_{i:02d}_{color}",
            color=color,
            spawn_time_s=round(t_sp, 2),
            spawn_pos=np.array([x_sp, y_sp, 0.153], dtype=float),
            velocity=v_belt.copy(),
        ))

    def ball_pos_at(b: StreamBallSpec, ts: float) -> np.ndarray:
        return b.spawn_pos + b.velocity * max(0.0, ts - b.spawn_time_s)

    # Schedule 5-6 non-overlapping exogenous human collaboration events overlapping robot targets
    event_kinds = ["human_grasp", "hesitate", "human_grasp", "busy_block", "transient_cross", "human_grasp", "cancel_after_accept"]
    rng.shuffle(event_kinds)
    anchor_indices = [0, 2, 5, 7, 9]
    events: list[HumanShiftEvent] = []
    min_next_start = 0.2
    for idx_e, b_idx in enumerate(anchor_indices):
        if b_idx >= len(balls):
            break
        b = balls[b_idx]
        kind = event_kinds[idx_e]
        t_start = max(min_next_start, b.spawn_time_s + 0.5)
        if t_start > shift_seconds - 7.5:
            break

        if kind == "human_grasp":
            # Human approaches ball, grasps at t_start + 2.6s, carries to Shared Drop Zone, returns home!
            t_mid = t_start + 1.8
            t_grasp = t_start + 2.6
            p_mid = ball_pos_at(b, t_mid) - wp_off + np.array([0.0, -0.05, 0.05])
            p_gr = ball_pos_at(b, t_grasp) - wp_off + np.array([0.0, 0.0, 0.015])
            wps = [
                (t_start, h_home),
                (t_start + 0.8, p_mid + np.array([0.0, -0.16, 0.10])),
                (t_mid, p_mid),
                (t_grasp, p_gr),
                (t_grasp + 0.6, p_gr + np.array([0.0, -0.06, 0.15])),
                (t_grasp + 1.5, h_drop_lift),
                (t_grasp + 2.2, h_drop),
                (t_grasp + 2.8, h_drop_lift),
                (t_grasp + 3.6, h_home),
            ]
            events.append(HumanShiftEvent(kind, b.target_id, t_start, t_grasp + 3.6, True, True, None, wps))
            min_next_start = t_grasp + 4.1

        elif kind == "hesitate":
            p_ref = ball_pos_at(b, t_start + 1.8) - wp_off + np.array([0.0, 0.0, 0.03])
            near = p_ref + np.array([0.06, -0.14, 0.12])
            osc_a = p_ref + np.array([0.10, -0.13, 0.13])
            osc_b = p_ref + np.array([-0.05, -0.16, 0.11])
            wps = [
                (t_start, h_home),
                (t_start + 1.1, near),
                (t_start + 1.8, osc_a),
                (t_start + 2.5, osc_b),
                (t_start + 3.2, osc_a),
                (t_start + 4.4, h_home),
            ]
            events.append(HumanShiftEvent(kind, None, t_start, t_start + 4.4, True, False, None, wps))
            min_next_start = t_start + 4.9

        elif kind == "transient_cross":
            p_mid = ball_pos_at(b, t_start + 1.6)
            wps = [
                (t_start, h_home),
                (t_start + 0.9, np.array([max(0.08, p_mid[0] - 0.16), -1.25, 0.35])),
                (t_start + 1.8, np.array([min(0.68, p_mid[0] + 0.08), -1.16, 0.32])),
                (t_start + 2.8, np.array([0.66, -1.36, 0.42])),
                (t_start + 3.9, h_home),
            ]
            events.append(HumanShiftEvent(kind, None, t_start, t_start + 3.9, True, False, None, wps))
            min_next_start = t_start + 4.4

        elif kind == "busy_block":
            p_ref = ball_pos_at(b, t_start + 1.8) - wp_off + np.array([0.0, -0.10, 0.13])
            wps = [
                (t_start, h_home),
                (t_start + 1.2, p_ref),
                (t_start + 3.0, p_ref + np.array([-0.04, -0.02, 0.02])),
                (t_start + 4.4, h_home),
            ]
            events.append(HumanShiftEvent(kind, None, t_start, t_start + 4.4, False, False, None, wps))
            min_next_start = t_start + 4.9

        else:  # cancel_after_accept
            p_mid = ball_pos_at(b, t_start + 1.8) - wp_off + np.array([0.0, -0.07, 0.06])
            wps = [
                (t_start, h_home),
                (t_start + 0.9, p_mid + np.array([0.0, -0.16, 0.10])),
                (t_start + 1.9, p_mid),
                (t_start + 2.9, p_mid + np.array([-0.03, -0.03, 0.03])),
                (t_start + 4.2, h_home),
            ]
            events.append(HumanShiftEvent(kind, b.target_id, t_start, t_start + 4.2, True, True, t_start + 3.0, wps))
            min_next_start = t_start + 4.7

    return StreamShiftSpec(seed, shift_seconds, v_spd, balls, events, axis, h_home)


def eval_shift_human(spec: StreamShiftSpec, t: float, dt: float) -> tuple[np.ndarray, np.ndarray, HumanShiftEvent | None]:
    active_ev: HumanShiftEvent | None = None
    for ev in spec.events:
        if ev.start_s <= t <= ev.end_s:
            active_ev = ev
            break

    def _pos_at(ts: float) -> np.ndarray:
        for ev in spec.events:
            if ev.start_s <= ts <= ev.end_s:
                wps = ev.waypoints
                for (t0, p0), (t1, p1) in zip(wps[:-1], wps[1:]):
                    if ts <= t1:
                        a = (ts - t0) / max(t1 - t0, 1e-9)
                        s = a * a * (3.0 - 2.0 * a)
                        return p0 + s * (p1 - p0)
                return wps[-1][1].copy()
        return spec.h_home.copy()

    p0 = _pos_at(t)
    p1 = _pos_at(t + dt)
    return p0, (p1 - p0) / max(dt, 1e-6), active_ev


class ConveyorStreamHRCEnv:
    """Continuous random multi-ball conveyor stream simulator supporting all 7 controller groups."""

    def __init__(self, config_path: str | Path, model_dir: str | Path) -> None:
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.model_dir = Path(model_dir)
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"],
            rcfg["joint_names"], rcfg["ee_link_name"],
            base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], float)
        self.reset_position = np.asarray(tcfg["reset_position"], float)
        self.place_position = ROBOT_DROP_EE_GOAL.copy()
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], float)

        self.safety_cfg = SafetyConfig.from_dict(
            scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]),
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.fast_actor = FastResidualActorNP(self.model_dir / "residual_ppo_fast_actor_v2.npz")
        self.slow_causal_bundle = load_ensemble_bundle(self.model_dir / "intent_slow_state_only_v1.npz")
        self.slow_single_bundle = load_ensemble_bundle(self.model_dir / "intent_slow_single_frame_v1.npz")

        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0, self.reset_position,
                posture_center=self.home_q, posture_gain=0.40,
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
        hist_hc_obs: list[np.ndarray],
        hist_wp_obs: list[np.ndarray],
        cur_pos: np.ndarray,
        other_pos: np.ndarray | None,
        active_tid: str | None,
        active_color: str,
        ee_pos: np.ndarray,
        *,
        carrying: bool,
        target_owner: str,
        human_available: bool,
        has_robot_target: bool,
    ) -> tuple[str, float, str]:
        feats = _compute_causal_feats_from_history(hist_t, hist_wp_obs, cur_pos, other_pos, ee_pos, horizon_s=0.8)
        if group == "M1_fast_only":
            return ("carry_to_place" if carrying else "continue_robot_grasp"), 0.99, "fast_only"

        if group == "M3a_naive_rule":
            if carrying:
                return "carry_to_place", 0.99, "carrying"
            if not has_robot_target or target_owner == "human":
                return "wait_for_target", 0.95, "no_target"
            if human_available and feats["dist_target"] < 0.30 and feats["dist_target"] < feats["dist_other"] - 0.04:
                return "delegate_to_human", 0.92, "naive_proximity"
            if feats["dist_target"] < 0.35 or feats["corridor_dist"] < 0.16:
                return "wait_for_target", 0.85, "naive_wait"
            return "continue_robot_grasp", 0.92, "naive_clear"

        if group == "M3b_strong_rule":
            if carrying:
                return "carry_to_place", 0.99, "carrying"
            if not has_robot_target or target_owner == "human":
                return "wait_for_target", 0.95, "no_target"
            if feats["valid"] < 0.5:
                return ("wait_for_target" if (feats["dist_target"] < 0.28 or feats["corridor_dist"] < 0.16) else "continue_robot_grasp"), 0.85, "init"
            if (
                human_available and feats["dist_target"] < 0.29 and feats["approach_speed"] > 0.040
                and feats["monotonic_approach_frac"] >= 0.75 and feats["path_efficiency"] >= 0.72
                and feats["retreat_from_min"] < 0.018 and (feats["dist_other"] - feats["dist_target"]) > 0.07
            ):
                return "delegate_to_human", 0.94, "strong_rule_commit"
            if feats["dist_target"] < 0.34 or feats["corridor_dist"] < 0.16:
                on_other = feats["dist_other"] < 0.28 and feats["other_approach_speed"] > 0.03 and feats["corridor_dist"] >= 0.16 and feats["dist_target"] >= 0.24
                if not on_other:
                    return "wait_for_target", 0.88, "strong_rule_wait"
            return "continue_robot_grasp", 0.92, "strong_rule_clear"

        # Learned slow models (M2, M4, M5, M6)
        o_pos_safe = other_pos if other_pos is not None else np.array([0.85, -1.02, 0.153])
        obs_row = {
            "times_s": hist_t[-30:],
            "human_positions": [p.tolist() for p in hist_hc_obs[-30:]],
            "target_a": cur_pos.tolist() if active_color == "red" else o_pos_safe.tolist(),
            "target_b": o_pos_safe.tolist() if active_color == "red" else cur_pos.tolist(),
            "task_target": active_color if active_color in {"red", "blue"} else "red",
            "robot_tcp": ee_pos.tolist(),
            "has_robot_target": bool(has_robot_target),
            "carrying_confirmed": bool(carrying),
            "human_available": bool(human_available),
            "target_owner": str(target_owner),
        }
        s18 = extract_causal_state_18d(obs_row)[None, :]
        if group == "M5_single_frame_no_filter":
            probs = predict_ensemble_proba(self.slow_single_bundle, s18, np.zeros((1, 960), np.float32))[0]
            idx = int(np.argmax(probs))
            return CANONICAL_LABELS[idx], float(probs[idx]), "single_frame"

        probs = predict_ensemble_proba(self.slow_causal_bundle, s18, None)[0]
        fout = flt.step(
            probs, target_id=active_tid, target_owner=target_owner,
            human_available=human_available, carrying_confirmed=carrying,
            has_robot_target=has_robot_target, approach_speed=feats["approach_speed"],
            path_efficiency=feats["path_efficiency"],
        )
        act = fout.filtered_action
        conf = float(fout.belief[LABEL_TO_IDX[act]])
        if group == "M2_slow_wait_only" and act == "delegate_to_human":
            return "wait_for_target", conf, "wait_only_downgraded"
        return act, conf, fout.reason

    def run_shift(
        self,
        seed: int,
        group: str = "M6_ours_full",
        *,
        n_balls: int = 10,
        shift_seconds: float = 48.0,
        obs_noise_std_m: float = 0.0,
    ) -> dict[str, Any]:
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        spec = sample_random_stream_shift(seed, self.workpoint_offset, n_balls=n_balls, shift_seconds=shift_seconds)
        ledger = SharedDropLedger(shared_drop_wp=HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.095)
        spawned_ids: set[str] = set()

        self.shield.reset()
        confirm_cnt = 1 if group in {"M3a_naive_rule", "M5_single_frame_no_filter"} else 2
        gate = BoundedSemanticGate(delegate_min_confidence=0.68, max_result_age_s=0.80, delegate_confirm_count=confirm_cnt)
        wait_ctrl = DelegationWaitState(reset_position=self.reset_position)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.68, entropy_max=0.65, confirm_steps=1)

        use_rl = group not in {"M4_ours_no_rl"}
        noise_rng = np.random.default_rng(seed * 131 + 7)
        q = self.init_q.copy()
        qd = np.zeros(6, float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, float)

        stage = "search"
        active_tid: str | None = None
        carried_tid: str | None = None
        pending_slow: list[tuple[float, float, str | None, str, float, str]] = []
        latest_slow = (0.0, None, "continue_robot_grasp", 0.95, "init")
        next_slow_t = 0.0
        last_prop_t = -1.0
        reject_cd: dict[str, float] = {}
        cancelled_evs: set[int] = set()

        hist_t: list[float] = []
        hist_hc_obs: list[np.ndarray] = []
        hist_wp_obs: list[np.ndarray] = []

        min_h_clr = float("inf")
        min_s_cap = float("inf")
        shield_steps = 0
        retreat_steps = 0
        false_delegations = 0
        ee_vels: list[np.ndarray] = []
        max_steps = int(round(shift_seconds / self.dt))

        for step in range(max_steps):
            t = step * self.dt
            # Spawn newly arriving balls onto the moving conveyor
            for b in spec.balls:
                if b.target_id not in spawned_ids and t >= b.spawn_time_s - 1e-9:
                    ledger.add_target(b.target_id, b.color, b.spawn_pos, b.velocity)
                    spawned_ids.add(b.target_id)

            h_pos, h_vel, active_ev = eval_shift_human(spec, t, self.dt)
            h_wp = h_pos + self.workpoint_offset
            h_avail = active_ev.human_available if active_ev is not None else True
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), spec.axis)

            h_obs = h_pos + noise_rng.normal(0.0, obs_noise_std_m, size=3) if obs_noise_std_m > 0.0 else h_pos.copy()
            hist_t.append(t)
            hist_hc_obs.append(h_obs)
            hist_wp_obs.append(h_obs + self.workpoint_offset)

            # Exogenous human interactions
            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if active_ev is not None and active_ev.human_available and active_ev.will_accept and active_ev.target_id == tid:
                        ledger.human_accept(tid, t, True)
                    else:
                        ledger.human_reject(tid, t, reason="not_intended")
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    if active_ev is not None and active_ev.cancel_at_s is not None and id(active_ev) not in cancelled_evs and t >= active_ev.cancel_at_s:
                        ledger.human_cancel(tid, t, reason="human_aborted")
                        cancelled_evs.add(id(active_ev))
                    else:
                        ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=False)
                if rec.phase == "on_table" and active_ev is not None and active_ev.kind == "human_grasp" and active_ev.target_id == tid:
                    ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=True)

            # Urgent-first (EDF) target selection among reachable balls on conveyor (x >= 0.02 m)
            if carried_tid is None:
                avail = [r for r in ledger.available_robot_targets() if r.position[0] >= 0.02 and r.position[0] <= 0.72]
                if active_tid is not None:
                    rc = ledger.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table" or rc.position[0] < 0.02:
                        active_tid = None
                if active_tid is None and avail:
                    avail.sort(key=lambda r: float(r.position[0]))  # downstream-most urgent ball first!
                    active_tid = avail[0].target_id
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            still_p = []
            for item in pending_slow:
                if t >= item[0] - 1e-9:
                    latest_slow = item[1:]
                else:
                    still_p.append(item)
            pending_slow = still_p

            if t >= next_slow_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                others = [r for k, r in ledger.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = min(others, key=lambda r: float(np.linalg.norm(r.position - h_wp))).position if others else None
                ra, cf, rs = self._query_slow(
                    group, flt, hist_t, hist_hc_obs, hist_wp_obs,
                    cur_rec.position if cur_rec is not None else self.reset_position,
                    o_pos, active_tid, cur_rec.color if cur_rec is not None else "red", ee,
                    carrying=(carried_tid is not None),
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    human_available=h_avail,
                    has_robot_target=(cur_rec is not None and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                )
                pending_slow.append((t + 0.25, t, active_tid, ra, cf, rs))
                next_slow_t = t + 0.35

            t_req, req_tid, raw_act, conf, raw_rsn = latest_slow
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            if group == "M1_fast_only":
                auth_act = "carry_to_place" if carried_tid is not None else "continue_robot_grasp"
            else:
                g_res = gate.authorize(
                    raw_action=raw_act, confidence=conf, result_time_s=t_req, now_s=t,
                    result_target_id=req_tid, current_target_id=active_tid,
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    carrying_confirmed=(carried_tid is not None), human_available=h_avail,
                )
                auth_act = g_res.authorized_action

            if (
                auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None
                and t_req > last_prop_t + 1e-9 and t >= reject_cd.get(active_tid, -1.0)
            ):
                last_prop_t = t_req
                proposed = ledger.propose_delegation(active_tid, t, h_avail, reason=raw_rsn)
                if proposed:
                    intended_ok = (active_ev is not None and active_ev.human_available and active_ev.will_accept and active_ev.target_id == active_tid)
                    if intended_ok:
                        ledger.human_accept(active_tid, t, True)
                    else:
                        false_delegations += 1
                        ledger.human_reject(active_tid, t, reason="false_delegation")
                        reject_cd[active_tid] = t + 0.80
                if ledger.targets[active_tid].owner == "human":
                    alts = sorted(
                        [r for r in ledger.available_robot_targets() if r.target_id != active_tid and 0.02 <= r.position[0] <= 0.72],
                        key=lambda r: float(r.position[0]),
                    )
                    if alts:
                        active_tid = alts[0].target_id
                        stage = "pre_grasp"
                    else:
                        active_tid = None
                        stage = wait_ctrl.post_delegation_stage(ee, qd, has_alternate_robot_target=False)

            desired_delta = np.zeros(3, float)
            hold_tid = None
            goal_pos = self.reset_position.copy()
            if stage == "waiting_after_delegation":
                pass
            elif carried_tid is not None:
                stage = "place"
                goal_pos = self.place_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_tid, t, self.place_position)
                    carried_tid = None
                    active_tid = None
                    stage = "search"  # Immediately pick next upstream ball without wasting time resetting!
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
                rec = ledger.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.30 + self.pre_grasp_offset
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
                        if ledger.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            if use_rl and stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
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
            q_next, jtag, h_clr, _ = self.shield.verify_joint_step(self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            if jtag != "none":
                shield_steps += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            ee_vels.append((ee - ee_prev) / self.dt)

            sc_rep = self.ik.self_clearance_report(q)
            min_h_clr = min(min_h_clr, h_clr)
            min_s_cap = min(min_s_cap, sc_rep.min_capsule_clearance_m)

            ledger.tick(t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=self.carry_offset, conveyor_exit_x=-0.06, hold_target_id=hold_tid)

            if len(spawned_ids) == len(spec.balls) and ledger.all_resolved() and carried_tid is None:
                break

        dur_s = (step + 1) * self.dt
        v_arr = np.asarray(ee_vels, float)
        mean_jerk = float(np.mean(np.linalg.norm(np.diff(np.diff(v_arr, axis=0) / self.dt, axis=0) / self.dt, axis=1))) if len(v_arr) >= 3 else 0.0
        rob_c = ledger.counts["robot_completed"]
        hum_c = ledger.counts["human_completed"]
        team_c = rob_c + hum_c
        missed_c = ledger.counts["missed"]
        return {
            "seed": seed,
            "group": group,
            "n_balls": n_balls,
            "conveyor_speed_mps": round(spec.conveyor_speed_mps, 4),
            "duration_s": round(dur_s, 2),
            "robot_completed": rob_c,
            "human_completed": hum_c,
            "team_completed": team_c,
            "missed": missed_c,
            "capture_success_rate": round(team_c / n_balls, 4),
            "miss_rate": round(missed_c / n_balls, 4),
            "throughput_per_min": round(team_c / max(dur_s / 60.0, 1e-6), 2),
            "collision": int(min_h_clr <= 0.0),
            "clearance_gate_pass": int(min_h_clr >= 0.08),
            "min_human_clearance_m": round(min_h_clr, 4),
            "min_self_capsule_m": round(min_s_cap, 4),
            "delegations_proposed": ledger.counts["delegations_proposed"],
            "delegations_accepted": ledger.counts["delegations_accepted"],
            "delegations_cancelled": ledger.counts["delegations_cancelled"],
            "false_delegations": false_delegations,
            "shield_steps": shield_steps,
            "retreat_steps": retreat_steps,
            "mean_jerk_mps3": round(mean_jerk, 2),
        }
