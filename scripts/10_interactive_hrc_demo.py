r"""Real-Time Interactive Human-Robot Collaboration Demo (Keyboard + Mouse).

Runs the ACTUAL trained models & controllers at 30 Hz:
  - 6-DOF JAKA ZU7 URDF kinematics (JakaURDFKinematics)
  - Trained 3-D Residual PPO Fast Policy (residual_ppo_fast_actor_v2.npz)
  - 0.85 s Predictive Active-Retreat Safety Shield (PredictiveSafetyShield)
  - Trained 18-D Historical Slow-System Intent Ensemble (intent_slow_state_only_v1.npz)
  - Runtime Semantic Authority Shield & Ownership Automaton (RSAS)

Launch:
  python D:\jaka_vla_paper\scripts\10_interactive_hrc_demo.py
Then open http://127.0.0.1:8765 in any browser.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from aiohttp import web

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
    ROBOT_DROP_EE_GOAL,
    _build_obs_row_for_slow_model,
    _compute_causal_feats_from_history,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)


class InteractiveHRCSim:
    """Real-time 30 Hz interactive HRC simulation engine."""

    def __init__(self) -> None:
        cfg_path = ROOT / "configs" / "paper_base.yaml"
        model_dir = ROOT / "models"
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])  # 1/30 s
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
        self.place_position = np.array([0.14, -1.19, 0.245], float)
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], float)
        self.h_radius = float(hcfg["radius"])
        self.h_length = float(hcfg["length"])
        self.h_axis = np.asarray(hcfg["nominal_axis"], float)
        self.h_axis = self.h_axis / max(float(np.linalg.norm(self.h_axis)), 1e-9)

        self.safety_cfg = SafetyConfig.from_dict(
            scfg,
            self_hard_margin_m=float(self_cfg["hard_margin_m"]),
            ee_floor_z=float(rcfg["ee_floor_z"]),
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.wait_ctrl = DelegationWaitState(
            reset_position=self.reset_position,
            wait_pose_tolerance_m=float(rcfg["wait_pose_tolerance_m"]),
            stationary_joint_speed_rad_s=float(rcfg["stationary_joint_speed_rad_s"]),
        )
        self.fast_actor = FastResidualActorNP(model_dir / "residual_ppo_fast_actor_v2.npz")
        self.slow_bundle = load_ensemble_bundle(model_dir / "intent_slow_state_only_v1.npz")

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

        # Interactive user toggles
        self.mode = "full"  # "full" | "fast_only" | "no_rl"
        self.belt_speed = 0.025  # m/s
        self.sensor_noise_enabled = False
        self.auto_accept_offer = False
        self.paused = False
        self.rng = np.random.default_rng(2026)

        self.reset()

    def _log_event(self, msg: str, level: str = "info") -> None:
        self.events.appendleft({"t": round(self.t, 2), "msg": msg, "level": level})

    def reset(self) -> None:
        self.t = 0.0
        self.step_idx = 0
        self.q = self.init_q.copy()
        self.qd = np.zeros(6, float)
        self.ee = self.ik.fk(self.q)
        self.prev_ee = self.ee.copy()
        self.prev_vel = np.zeros(3, float)
        self.prev_acc = np.zeros(3, float)
        self.prev_res = np.zeros(3, float)
        self.last_u_res = np.zeros(3, float)
        self.last_u_safe = np.zeros(3, float)
        self.last_jerk = 0.0
        self.last_h_clr = 0.50
        self.last_s_clr = 0.11
        self.last_shield_tag = "none"
        self.last_retreat = False
        self.collisions = 0
        self.shield_steps = 0
        self.robot_done_total = 0
        self.human_done_total = 0
        self.missed_total = 0

        # Human interactive state (user controls target workpoint!)
        self.human_wp = np.array([0.42, -1.36, 0.30], float)
        self.human_target_wp = self.human_wp.copy()
        self.human_vel = np.zeros(3, float)
        self.human_turbo = False
        self.human_available = True  # False when holding tool (T key)
        self.prohibit_delegation = False  # P key
        self.directive_version = 1
        self.cache_refill_until_t = 0.0
        self.human_holding_tid: str | None = None

        self.shield.reset()
        self.flt = TemporalCommitmentFilter()
        self.rsas = RuntimeSemanticAuthorityShield(
            delegate_min_confidence=0.72,
            max_entropy=0.62,
            min_reliability=0.25,
            max_result_age_s=0.80,
            delegate_confirm_count=2,
        )
        self.auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=np.array([0.14, -1.20, 0.19], float),
            drop_radius_m=0.075,
            offer_expiry_s=2.0,
            reserved_lease_s=4.5,
            abort_clear_radius_m=0.14,
            human_grasp_radius_m=0.085,
        )
        self.events: deque[dict[str, Any]] = deque(maxlen=28)
        self.ball_seq = 0
        self.next_spawn_t = 0.0
        self.auto.targets.clear()
        self.human_holding_tid = None
        self.carried_tid = None
        self.active_tid: str | None = None
        self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.42, 0.52)))
        self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.61, 0.71)))
        self.next_spawn_t = float(self.rng.uniform(2.2, 4.0))
        self.stage = "pre_grasp"
        self.hist_t: deque[float] = deque(maxlen=90)
        self.hist_hc: deque[np.ndarray] = deque(maxlen=90)
        self.hist_wp: deque[np.ndarray] = deque(maxlen=90)

        self.pending_props: list[tuple[float, SemanticProposal]] = []
        self.latest_prop: SemanticProposal | None = None
        self.next_slow_t = 0.0
        self.last_probs = [0.7, 0.1, 0.1, 0.1]
        self.last_raw_act = "continue_robot_grasp"
        self.last_auth_act = "continue_robot_grasp"
        self.last_auth_reason = "init"
        self.last_conf = 0.70
        self.last_ent = 0.40
        self.last_streak = 0
        self._log_event("系统已重置，移动鼠标控制人手，体验实时避障与语义委派！", "info")

    def _active_ball_count(self) -> int:
        return sum(1 for r in self.auto.targets.values() if r.phase not in {"robot_completed", "human_completed", "missed"})

    def _spawn_one_random_ball(self, x_override: float | None = None) -> None:
        self.ball_seq += 1
        color = str(self.rng.choice(["red", "blue"]))
        tid = f"{color[0].upper()}{self.ball_seq}"
        x = float(self.rng.uniform(0.65, 0.73)) if x_override is None else float(x_override)
        y = float(self.rng.uniform(-1.055, -0.985))
        vel = np.array([-self.belt_speed, 0.0, 0.0], float)
        self.auto.add_target(tid, color, np.array([x, y, 0.153], float), vel)

    def respawn_balls(self) -> None:
        self._spawn_one_random_ball(x_override=float(self.rng.uniform(0.64, 0.72)))
        self._log_event("已在传送带入口随机投放一颗新目标球", "info")

    def handle_command(self, cmd: dict[str, Any]) -> None:
        ctype = cmd.get("type")
        if ctype == "hand_target":
            x = float(np.clip(cmd.get("x", self.human_target_wp[0]), -0.18, 0.78))
            y = float(np.clip(cmd.get("y", self.human_target_wp[1]), -1.52, -0.78))
            z = float(np.clip(cmd.get("z", self.human_target_wp[2]), 0.14, 0.56))
            self.human_target_wp = np.array([x, y, z], float)
            self.human_turbo = bool(cmd.get("turbo", False))
        elif ctype == "hand_delta":
            dx = float(cmd.get("dx", 0.0))
            dy = float(cmd.get("dy", 0.0))
            dz = float(cmd.get("dz", 0.0))
            self.human_target_wp[0] = float(np.clip(self.human_target_wp[0] + dx, -0.18, 0.78))
            self.human_target_wp[1] = float(np.clip(self.human_target_wp[1] + dy, -1.52, -0.78))
            self.human_target_wp[2] = float(np.clip(self.human_target_wp[2] + dz, 0.14, 0.56))
        elif ctype == "toggle_grasp":
            self._user_toggle_grasp()
        elif ctype == "accept_offer":
            self._user_accept_offer()
        elif ctype == "reject_offer":
            self._user_reject_offer()
        elif ctype == "post_grasp_cancel":
            self._user_cancel_grasp()
        elif ctype == "operator_reset_alarm":
            self._user_reset_alarm()
        elif ctype == "toggle_tool":
            self.human_available = not self.human_available
            if not self.human_available:
                self._log_event("操作员切换为【手持工具忙碌】状态（RSAS 禁止委派）", "warn")
            else:
                self._log_event("操作员放下工具，恢复【空手可用】状态", "info")
        elif ctype == "toggle_prohibit":
            self.prohibit_delegation = not self.prohibit_delegation
            self.directive_version += 1
            self.cache_refill_until_t = self.t + 0.55
            self.flt.reset()
            self.rsas.on_directive_change(self.directive_version, prohibit_delegation=self.prohibit_delegation)
            summary = self.auto.apply_directive_change(
                new_directive_version=self.directive_version,
                prohibit_delegation=self.prohibit_delegation,
                t=self.t,
                human_available=self.human_available,
            )
            if self.prohibit_delegation:
                rev = summary["offers_revoked"] + summary["reservations_revoked"]
                kept = summary["attached_preserved"]
                self._log_event(
                    f"指令翻转 v{self.directive_version}：【禁止委派】撤销抓前目标={rev}，保留已持握={kept}",
                    "warn",
                )
            else:
                self._log_event(f"指令翻转 v{self.directive_version}：【允许主动委派】", "good")
        elif ctype == "set_mode":
            m = str(cmd.get("mode", "full"))
            if m in {"full", "fast_only", "no_rl"}:
                self.mode = m
                label = {"full": "完整系统 (慢系统+RSAS+残差PPO+安全盾)", "fast_only": "仅快系统 (去掉慢系统，纯被动避障)", "no_rl": "去掉残差PPO (仅标称IK+安全盾)"}[m]
                self._log_event(f"切换控制模式 → {label}", "info")
        elif ctype == "set_belt_speed":
            self.belt_speed = float(np.clip(cmd.get("speed", 0.025), 0.0, 0.075))
            for rec in self.auto.targets.values():
                if rec.phase in {"on_table", "offer_pending", "human_reserved"}:
                    rec.velocity = np.array([-self.belt_speed, 0.0, 0.0], float)
        elif ctype == "toggle_noise":
            self.sensor_noise_enabled = not self.sensor_noise_enabled
            self._log_event(f"手部 3 cm 传感噪声 → {'开启' if self.sensor_noise_enabled else '关闭'}", "info")
        elif ctype == "toggle_auto_accept":
            self.auto_accept_offer = not self.auto_accept_offer
            self._log_event(f"自动接受委派邀约 → {'开启' if self.auto_accept_offer else '关闭'}", "info")
        elif ctype == "toggle_pause":
            self.paused = not self.paused
        elif ctype == "respawn":
            self.respawn_balls()
        elif ctype == "reset":
            self.reset()

    def _user_accept_offer(self) -> None:
        for tid, rec in self.auto.targets.items():
            if rec.phase == "offer_pending":
                ok = self.auto.human_accept(tid, self.t, self.human_available)
                if ok:
                    self._log_event(f"操作员接受 {tid} 球委派 → human_reserved (epoch={rec.epoch_id})", "good")
                else:
                    self._log_event(f"接受 {tid} 球委派被 RSAS 拦截（忙碌或禁止委派）", "warn")
                return

    def _user_reject_offer(self) -> None:
        for tid, rec in self.auto.targets.items():
            if rec.phase == "offer_pending":
                self.auto.human_reject(tid, self.t, reason="user_rejected")
                self._log_event(f"操作员拒绝 {tid} 球委派 → 回归机械臂 (epoch={rec.epoch_id})", "info")
                return

    def _user_toggle_grasp(self) -> None:
        # If currently holding a ball, drop/cancel it safely
        if self.human_holding_tid is not None:
            self._user_cancel_grasp()
            return
        if not self.human_available:
            self._log_event("当前正手持工具（忙碌），按 T 放下工具后再抓球", "warn")
            return
        # Try attaching to closest reachable target
        best_tid, best_d = None, 999.0
        for tid, rec in self.auto.targets.items():
            if rec.phase in {"on_table", "offer_pending", "human_reserved"}:
                d = float(np.linalg.norm(self.human_wp - rec.position))
                if d < best_d:
                    best_d, best_tid = d, tid
        if best_tid is not None and best_d <= 0.13:
            rec = self.auto.targets[best_tid]
            # Temporarily allow slightly generous 0.13m click-to-grasp for smooth mouse UX
            old_r = self.auto.human_grasp_radius_m
            self.auto.human_grasp_radius_m = 0.13
            ok = self.auto.human_try_attach(best_tid, self.t, self.human_wp, True, allow_unsolicited=True)
            self.auto.human_grasp_radius_m = old_r
            if ok:
                self.human_holding_tid = best_tid
                self._log_event(f"操作员抓起 {best_tid} 球！移至左前绿色放置区投放，或按 X 触发抓后取消隔离", "good")
                return
        self._log_event("手部距目标球过远（请将黄球移近目标球并降低高度 Z）", "warn")

    def _user_cancel_grasp(self) -> None:
        if self.human_holding_tid is not None:
            tid = self.human_holding_tid
            if self.auto.human_cancel(tid, self.t, reason="user_post_grasp_abort"):
                self.human_holding_tid = None
                self._log_event(f"触发抓后取消！{tid} 球进入 RSAS 隔离态 (quarantine)，请将人手撤离 ≥0.14 m", "danger")
            return
        # Or cancel pre-grasp reservation
        for tid, rec in self.auto.targets.items():
            if rec.phase == "human_reserved":
                self.auto.human_cancel(tid, self.t, reason="user_pre_grasp_cancel")
                self._log_event(f"取消抓前预留 {tid} 球 → 回归机械臂", "info")
                return

    def _user_reset_alarm(self) -> None:
        for tid, rec in self.auto.targets.items():
            if rec.phase == "quarantine_alarm_hold":
                ok = self.auto.operator_reset_alarm(
                    tid, self.t, self.human_wp, release_confirmed=True, remove_object=False
                )
                if ok:
                    self._log_event(f"人工复位报警态成功！{tid} 球安全回归机械臂", "good")
                else:
                    d = float(np.linalg.norm(self.human_wp - rec.position))
                    self._log_event(f"复位被拒：人手距球仅 {d:.2f} m（需撤至 ≥0.14 m）", "danger")
                return

    def step(self) -> dict[str, Any]:
        if self.paused:
            return self.get_state()

        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        self_cfg = rcfg["self_collision"]

        # 1. Smoothly move human hand toward user mouse/keyboard target
        max_h_spd = 1.05 if self.human_turbo else 0.55
        diff_w = self.human_target_wp - self.human_wp
        dist_w = float(np.linalg.norm(diff_w))
        max_step = max_h_spd * self.dt
        if dist_w > 1e-6:
            move = diff_w / dist_w * min(dist_w, max_step)
        else:
            move = np.zeros(3, float)
        self.human_vel = move / self.dt
        self.human_wp = self.human_wp + move
        h_pos = self.human_wp - self.workpoint_offset

        # Observed human state (optionally with 3 cm Gaussian noise)
        if self.sensor_noise_enabled:
            obs_h_pos = h_pos + self.rng.normal(0.0, 0.03, 3)
            obs_h_vel = self.human_vel + self.rng.normal(0.0, 0.05, 3)
        else:
            obs_h_pos = h_pos
            obs_h_vel = self.human_vel
        obs_h_wp = obs_h_pos + self.workpoint_offset

        true_obstacle = ObstacleState(h_pos, self.human_vel, self.h_radius, self.h_length, self.h_axis)
        sens_obstacle = ObstacleState(obs_h_pos, obs_h_vel, self.h_radius, self.h_length, self.h_axis)

        self.hist_t.append(self.t)
        self.hist_hc.append(obs_h_pos.copy())
        self.hist_wp.append(obs_h_wp.copy())

        # Auto-accept offer if enabled & auto-attach when reserved and hand reaches ball
        for tid, rec in self.auto.targets.items():
            if rec.phase == "offer_pending" and self.auto_accept_offer and self.human_available and not self.prohibit_delegation:
                if self.auto.human_accept(tid, self.t, True):
                    self._log_event(f"自动接受 {tid} 球委派 → human_reserved", "good")
            if rec.phase == "human_reserved" and self.human_holding_tid is None:
                if self.auto.human_try_attach(tid, self.t, self.human_wp, self.human_available, allow_unsolicited=False):
                    self.human_holding_tid = tid
                    self._log_event(f"人手接管抓起 {tid} 球！请拖至左前绿色放置区完成投放", "good")

        # 2. Active robot target selection
        if self.carried_tid is None:
            avail = self.auto.available_robot_targets()
            if self.active_tid is not None:
                rc = self.auto.targets.get(self.active_tid)
                if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                    self.active_tid = None
            if self.active_tid is None and avail:
                avail_sorted = sorted(
                    avail,
                    key=lambda r: (float(r.position[0]), float(np.linalg.norm(r.position - self.ee))),
                )
                self.active_tid = avail_sorted[0].target_id
                self.auto.bump_epoch_on_rebind(self.active_tid, self.t)
                if self.stage in {"search", "waiting_after_delegation"}:
                    self.stage = "pre_grasp"

        # 3. Deliver arrived asynchronous slow proposals (~160 ms simulated realistic async lag)
        still_p = []
        for arr_t, prop in self.pending_props:
            if self.t >= arr_t - 1e-9:
                self.latest_prop = prop
            else:
                still_p.append((arr_t, prop))
        self.pending_props = still_p

        # 4. Slow System Inference (~6 Hz async)
        if self.mode != "fast_only" and self.t >= self.next_slow_t - 1e-9:
            cur_rec = self.auto.targets.get(self.active_tid) if self.active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            t_pos = cur_rec.position if cur_rec is not None else self.reset_position
            o_recs = [r for k, r in self.auto.targets.items() if k != self.active_tid and r.phase in {"on_table", "human_reserved"}]
            o_recs.sort(key=lambda r: float(r.position[0]))
            o_pos = o_recs[0].position if o_recs else None
            red_pos = t_pos if (cur_rec is None or cur_rec.color == "red") else (o_pos if o_pos is not None else np.array([0.5, -1.0, 0.153]))
            blue_pos = o_pos if (cur_rec is None or cur_rec.color == "red") else t_pos
            if blue_pos is None:
                blue_pos = np.array([0.65, -1.0, 0.153])
            slow_tid = None if cur_rec is None else ("red" if cur_rec.color == "red" else "blue")
            feats = _compute_causal_feats_from_history(list(self.hist_t), list(self.hist_wp), t_pos, o_pos, self.ee, horizon_s=0.8)

            obs_row = _build_obs_row_for_slow_model(
                list(self.hist_t),
                list(self.hist_hc),
                red_pos,
                blue_pos,
                slow_tid,
                self.ee,
                has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                carrying=(self.carried_tid is not None),
                human_available=self.human_available,
                target_owner=(cur_rec.owner if cur_rec else "none"),
            )
            s18 = extract_causal_state_18d(obs_row)[None, :]
            probs = predict_ensemble_proba(self.slow_bundle, s18, None)[0]
            fout = self.flt.step(
                probs,
                target_id=self.active_tid,
                target_owner=(cur_rec.owner if cur_rec else "none"),
                human_available=self.human_available,
                carrying_confirmed=(self.carried_tid is not None),
                has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                approach_speed=feats["approach_speed"],
                path_efficiency=feats["path_efficiency"],
            )
            raw_act = fout.filtered_action
            conf = float(fout.belief[LABEL_TO_IDX[raw_act]])
            ent = float(fout.entropy_norm)
            self.last_probs = [round(float(x), 4) for x in fout.belief]
            self.last_raw_act = raw_act
            self.last_conf = conf
            self.last_ent = ent

            prop = SemanticProposal(
                raw_action=raw_act,
                confidence=conf,
                entropy=ent,
                result_time_s=self.t,
                target_id=self.active_tid,
                epoch_id=cur_ep,
                reliability=0.92 if not self.sensor_noise_enabled else 0.72,
                abstained=False,
                directive_version=self.directive_version,
            )
            self.pending_props.append((self.t + 0.16, prop))
            self.next_slow_t = self.t + 0.16

        # 5. 30 Hz RSAS Authority Bridge
        cur_rec = self.auto.targets.get(self.active_tid) if self.active_tid else None
        if self.mode == "fast_only":
            if self.carried_tid is not None:
                auth_act = "carry_to_place"
            elif self.active_tid is not None and cur_rec is not None and cur_rec.phase == "on_table":
                auth_act = "continue_robot_grasp"
            else:
                auth_act = "wait_for_target"
            self.last_auth_act = auth_act
            self.last_auth_reason = "fast_only_no_slow_system"
            self.last_streak = 0
        else:
            prop_use = self.latest_prop or SemanticProposal(
                raw_action="continue_robot_grasp",
                confidence=0.90,
                entropy=0.20,
                result_time_s=self.t,
                target_id=self.active_tid,
                epoch_id=(cur_rec.epoch_id if cur_rec else 1),
                directive_version=self.directive_version,
            )
            dec = self.rsas.authorize(
                proposal=prop_use,
                now_s=self.t,
                current_target_id=self.active_tid,
                current_epoch_id=(cur_rec.epoch_id if cur_rec else -1),
                target_owner=(cur_rec.owner if cur_rec else "none"),
                target_phase=(cur_rec.phase if cur_rec else "missed"),
                carrying_confirmed=(self.carried_tid is not None),
                human_available=self.human_available,
                current_directive_version=self.directive_version,
                cache_refilling=(self.t < self.cache_refill_until_t),
            )
            auth_act = dec.authorized_action
            self.last_auth_act = auth_act
            self.last_auth_reason = dec.reason
            self.last_streak = dec.confirm_streak

            if auth_act == "delegate_to_human" and self.active_tid is not None:
                if self.auto.propose_delegation(self.active_tid, self.t, self.human_available, directive_version=self.directive_version):
                    self._log_event(
                        f"RSAS 授权主动委派 {self.active_tid} 球！(按 Y 接受 / N 拒绝，2s 后超时回收)",
                        "good",
                    )
                    self.stage = "waiting_after_delegation"

        # 6. 30 Hz Fast Motion Control (Nominal IK + Residual PPO + Predictive Safety Shield)
        desired_delta = np.zeros(3, float)
        goal_pos = self.reset_position.copy()
        hold_tid: str | None = None
        u_max = float(self.safety_cfg.max_action_norm)

        if self.carried_tid is not None:
            self.stage = "place"
            goal_pos = self.place_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            xy_dist = float(np.linalg.norm(vec[:2]))
            z_dist = abs(float(vec[2]))
            if xy_dist <= 0.045 and z_dist <= 0.040:
                self.auto.robot_complete(self.carried_tid, self.t, place_pos=self.place_position)
                self.robot_done_total += 1
                self._log_event(f"机械臂成功投放 {self.carried_tid} 球至共享放置区！", "good")
                self.carried_tid = None
                self.active_tid = None
                self.stage = "reset"
            else:
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        elif auth_act in {"wait_for_target", "delegate_to_human"} or self.active_tid is None:
            goal_pos = self.reset_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            if dist > float(rcfg["wait_pose_tolerance_m"]):
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        elif self.stage == "reset":
            goal_pos = self.reset_position.copy()
            vec = goal_pos - self.ee
            dist = float(np.linalg.norm(vec))
            if dist <= float(tcfg["reset_tolerance_m"]):
                self.stage = "search"
            else:
                desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
        else:
            rec = self.auto.targets[self.active_tid]
            if self.stage not in {"pre_grasp", "descend"}:
                self.stage = "pre_grasp"
            if self.stage == "pre_grasp":
                goal_pos = rec.position + rec.velocity * 0.35 + self.pre_grasp_offset
                vec = goal_pos - self.ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                    self.stage = "descend"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
            if self.stage == "descend":
                hold_tid = self.active_tid
                goal_pos = rec.position + self.grasp_offset
                vec = goal_pos - self.ee
                dist = float(np.linalg.norm(vec))
                if (
                    dist <= float(tcfg["grasp_tolerance_m"])
                    and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"])
                    and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"])
                ):
                    if self.auto.robot_attach(self.active_tid, self.t):
                        self.carried_tid = self.active_tid
                        self.stage = "place"
                        self._log_event(f"机械臂抓起 {self.carried_tid} 球 → 开始搬运至共享放置区", "info")
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)

        # Residual PPO detour before shield
        u_res = np.zeros(3, float)
        if self.mode != "no_rl" and self.stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
            cur_clr = self.shield.robot_human_clearance(self.ik, self.q, sens_obstacle)
            c_pt = PredictiveSafetyShield._closest_point_on_capsule(self.ee, obs_h_pos, sens_obstacle.length, sens_obstacle.axis)
            diff_h = self.ee - c_pt
            dn_h = float(np.linalg.norm(diff_h))
            close_spd = float(np.dot(obs_h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
            obs_rl = build_fast_rl_obs_np(
                ee_pos=self.ee,
                goal_pos=goal_pos,
                u_nom=desired_delta,
                obstacle=sens_obstacle,
                human_clearance=cur_clr,
                closing_speed=close_spd,
                stage=self.stage,
                prev_action=self.prev_res,
                pred_horizon_s=self.safety_cfg.prediction_horizon_s,
            )
            act_rl = self.fast_actor.predict(obs_rl)
            u_res = np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
            u_cand = desired_delta + u_res
            un = float(np.linalg.norm(u_cand))
            if un > u_max:
                u_cand = u_cand * (u_max / un)
            self.prev_res = act_rl
        else:
            u_cand = desired_delta
            self.prev_res = np.zeros(3, float)
        self.last_u_res = u_res.copy()

        # 0.85 s Predictive Active-Retreat Safety Shield
        link_pts = self.ik.link_positions(self.q)
        s_dec = self.shield.filter_cartesian(u_cand, self.ee, sens_obstacle, self.dt, robot_probe_points=link_pts[:-1])
        self.last_u_safe = s_dec.safe_delta_xyz.copy()
        target_ee = self.ee + s_dec.safe_delta_xyz
        target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
        p_scale = float(rcfg["stage_posture_scale"].get(self.stage, 1.0))
        q_ik, _, _ = self.ik.step_ik(
            self.q,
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
        q_next, jtag, _, s_clr = self.shield.verify_joint_step(
            self.ik, self.q, q_ik, sens_obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"])
        )
        true_h_clr = self.shield.robot_human_clearance(self.ik, q_next, true_obstacle)
        if s_dec.intervention != "none" or jtag != "none":
            self.shield_steps += 1
        if true_h_clr <= 0.0:
            self.collisions += 1

        self.last_h_clr = float(true_h_clr)
        self.last_s_clr = float(s_clr)
        self.last_shield_tag = s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}"
        self.last_retreat = bool(s_dec.retreat_active)

        self.qd = (q_next - self.q) / self.dt
        self.q = q_next
        self.ee = self.ik.fk(self.q)
        vel = (self.ee - self.prev_ee) / self.dt
        acc = (vel - self.prev_vel) / self.dt
        if self.step_idx >= 2:
            self.last_jerk = float(np.linalg.norm((acc - self.prev_acc) / self.dt))
        self.prev_ee, self.prev_vel, self.prev_acc = self.ee.copy(), vel, acc

        # 7. Tick ownership automaton (moves balls, handles offer expiry, lease expiry, quarantine clear/alarm, human drop)
        prev_phases = {k: v.phase for k, v in self.auto.targets.items()}
        self.auto.tick(
            t=self.t,
            dt=self.dt,
            human_workpoint=self.human_wp,
            robot_ee=self.ee,
            carry_offset=self.carry_offset,
            conveyor_exit_x=-0.16,
            hold_target_id=hold_tid,
        )
        for tid, rec in self.auto.targets.items():
            old_p = prev_phases.get(tid)
            if old_p != rec.phase:
                if rec.phase == "human_completed":
                    self.human_done_total += 1
                    if self.human_holding_tid == tid:
                        self.human_holding_tid = None
                    self._log_event(f"操作员成功将 {tid} 球投入共享放置区！", "good")
                elif rec.phase == "missed":
                    self.missed_total += 1
                    self._log_event(f"{tid} 球越过传送带出口漏抓", "warn")
                elif old_p == "human_abort_recovery" and rec.phase == "on_table":
                    self._log_event(f"人手已撤离 ≥0.14 m！{tid} 球解除隔离，安全回归机械臂", "good")
                elif rec.phase == "quarantine_alarm_hold":
                    self._log_event(f"隔离超 3.0 s 人手仍未撤离 → 升级报警锁定！请撤离后按 F 复位", "danger")
                elif old_p == "offer_pending" and rec.phase == "on_table":
                    self._log_event(f"{tid} 球委派邀约超时（2.0 s）→ 回归机械臂", "info")
                elif old_p == "human_reserved" and rec.phase == "on_table":
                    self._log_event(f"{tid} 球预留租约超时（4.5 s）→ 回归机械臂", "info")

        # Continuous random multi-ball spawning along conveyor entry
        entry_clear = all(
            (r.position[0] < 0.56 or r.phase in {"robot_completed", "human_completed", "missed", "robot_attached", "human_attached"})
            for r in self.auto.targets.values()
        )
        if (self.t >= self.next_spawn_t and self._active_ball_count() < 5 and entry_clear) or self._active_ball_count() == 0:
            self._spawn_one_random_ball()
            self.next_spawn_t = self.t + float(self.rng.uniform(2.0, 4.4))
        # Prune old finished targets
        if len(self.auto.targets) > 10:
            done_ids = [k for k, v in self.auto.targets.items() if v.phase in {"robot_completed", "human_completed", "missed"}]
            for k in done_ids[:-2]:
                self.auto.targets.pop(k, None)

        self.t += self.dt
        self.step_idx += 1
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        links = [p.tolist() for p in self.ik.link_positions(self.q)]
        h_center = (self.human_wp - self.workpoint_offset).tolist()
        half_l = 0.5 * self.h_length
        h_p0 = (self.human_wp - self.workpoint_offset - self.h_axis * half_l).tolist()
        h_p1 = (self.human_wp - self.workpoint_offset + self.h_axis * half_l).tolist()
        targets = {}
        for tid, rec in self.auto.targets.items():
            targets[tid] = {
                "pos": [round(float(x), 4) for x in rec.position],
                "color": rec.color,
                "owner": rec.owner,
                "phase": rec.phase,
                "epoch": rec.epoch_id,
            }
        return {
            "t": round(self.t, 2),
            "paused": self.paused,
            "mode": self.mode,
            "belt_speed": round(self.belt_speed, 3),
            "noise": self.sensor_noise_enabled,
            "auto_accept": self.auto_accept_offer,
            "human_available": self.human_available,
            "prohibit_delegation": self.prohibit_delegation,
            "directive_version": self.directive_version,
            "human_wp": [round(float(x), 4) for x in self.human_wp],
            "human_center": [round(float(x), 4) for x in h_center],
            "human_cap": [h_p0, h_p1],
            "human_holding": self.human_holding_tid,
            "links": [[round(float(c), 4) for c in pt] for pt in links],
            "ee": [round(float(x), 4) for x in self.ee],
            "u_res": [round(float(x), 4) for x in self.last_u_res],
            "u_safe": [round(float(x), 4) for x in self.last_u_safe],
            "stage": self.stage,
            "active_tid": self.active_tid,
            "carried_tid": self.carried_tid,
            "targets": targets,
            "drop_zone": [0.14, -1.20, 0.14],
            "probs": self.last_probs,
            "labels": list(CANONICAL_LABELS),
            "raw_act": self.last_raw_act,
            "auth_act": self.last_auth_act,
            "auth_reason": self.last_auth_reason,
            "conf": round(self.last_conf, 3),
            "ent": round(self.last_ent, 3),
            "streak": self.last_streak,
            "h_clr": round(self.last_h_clr, 4),
            "s_clr": round(self.last_s_clr, 4),
            "shield_tag": self.last_shield_tag,
            "retreat": self.last_retreat,
            "jerk": round(self.last_jerk, 1),
            "collisions": self.collisions,
            "shield_steps": self.shield_steps,
            "robot_done": self.robot_done_total,
            "human_done": self.human_done_total,
            "missed": self.missed_total,
            "events": list(self.events),
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>人机协作快慢分层系统 · 实时键鼠交互演示</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --blue: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: "Segoe UI", "Microsoft YaHei", sans-serif; overflow: hidden; height: 100vh; display: flex; flex-direction: column; }
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 8px 16px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { font-size: 16px; font-weight: 700; color: #fff; }
  header .sub { font-size: 12px; color: var(--muted); }
  .toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button, select {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; transition: 0.12s;
  }
  button:hover { border-color: var(--blue); background: #26354d; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  button.warn { background: #92400e; border-color: #f59e0b; color: #fff; }
  button.danger { background: #991b1b; border-color: #ef4444; color: #fff; }
  button.good { background: #166534; border-color: #22c55e; color: #fff; }

  .main { flex: 1; display: grid; grid-template-columns: 1fr 390px; gap: 10px; padding: 10px; min-height: 0; }
  .left-col { display: grid; grid-template-rows: 1.35fr 1fr; gap: 10px; min-height: 0; }
  .viewport {
    position: relative; background: #0f172a; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }
  .viewport .tag {
    position: absolute; top: 8px; left: 10px; background: rgba(15,23,42,0.82);
    border: 1px solid var(--border); padding: 4px 9px; border-radius: 6px; font-size: 12px; pointer-events: none;
  }
  .viewport .hint {
    position: absolute; bottom: 8px; left: 10px; background: rgba(15,23,42,0.82);
    padding: 4px 9px; border-radius: 6px; font-size: 11px; color: var(--muted); pointer-events: none;
  }
  canvas { width: 100%; height: 100%; display: block; }

  .right-col {
    display: flex; flex-direction: column; gap: 8px; overflow-y: auto; padding-right: 2px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .card h2 { font-size: 13px; color: var(--blue); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .kv { background: var(--card); padding: 6px 8px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { font-weight: 700; font-size: 13px; margin-top: 2px; }

  .prob-row { margin-bottom: 6px; }
  .prob-hdr { display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 2px; }
  .bar-bg { height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .bar-fg { height: 100%; transition: width 0.08s; }

  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 700; }
  .b-blue { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .b-green { background: rgba(34,197,94,0.2); color: #4ade80; }
  .b-amber { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .b-red { background: rgba(239,68,68,0.25); color: #f87171; }

  .controls-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .log-box {
    max-height: 145px; overflow-y: auto; font-size: 11px; line-height: 1.5;
    background: #090e1a; border-radius: 6px; padding: 6px 8px; border: 1px solid #1e293b;
  }
  .log-info { color: #cbd5e1; }
  .log-good { color: #4ade80; }
  .log-warn { color: #fbbf24; }
  .log-danger { color: #f87171; font-weight: 600; }
</style>
</head>
<body>
<header>
  <div>
    <h1>人机协作异步快慢分层系统 · 实时键鼠交互 Demo</h1>
    <div class="sub">真实运行：JAKA ZU7 6轴URDF + Residual PPO 残差策略 + 0.85s 预测主动外撤安全盾 + 18维慢系统 + RSAS 权限状态机</div>
  </div>
  <div class="toolbar">
    <select id="modeSel">
      <option value="full">完整系统 (慢系统+RSAS+残差PPO+安全盾)</option>
      <option value="fast_only">仅快系统 (去掉慢系统·纯被动避障抢球)</option>
      <option value="no_rl">去掉残差PPO (仅标称IK+安全盾)</option>
    </select>
    <label style="font-size:12px;color:#94a3b8;">带速 <input id="beltSlider" type="range" min="0" max="0.075" step="0.005" value="0.025" style="width:70px;vertical-align:middle;"></label>
    <button id="btnNoise">3cm噪声: 关</button>
    <button id="btnAutoAcc">自动接受委派: 关</button>
    <button id="btnRespawn">投放新球 (B)</button>
    <button id="btnPause">暂停 (Space)</button>
    <button id="btnReset">重置 (R)</button>
  </div>
</header>

<div class="main">
  <div class="left-col">
    <div class="viewport">
      <div class="tag">3D 实时工位视角（右键拖动旋转视角 · 滚轮升降人手 Z 高度）</div>
      <canvas id="cv3d"></canvas>
      <div class="hint">绿箭头=Residual PPO 提前绕行残差 | 红圈=0.205m 预测外撤触发区 | 橙圈=0.14m RSAS 隔离清场半径</div>
    </div>
    <div class="viewport">
      <div class="tag">俯视精准控手区（在画面内移动鼠标即控制黄球人手 X/Y · 左键点击抓/放球 · 按住 Shift 加速突袭）</div>
      <canvas id="cv2d"></canvas>
      <div class="hint">快捷键：WASD 移手 | Q/E 升降 Z | G/左键 抓放球 | Y 接受委派 | N 拒绝 | X 抓后取消隔离 | F 报警复位 | T 手持工具 | P 禁止委派</div>
    </div>
  </div>

  <div class="right-col">
    <div class="card">
      <h2>实时物理安全与快系统监控 <span id="retreatBadge" class="badge b-green">正常追踪</span></h2>
      <div class="kv-grid">
        <div class="kv"><div class="k">人机表面净空 d_human</div><div class="v" id="valClr">0.500 m</div></div>
        <div class="kv"><div class="k">末端加加速度 Jerk</div><div class="v" id="valJerk">0.0 m/s³</div></div>
        <div class="kv"><div class="k">机械臂阶段 / 碰撞数</div><div class="v" id="valStage">pre_grasp / 0 碰</div></div>
        <div class="kv"><div class="k">已完成 (机 / 人 / 漏)</div><div class="v" id="valScore">0 / 0 / 0</div></div>
      </div>
      <div style="margin-top:8px;">
        <div class="prob-hdr"><span>净空安全条 (0.08m 静态门限 | 0.205m 外撤触发)</span><span id="valShieldTag">none</span></div>
        <div class="bar-bg"><div id="clrBar" class="bar-fg" style="width:100%;background:#22c55e;"></div></div>
      </div>
    </div>

    <div class="card">
      <h2>慢系统语义概率分布 <span id="valConfEnt" style="font-size:11px;color:#94a3b8;">C=0.70 H=0.40</span></h2>
      <div id="probBox"></div>
    </div>

    <div class="card">
      <h2>RSAS 语义权限桥接层 <span id="valDir" class="badge b-blue">允许委派 v1</span></h2>
      <div class="kv-grid" style="margin-bottom:6px;">
        <div class="kv"><div class="k">RSAS 最终授权动作</div><div class="v" id="valAuth">continue_robot_grasp</div></div>
        <div class="kv"><div class="k">连续确认 / 拦截原因</div><div class="v" id="valReason" style="font-size:11px;">streak 0/2</div></div>
        <div class="kv"><div class="k">红球归属 · 阶段 · epoch</div><div class="v" id="valRed" style="font-size:11px;">robot · on_table · e1</div></div>
        <div class="kv"><div class="k">蓝球归属 · 阶段 · epoch</div><div class="v" id="valBlue" style="font-size:11px;">robot · on_table · e1</div></div>
      </div>
      <div class="controls-grid">
        <button id="btnAccept" class="good">接受委派 (Y)</button>
        <button id="btnReject">拒绝委派 (N)</button>
        <button id="btnGrasp">抓球 / 松手 (G)</button>
        <button id="btnCancel" class="danger">抓后取消隔离 (X)</button>
        <button id="btnTool">手持工具忙碌 (T)</button>
        <button id="btnProhibit" class="warn">口头禁止委派 (P)</button>
        <button id="btnAlarmReset" style="grid-column: span 2;">报警态人工复位 (F · 需人手撤离 ≥0.14m)</button>
      </div>
    </div>

    <div class="card" style="flex:1;min-height:130px;display:flex;flex-direction:column;">
      <h2>实时事件与裁决日志</h2>
      <div id="logBox" class="log-box" style="flex:1;"></div>
    </div>
  </div>
</div>

<script>
const ws = new WebSocket(`ws://${location.host}/ws`);
let state = null;
let camYaw = -0.68, camPitch = 0.56, camDist = 1.65;
let orbiting = false, lastMX = 0, lastMY = 0;
let handZ = 0.28;
let shiftHeld = false;

function sendCmd(obj) {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

ws.onmessage = (ev) => {
  state = JSON.parse(ev.data);
  updateHUD(state);
  draw3D(state);
  draw2D(state);
};

// UI Buttons
document.getElementById("modeSel").onchange = (e) => sendCmd({type: "set_mode", mode: e.target.value});
document.getElementById("beltSlider").oninput = (e) => sendCmd({type: "set_belt_speed", speed: parseFloat(e.target.value)});
document.getElementById("btnNoise").onclick = () => sendCmd({type: "toggle_noise"});
document.getElementById("btnAutoAcc").onclick = () => sendCmd({type: "toggle_auto_accept"});
document.getElementById("btnRespawn").onclick = () => sendCmd({type: "respawn"});
document.getElementById("btnPause").onclick = () => sendCmd({type: "toggle_pause"});
document.getElementById("btnReset").onclick = () => sendCmd({type: "reset"});
document.getElementById("btnAccept").onclick = () => sendCmd({type: "accept_offer"});
document.getElementById("btnReject").onclick = () => sendCmd({type: "reject_offer"});
document.getElementById("btnGrasp").onclick = () => sendCmd({type: "toggle_grasp"});
document.getElementById("btnCancel").onclick = () => sendCmd({type: "post_grasp_cancel"});
document.getElementById("btnTool").onclick = () => sendCmd({type: "toggle_tool"});
document.getElementById("btnProhibit").onclick = () => sendCmd({type: "toggle_prohibit"});
document.getElementById("btnAlarmReset").onclick = () => sendCmd({type: "operator_reset_alarm"});

// Keyboard controls
window.addEventListener("keydown", (e) => {
  if (e.key === "Shift") shiftHeld = true;
  const k = e.key.toLowerCase();
  const step = shiftHeld ? 0.055 : 0.03;
  if (k === "w" || e.key === "ArrowUp") sendCmd({type: "hand_delta", dy: step});
  else if (k === "s" || e.key === "ArrowDown") sendCmd({type: "hand_delta", dy: -step});
  else if (k === "a" || e.key === "ArrowLeft") sendCmd({type: "hand_delta", dx: -step});
  else if (k === "d" || e.key === "ArrowRight") sendCmd({type: "hand_delta", dx: step});
  else if (k === "q") { handZ = Math.min(0.55, handZ + 0.03); sendCmd({type: "hand_delta", dz: 0.03}); }
  else if (k === "e") { handZ = Math.max(0.15, handZ - 0.03); sendCmd({type: "hand_delta", dz: -0.03}); }
  else if (k === "g") sendCmd({type: "toggle_grasp"});
  else if (k === "y") sendCmd({type: "accept_offer"});
  else if (k === "n") sendCmd({type: "reject_offer"});
  else if (k === "x") sendCmd({type: "post_grasp_cancel"});
  else if (k === "f") sendCmd({type: "operator_reset_alarm"});
  else if (k === "t") sendCmd({type: "toggle_tool"});
  else if (k === "p") sendCmd({type: "toggle_prohibit"});
  else if (k === "b") sendCmd({type: "respawn"});
  else if (k === "r") sendCmd({type: "reset"});
  else if (k === " ") { e.preventDefault(); sendCmd({type: "toggle_pause"}); }
});
window.addEventListener("keyup", (e) => { if (e.key === "Shift") shiftHeld = false; });

// 3D Orbit + Wheel Z
const cv3d = document.getElementById("cv3d");
cv3d.addEventListener("contextmenu", e => e.preventDefault());
cv3d.addEventListener("mousedown", e => { if (e.button === 2) { orbiting = true; lastMX = e.clientX; lastMY = e.clientY; } });
window.addEventListener("mouseup", () => { orbiting = false; });
window.addEventListener("mousemove", e => {
  if (orbiting) {
    camYaw += (e.clientX - lastMX) * 0.008;
    camPitch = Math.max(0.15, Math.min(1.42, camPitch + (e.clientY - lastMY) * 0.008));
    lastMX = e.clientX; lastMY = e.clientY;
  }
});
window.addEventListener("wheel", e => {
  const dz = e.deltaY < 0 ? 0.025 : -0.025;
  handZ = Math.max(0.15, Math.min(0.55, handZ + dz));
  sendCmd({type: "hand_delta", dz});
}, {passive: true});

// 2D Top-Down Direct Mouse Control
const cv2d = document.getElementById("cv2d");
const XMIN = -0.22, XMAX = 0.82, YMIN = -1.55, YMAX = -0.52;
function map2dToWorld(ev) {
  const r = cv2d.getBoundingClientRect();
  const u = (ev.clientX - r.left) / r.width;
  const v = (ev.clientY - r.top) / r.height;
  return { x: XMIN + u * (XMAX - XMIN), y: YMAX - v * (YMAX - YMIN) };
}
cv2d.addEventListener("mousemove", ev => {
  const w = map2dToWorld(ev);
  sendCmd({type: "hand_target", x: w.x, y: w.y, z: handZ, turbo: shiftHeld});
});
cv2d.addEventListener("mousedown", ev => {
  if (ev.button === 0) sendCmd({type: "toggle_grasp"});
});

const LABEL_ZH = {
  continue_robot_grasp: "继续机械臂抓取 (continue)",
  delegate_to_human: "主动委派人工 (delegate)",
  wait_for_target: "保守等待观察 (wait)",
  carry_to_place: "夹持搬运投放 (carry)"
};
const LABEL_COL = ["#38bdf8", "#22c55e", "#f59e0b", "#a855f7"];

function updateHUD(s) {
  document.getElementById("valClr").textContent = `${s.h_clr.toFixed(3)} m`;
  document.getElementById("valClr").style.color = s.h_clr < 0.08 ? "#ef4444" : (s.h_clr < 0.205 ? "#f59e0b" : "#4ade80");
  document.getElementById("valJerk").textContent = `${s.jerk.toFixed(1)} m/s³`;
  document.getElementById("valStage").textContent = `${s.stage} / ${s.collisions} 碰`;
  document.getElementById("valScore").textContent = `${s.robot_done} / ${s.human_done} / ${s.missed}`;
  document.getElementById("valShieldTag").textContent = s.shield_tag;

  const rb = document.getElementById("retreatBadge");
  if (s.retreat) { rb.textContent = "主动外撤中 (Active Retreat)"; rb.className = "badge b-red"; }
  else if (s.shield_tag !== "none") { rb.textContent = "安全减速干预"; rb.className = "badge b-amber"; }
  else { rb.textContent = "安全追踪中"; rb.className = "badge b-green"; }

  const pct = Math.max(0, Math.min(100, (s.h_clr / 0.40) * 100));
  const cb = document.getElementById("clrBar");
  cb.style.width = `${pct}%`;
  cb.style.background = s.h_clr < 0.08 ? "#ef4444" : (s.h_clr < 0.205 ? "#f59e0b" : "#22c55e");

  document.getElementById("valConfEnt").textContent = `C=${s.conf.toFixed(2)}  H=${s.ent.toFixed(2)}`;
  let phtml = "";
  s.labels.forEach((lb, i) => {
    const p = (s.probs[i] * 100).toFixed(1);
    phtml += `<div class="prob-row"><div class="prob-hdr"><span>${LABEL_ZH[lb] || lb}</span><span>${p}%</span></div>` +
      `<div class="bar-bg"><div class="bar-fg" style="width:${p}%;background:${LABEL_COL[i]};"></div></div></div>`;
  });
  document.getElementById("probBox").innerHTML = phtml;

  const vd = document.getElementById("valDir");
  if (s.prohibit_delegation) { vd.textContent = `禁止委派 v${s.directive_version}`; vd.className = "badge b-red"; }
  else { vd.textContent = `允许委派 v${s.directive_version}`; vd.className = "badge b-blue"; }

  document.getElementById("valAuth").textContent = s.auth_act;
  document.getElementById("valReason").textContent = `streak ${s.streak}/2 · ${s.auth_reason}`;
  const activeBalls = Object.entries(s.targets).filter(([_, r]) => !["robot_completed","human_completed","missed"].includes(r.phase));
  document.getElementById("valRed").textContent = activeBalls[0] ? `${activeBalls[0][0]} · ${activeBalls[0][1].owner} · ${activeBalls[0][1].phase}` : "无活跃目标";
  document.getElementById("valBlue").textContent = activeBalls[1] ? `${activeBalls[1][0]} · ${activeBalls[1][1].owner} · ${activeBalls[1][1].phase} (共${activeBalls.length}球)` : `共 ${activeBalls.length} 颗在途球`;

  document.getElementById("btnNoise").textContent = `3cm噪声: ${s.noise ? "开" : "关"}`;
  document.getElementById("btnNoise").className = s.noise ? "active" : "";
  document.getElementById("btnAutoAcc").textContent = `自动接受委派: ${s.auto_accept ? "开" : "关"}`;
  document.getElementById("btnAutoAcc").className = s.auto_accept ? "active" : "";
  document.getElementById("btnTool").textContent = s.human_available ? "手持工具忙碌 (T): 空手" : "手持工具忙碌 (T): 忙碌中";
  document.getElementById("btnTool").className = s.human_available ? "" : "warn";
  document.getElementById("btnProhibit").textContent = s.prohibit_delegation ? "口头禁止委派 (P): 已禁止" : "口头禁止委派 (P): 允许中";
  document.getElementById("btnProhibit").className = s.prohibit_delegation ? "danger" : "warn";

  const lb = document.getElementById("logBox");
  lb.innerHTML = s.events.map(e => `<div class="log-${e.level}">[${e.t.toFixed(1)}s] ${e.msg}</div>`).join("");
}

function resizeCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, w, h};
}

// Simple 3D Perspective Projection
function proj3d(p, w, h) {
  const cx = 0.28, cy = -1.00, cz = 0.25;
  const x = p[0] - cx, y = p[1] - cy, z = p[2] - cz;
  const cosY = Math.cos(camYaw), sinY = Math.sin(camYaw);
  const cosP = Math.cos(camPitch), sinP = Math.sin(camPitch);
  const rx = cosY * x - sinY * y;
  const ry = sinY * x + cosY * y;
  const rz = z;
  const vy = cosP * ry - sinP * rz;
  const vz = sinP * ry + cosP * rz;
  const depth = camDist - vy;
  const f = Math.min(w, h) * 1.15 / Math.max(0.25, depth);
  return { sx: w * 0.5 + rx * f, sy: h * 0.56 - vz * f, f, depth };
}

function draw3D(s) {
  const {ctx, w, h} = resizeCanvas(cv3d);
  ctx.fillStyle = "#0b1222";
  ctx.fillRect(0, 0, w, h);

  // Conveyor belt polygon
  const beltCorners = [[-0.20, -1.10, 0.115], [0.76, -1.10, 0.115], [0.76, -0.94, 0.115], [-0.20, -0.94, 0.115]];
  ctx.beginPath();
  beltCorners.forEach((p, i) => { const q = proj3d(p, w, h); if (i === 0) ctx.moveTo(q.sx, q.sy); else ctx.lineTo(q.sx, q.sy); });
  ctx.closePath();
  ctx.fillStyle = "#1e293b"; ctx.fill();
  ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.5; ctx.stroke();

  // Shared Drop Zone
  const dz = proj3d(s.drop_zone, w, h);
  ctx.beginPath(); ctx.arc(dz.sx, dz.sy, 0.11 * dz.f, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(34,197,94,0.18)"; ctx.fill();
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2; ctx.stroke();
  ctx.fillStyle = "#86efac"; ctx.font = "11px sans-serif";
  ctx.fillText("共享放置区", dz.sx - 28, dz.sy + 4);

  // Target balls
  Object.entries(s.targets).forEach(([tid, rec]) => {
    if (rec.phase === "robot_completed" || rec.phase === "human_completed" || rec.phase === "missed") return;
    const q = proj3d(rec.pos, w, h);
    // Quarantine 0.14m ring
    if (rec.owner === "quarantine") {
      ctx.beginPath(); ctx.arc(q.sx, q.sy, 0.14 * q.f, 0, Math.PI * 2);
      ctx.strokeStyle = "#ef4444"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
    } else if (rec.phase === "offer_pending") {
      ctx.beginPath(); ctx.arc(q.sx, q.sy, 0.08 * q.f, 0, Math.PI * 2);
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.5; ctx.stroke();
    } else if (rec.owner === "human") {
      ctx.beginPath(); ctx.arc(q.sx, q.sy, 0.08 * q.f, 0, Math.PI * 2);
      ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.5; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(q.sx, q.sy, Math.max(7, 0.032 * q.f), 0, Math.PI * 2);
    ctx.fillStyle = rec.color === "red" ? "#ef4444" : "#3b82f6"; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#e2e8f0"; ctx.font = "11px sans-serif";
    ctx.fillText(`${tid}[${rec.phase}]`, q.sx + 10, q.sy - 6);
  });

  // Robot 6-DOF links
  const lpts = s.links.map(p => proj3d(p, w, h));
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  for (let i = 0; i < lpts.length - 1; i++) {
    ctx.beginPath(); ctx.moveTo(lpts[i].sx, lpts[i].sy); ctx.lineTo(lpts[i+1].sx, lpts[i+1].sy);
    ctx.strokeStyle = s.retreat ? "#f97316" : "#38bdf8";
    ctx.lineWidth = Math.max(4, (11 - i * 1.1));
    ctx.stroke();
  }
  lpts.forEach((pt, i) => {
    ctx.beginPath(); ctx.arc(pt.sx, pt.sy, i === lpts.length - 1 ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fillStyle = i === lpts.length - 1 ? "#f8fafc" : "#0ea5e9"; ctx.fill();
  });

  // Residual PPO vector arrow (green) & Active retreat indicator
  const eeP = proj3d(s.ee, w, h);
  const resEnd = proj3d([s.ee[0] + s.u_res[0] * 12, s.ee[1] + s.u_res[1] * 12, s.ee[2] + s.u_res[2] * 12], w, h);
  ctx.beginPath(); ctx.moveTo(eeP.sx, eeP.sy); ctx.lineTo(resEnd.sx, resEnd.sy);
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.5; ctx.stroke();

  // Human capsule & workpoint
  const hp0 = proj3d(s.human_cap[0], w, h);
  const hp1 = proj3d(s.human_cap[1], w, h);
  const hwp = proj3d(s.human_wp, w, h);
  ctx.beginPath(); ctx.moveTo(hp0.sx, hp0.sy); ctx.lineTo(hp1.sx, hp1.sy);
  ctx.strokeStyle = s.human_available ? "#facc15" : "#fb923c";
  ctx.lineWidth = Math.max(10, 0.055 * hwp.f); ctx.stroke();
  ctx.beginPath(); ctx.arc(hwp.sx, hwp.sy, 0.205 * hwp.f, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(239,68,68,0.35)"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#fef08a"; ctx.font = "12px sans-serif";
  ctx.fillText(s.human_available ? `人手 (Z=${s.human_wp[2].toFixed(2)}m)` : "人手 [持工具忙碌]", hwp.sx + 10, hwp.sy - 8);
}

function draw2D(s) {
  const {ctx, w, h} = resizeCanvas(cv2d);
  ctx.fillStyle = "#09101f"; ctx.fillRect(0, 0, w, h);
  const toX = x => ((x - XMIN) / (XMAX - XMIN)) * w;
  const toY = y => ((YMAX - y) / (YMAX - YMIN)) * h;
  const scaleX = w / (XMAX - XMIN);

  // Conveyor
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(toX(-0.20), toY(-0.94), toX(0.76) - toX(-0.20), toY(-1.10) - toY(-0.94));
  ctx.strokeStyle = "#475569"; ctx.strokeRect(toX(-0.20), toY(-0.94), toX(0.76) - toX(-0.20), toY(-1.10) - toY(-0.94));
  ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  ctx.fillText("← 传送带运动方向 (-X)", toX(0.24), toY(-0.955));

  // Shared Drop Zone
  ctx.beginPath(); ctx.arc(toX(0.14), toY(-1.20), 0.11 * scaleX, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(34,197,94,0.16)"; ctx.fill();
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2; ctx.stroke();
  ctx.fillStyle = "#86efac"; ctx.fillText("共享放置区", toX(0.08), toY(-1.20));

  // Robot base & arm top-down
  ctx.beginPath();
  s.links.forEach((p, i) => { if (i === 0) ctx.moveTo(toX(p[0]), toY(p[1])); else ctx.lineTo(toX(p[0]), toY(p[1])); });
  ctx.strokeStyle = s.retreat ? "#f97316" : "#38bdf8"; ctx.lineWidth = 6; ctx.stroke();
  ctx.beginPath(); ctx.arc(toX(s.ee[0]), toY(s.ee[1]), 6, 0, Math.PI * 2);
  ctx.fillStyle = "#f8fafc"; ctx.fill();

  // Balls
  Object.entries(s.targets).forEach(([tid, rec]) => {
    if (rec.phase === "robot_completed" || rec.phase === "human_completed" || rec.phase === "missed") return;
    const bx = toX(rec.pos[0]), by = toY(rec.pos[1]);
    if (rec.owner === "quarantine") {
      ctx.beginPath(); ctx.arc(bx, by, 0.14 * scaleX, 0, Math.PI * 2);
      ctx.strokeStyle = "#ef4444"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.beginPath(); ctx.arc(bx, by, 9, 0, Math.PI * 2);
    ctx.fillStyle = rec.color === "red" ? "#ef4444" : "#3b82f6"; ctx.fill();
    ctx.strokeStyle = rec.phase === "offer_pending" ? "#f59e0b" : "#fff"; ctx.lineWidth = 2; ctx.stroke();
  });

  // Human capsule & workpoint
  ctx.beginPath();
  ctx.moveTo(toX(s.human_cap[0][0]), toY(s.human_cap[0][1]));
  ctx.lineTo(toX(s.human_cap[1][0]), toY(s.human_cap[1][1]));
  ctx.strokeStyle = s.human_available ? "#facc15" : "#fb923c"; ctx.lineWidth = 14; ctx.lineCap = "round"; ctx.stroke();
  ctx.beginPath(); ctx.arc(toX(s.human_wp[0]), toY(s.human_wp[1]), 7, 0, Math.PI * 2);
  ctx.fillStyle = "#fef08a"; ctx.fill();
}
</script>
</body>
</html>
"""


async def index_handler(_: web.Request) -> web.Response:
    return web.Response(text=HTML_PAGE, content_type="text/html")


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    sim: InteractiveHRCSim = request.app["sim"]
    request.app["clients"].add(ws)
    try:
        await ws.send_json(sim.get_state())
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                try:
                    cmd = json.loads(msg.data)
                    sim.handle_command(cmd)
                except Exception:
                    pass
    finally:
        request.app["clients"].discard(ws)
    return ws


async def sim_loop(app: web.Application) -> None:
    sim: InteractiveHRCSim = app["sim"]
    while True:
        t0 = time.perf_counter()
        state = sim.step()
        clients = list(app["clients"])
        if clients:
            payload = json.dumps(state, ensure_ascii=False)
            await asyncio.gather(*(c.send_str(payload) for c in clients if not c.closed), return_exceptions=True)
        elapsed = time.perf_counter() - t0
        await asyncio.sleep(max(0.002, sim.dt - elapsed))


async def start_bg(app: web.Application) -> None:
    app["sim_task"] = asyncio.create_task(sim_loop(app))


async def stop_bg(app: web.Application) -> None:
    app["sim_task"].cancel()
    try:
        await app["sim_task"]
    except asyncio.CancelledError:
        pass


def main() -> None:
    app = web.Application()
    app["sim"] = InteractiveHRCSim()
    app["clients"] = set()
    app.router.add_get("/", index_handler)
    app.router.add_get("/ws", ws_handler)
    app.on_startup.append(start_bg)
    app.on_cleanup.append(stop_bg)
    print("=" * 68)
    print("  Interactive HRC Demo Server Running -> http://127.0.0.1:8765")
    print("=" * 68, flush=True)
    web.run_app(app, host="127.0.0.1", port=8765, print=None)


if __name__ == "__main__":
    main()
