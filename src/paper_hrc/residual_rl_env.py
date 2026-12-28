from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml

from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


FAST_RL_OBS_DIM = 27
FAST_RL_ACT_DIM = 3
STAGES_RL = ("pre_grasp", "descend", "place", "reset")


def build_fast_rl_obs(
    *,
    ee_pos: np.ndarray,
    goal_pos: np.ndarray,
    u_nom: np.ndarray,
    obstacle: ObstacleState,
    human_clearance: float,
    closing_speed: float,
    stage: str,
    prev_action: np.ndarray,
    pred_horizon_s: float = 0.45,
) -> np.ndarray:
    """Construct the exact 27-D physically invariant fast-control observation shared across training & deployment."""
    ee = np.asarray(ee_pos, dtype=float)
    goal = np.asarray(goal_pos, dtype=float)
    goal_vec = goal - ee
    goal_dist = float(np.linalg.norm(goal_vec))
    u_nom_arr = np.asarray(u_nom, dtype=float)
    u_norm = float(np.linalg.norm(u_nom_arr))
    u_dir = u_nom_arr / max(u_norm, 1e-6) if u_norm > 1e-6 else np.zeros(3, dtype=float)

    closest_now = PredictiveSafetyShield._closest_point_on_capsule(
        ee, np.asarray(obstacle.position, float), obstacle.length, obstacle.axis
    )
    rel_h_now = ee - closest_now

    pred_obs_c = np.asarray(obstacle.position, float) + np.asarray(obstacle.velocity, float) * pred_horizon_s
    closest_pred = PredictiveSafetyShield._closest_point_on_capsule(
        ee, pred_obs_c, obstacle.length, obstacle.axis
    )
    rel_h_pred = ee - closest_pred

    stage_oh = np.array(
        [
            1.0 if stage == "pre_grasp" else 0.0,
            1.0 if stage == "descend" else 0.0,
            1.0 if stage == "place" else 0.0,
        ],
        dtype=float,
    )

    obs = np.concatenate(
        [
            ee,                                                    # 0:3
            np.clip(goal_vec, -1.0, 1.0),                          # 3:6
            np.array([min(goal_dist, 1.5)], dtype=float),          # 6:7
            u_dir,                                                 # 7:10
            np.clip(rel_h_now, -1.0, 1.0),                         # 10:13
            np.array([np.clip(human_clearance, -0.2, 1.5)], float),# 13:14
            np.clip(np.asarray(obstacle.velocity, float), -0.5, 0.5),  # 14:17
            np.array([np.clip(closing_speed, -0.5, 0.5)], float),  # 17:18
            np.clip(rel_h_pred, -1.0, 1.0),                        # 18:21
            stage_oh,                                              # 21:24
            np.clip(np.asarray(prev_action, float).reshape(3), -1.0, 1.0),  # 24:27
        ]
    ).astype(np.float32)
    return obs


class NumpyResidualActor:
    """Zero-dependency deterministic NumPy MLP actor exported from SB3 PPO (<0.05 ms/step)."""

    def __init__(self, weights_path: str | Path) -> None:
        self.weights_path = Path(weights_path)
        data = np.load(str(self.weights_path))
        self.W0 = data["W0"].astype(np.float32)
        self.b0 = data["b0"].astype(np.float32)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.residual_scale = float(data["residual_scale"])
        self.sha256 = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        h = np.tanh(x @ self.W0.T + self.b0)
        h = np.tanh(h @ self.W1.T + self.b1)
        out = h @ self.W2.T + self.b2
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def export_from_sb3_ppo(model: Any, out_path: str | Path, residual_scale: float) -> str:
        policy = model.policy
        mlp = policy.mlp_extractor.policy_net
        # Extract Linear layers from Sequential(Linear, Tanh, Linear, Tanh)
        linears = [m for m in mlp if hasattr(m, "weight")]
        action_net = policy.action_net
        assert len(linears) == 2, f"Expected 2 hidden linear layers, got {len(linears)}"
        W0 = linears[0].weight.detach().cpu().numpy().astype(np.float32)
        b0 = linears[0].bias.detach().cpu().numpy().astype(np.float32)
        W1 = linears[1].weight.detach().cpu().numpy().astype(np.float32)
        b1 = linears[1].bias.detach().cpu().numpy().astype(np.float32)
        W2 = action_net.weight.detach().cpu().numpy().astype(np.float32)
        b2 = action_net.bias.detach().cpu().numpy().astype(np.float32)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(out_path),
            W0=W0, b0=b0, W1=W1, b1=b1, W2=W2, b2=b2,
            residual_scale=np.array(residual_scale, dtype=np.float32),
        )
        return hashlib.sha256(out_path.read_bytes()).hexdigest()


@dataclass
class ResidualEnvProfile:
    name: str
    overlap_prob: float
    y_range: tuple[float, float]
    z_range: tuple[float, float]
    speed_range: tuple[float, float]
    crossing_amplitude: tuple[float, float, float]


PROFILES: dict[str, ResidualEnvProfile] = {
    "clear": ResidualEnvProfile(
        name="clear",
        overlap_prob=0.0,
        y_range=(-1.48, -1.40),
        z_range=(0.38, 0.48),
        speed_range=(0.04, 0.08),
        crossing_amplitude=(0.08, 0.03, 0.02),
    ),
    "shared_crossing": ResidualEnvProfile(
        name="shared_crossing",
        overlap_prob=0.85,
        y_range=(-1.28, -1.16),
        z_range=(0.30, 0.42),
        speed_range=(0.09, 0.15),
        crossing_amplitude=(0.16, 0.08, 0.05),
    ),
    "dynamic_corridor": ResidualEnvProfile(
        name="dynamic_corridor",
        overlap_prob=1.0,
        y_range=(-1.23, -1.12),
        z_range=(0.28, 0.40),
        speed_range=(0.12, 0.18),
        crossing_amplitude=(0.20, 0.10, 0.06),
    ),
}


class ResidualFastControlEnv(gym.Env):
    """Safety-Aware Residual RL Fast-Control Environment (3-D Cartesian residual before Safety Shield).

    Task: Complete full grasp -> place -> reset cycle on a conveyor target while a dynamic
    human-arm capsule sweeps across the shared workspace.
    - Residual action u_res = residual_scale * a_t is added to the nominal IK guide BEFORE
      PredictiveSafetyShield, allowing RL to learn proactive smooth detouring around the
      moving human arm to prevent abrupt safety-shield interventions & active retreats.
    - PredictiveSafetyShield and SelfCollisionAwareIK retain unconditional final authority.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str | Path,
        *,
        profile: str = "dynamic_corridor",
        residual_scale: float = 0.014,
        max_steps: int = 360,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.profile_name = profile
        self.residual_scale = float(residual_scale)
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)

        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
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

        self.safety_cfg = SafetyConfig.from_dict(
            scfg,
            self_hard_margin_m=float(self_cfg["hard_margin_m"]),
            ee_floor_z=float(rcfg["ee_floor_z"]),
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)

        # Pre-compute clean start q at reset_position once (saves huge time across resets!)
        q0 = self.home_q.copy()
        for _ in range(100):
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

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(FAST_RL_OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(FAST_RL_ACT_DIM,), dtype=np.float32)

        self.q = self.init_q.copy()
        self.qd = np.zeros(6, dtype=float)
        self.ee = self.ik.fk(self.q)
        self.stage = "pre_grasp"
        self.target_pos = np.array([0.35, -1.02, 0.153], dtype=float)
        self.target_vel = np.zeros(3, dtype=float)
        self.carried = False
        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=float)
        self.prev_ee_vel = np.zeros(3, dtype=float)
        self.prev_ee_acc = np.zeros(3, dtype=float)
        self.last_goal_dist = 0.0
        self.last_h_clear = 0.5
        self.last_closing_speed = 0.0

        # Exogenous obstacle params
        self.obs_center = np.array([0.35, -1.25, 0.36], dtype=float)
        self.obs_amp = np.array([0.16, 0.08, 0.05], dtype=float)
        self.obs_omega = np.array([1.2, 0.9, 0.7], dtype=float)
        self.obs_phase = np.zeros(3, dtype=float)
        self.obs_axis = np.array([0.0, 1.0, 0.0], dtype=float)
        self.obs_radius = float(hcfg["radius"])
        self.obs_length = float(hcfg["length"])

    def set_profile(self, profile: str) -> None:
        self.profile_name = profile

    def _current_goal(self) -> np.ndarray:
        if self.stage == "pre_grasp":
            return self.target_pos + self.pre_grasp_offset
        if self.stage == "descend":
            return self.target_pos + self.grasp_offset
        if self.stage == "place":
            return self.place_position.copy()
        return self.reset_position.copy()

    def _nominal_delta(self) -> np.ndarray:
        goal = self._current_goal()
        vec = goal - self.ee
        dist = float(np.linalg.norm(vec))
        max_n = float(self.safety_cfg.max_action_norm)
        return vec / max(dist, 1e-9) * min(dist, max_n)

    def _obstacle_at(self, step_idx: int) -> ObstacleState:
        t = step_idx * self.dt
        pos = self.obs_center + self.obs_amp * np.sin(self.obs_omega * t + self.obs_phase)
        vel = self.obs_amp * self.obs_omega * np.cos(self.obs_omega * t + self.obs_phase)
        return ObstacleState(
            position=pos,
            velocity=vel,
            radius=self.obs_radius,
            length=self.obs_length,
            axis=self.obs_axis,
        )

    def _sample_obstacle(self) -> None:
        prof = PROFILES[self.profile_name]
        # Axis tilted slightly from Y
        axis = np.array([float(self.rng.uniform(-0.18, 0.18)), 1.0, float(self.rng.uniform(-0.12, 0.12))], dtype=float)
        self.obs_axis = axis / np.linalg.norm(axis)
        self.obs_amp = np.asarray(prof.crossing_amplitude, dtype=float) * self.rng.uniform(0.75, 1.15, size=3)
        spd = float(self.rng.uniform(*prof.speed_range))
        raw_w = self.rng.uniform(0.6, 1.4, size=3)
        peak_v = float(np.linalg.norm(self.obs_amp * raw_w))
        self.obs_omega = raw_w * (spd / max(peak_v, 1e-6))

        for _ in range(40):
            cx = float(self.rng.uniform(max(0.18, self.target_pos[0] - 0.14), min(0.68, self.target_pos[0] + 0.14)))
            cy = float(self.rng.uniform(*prof.y_range))
            cz = float(self.rng.uniform(*prof.z_range))
            self.obs_center = np.array([cx, cy, cz], dtype=float)
            self.obs_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=3)
            if self.shield.robot_human_clearance(self.ik, self.q, self._obstacle_at(0)) >= 0.24:
                return
        # Safe fallback
        self.obs_center[1] = -1.42

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "profile" in options:
            self.profile_name = str(options["profile"])

        self.shield.reset()
        self.q = self.init_q.copy()
        self.qd = np.zeros(6, dtype=float)
        self.ee = self.ik.fk(self.q)
        self.stage = "pre_grasp"
        self.carried = False
        self.step_count = 0
        self.prev_action = np.zeros(3, dtype=float)
        self.prev_ee_vel = np.zeros(3, dtype=float)
        self.prev_ee_acc = np.zeros(3, dtype=float)

        # Sample target on conveyor reachable window
        tx = float(self.rng.uniform(0.24, 0.62))
        ty = float(self.rng.uniform(-1.05, -0.99))
        self.target_pos = np.array([tx, ty, 0.153], dtype=float)
        self.target_vel = np.array([-0.015, 0.0, 0.0], dtype=float)

        self._sample_obstacle()
        obs0 = self._obstacle_at(0)
        self.last_h_clear = self.shield.robot_human_clearance(self.ik, self.q, obs0)
        self.last_closing_speed = 0.0
        self.last_goal_dist = float(np.linalg.norm(self._current_goal() - self.ee))

        state = build_fast_rl_obs(
            ee_pos=self.ee,
            goal_pos=self._current_goal(),
            u_nom=self._nominal_delta(),
            obstacle=obs0,
            human_clearance=self.last_h_clear,
            closing_speed=0.0,
            stage=self.stage,
            prev_action=self.prev_action,
            pred_horizon_s=self.safety_cfg.prediction_horizon_s,
        )
        return state, {"profile": self.profile_name, "stage": self.stage}

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=float).reshape(3), -1.0, 1.0)
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        self_cfg = rcfg["self_collision"]

        obstacle = self._obstacle_at(self.step_count)
        goal_before = self._current_goal()
        dist_before = float(np.linalg.norm(goal_before - self.ee))
        u_nom = self._nominal_delta()

        # Residual authority active in pre_grasp / descend / place (muted in reset for crisp home convergence)
        res_mult = 1.0 if self.stage in {"pre_grasp", "descend"} else (0.65 if self.stage == "place" else 0.0)
        u_res = act * self.residual_scale * res_mult
        u_cand = u_nom + u_res

        # Deterministic Predictive Safety Shield (unconditional final authority)
        link_pts = self.ik.link_positions(self.q)
        s_dec = self.shield.filter_cartesian(u_cand, self.ee, obstacle, self.dt, robot_probe_points=link_pts[:-1])

        # Self-collision-aware IK + joint-space final verification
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
        q_next, jtag, h_clear, s_clear = self.shield.verify_joint_step(
            self.ik, self.q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"])
        )

        ee_prev = self.ee.copy()
        self.qd = (q_next - self.q) / self.dt
        self.q = q_next
        self.ee = self.ik.fk(self.q)
        ee_vel = (self.ee - ee_prev) / self.dt
        ee_acc = (ee_vel - self.prev_ee_vel) / self.dt
        ee_jerk = (ee_acc - self.prev_ee_acc) / self.dt if self.step_count > 1 else np.zeros(3)
        acc_norm = float(np.linalg.norm(ee_acc))
        jerk_norm = float(np.linalg.norm(ee_jerk))
        self.prev_ee_vel = ee_vel
        self.prev_ee_acc = ee_acc
        self.step_count += 1

        # Update conveyor target
        if self.carried:
            self.target_pos = self.ee + self.carry_offset
        elif self.stage != "descend":
            self.target_pos = self.target_pos + self.target_vel * self.dt

        # Stage progression
        stage_bonus = 0.0
        cycle_done = False
        goal_now = self._current_goal()
        dist_now = float(np.linalg.norm(goal_now - self.ee))
        progress = dist_before - dist_now

        if self.stage == "pre_grasp" and dist_now <= float(tcfg["pre_grasp_tolerance_m"]):
            self.stage = "descend"
            stage_bonus = 3.0
        elif self.stage == "descend":
            vec = goal_now - self.ee
            if (
                dist_now <= float(tcfg["grasp_tolerance_m"])
                and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"])
                and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"])
            ):
                self.carried = True
                self.stage = "place"
                stage_bonus = 10.0
        elif self.stage == "place" and dist_now <= float(tcfg["place_tolerance_m"]):
            self.carried = False
            self.stage = "reset"
            stage_bonus = 10.0
        elif self.stage == "reset" and dist_now <= float(tcfg["reset_tolerance_m"]):
            cycle_done = True
            stage_bonus = 25.0

        # Task-First Safety-Aware Reward:
        # 1) Strong task progress & full-cycle completion (prevents overly timid hovering)
        # 2) Proactive shield-avoidance incentive (curve smoothly around human before triggering retreat)
        # 3) Focused clearance margin shaping near shield boundary (< 0.235 m)
        # 4) Smoothness & parsimonious residual
        shield_triggered = (s_dec.intervention != "none") or (jtag != "none")
        retreat_triggered = bool(s_dec.retreat_active)
        margin_shortfall = max(0.0, 0.235 - h_clear)
        smooth_pen = float(np.sum((act - self.prev_action) ** 2))
        l2_pen = float(np.sum(act ** 2))
        collision = bool(h_clear <= 0.035 or s_clear <= 0.010)
        missed = bool((not self.carried) and self.target_pos[0] < float(tcfg["conveyor"]["exit_x"]))

        terminated = bool(cycle_done or collision or missed)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        reward = (
            26.0 * progress
            + stage_bonus
            - 0.055                                            # clear time pressure to complete cycle
            - (0.28 if retreat_triggered else (0.11 if shield_triggered else 0.0))
            - 1.8 * margin_shortfall
            - 0.018 * smooth_pen
            - 0.008 * l2_pen
            - (25.0 if collision else 0.0)
            - (6.0 if missed else 0.0)
            - (8.0 if truncated else 0.0)
        )

        self.prev_action = act.copy()
        self.last_h_clear = h_clear
        self.last_closing_speed = s_dec.closing_speed
        next_obs = self._obstacle_at(self.step_count)
        state = build_fast_rl_obs(
            ee_pos=self.ee,
            goal_pos=self._current_goal(),
            u_nom=self._nominal_delta(),
            obstacle=next_obs,
            human_clearance=h_clear,
            closing_speed=s_dec.closing_speed,
            stage=self.stage,
            prev_action=self.prev_action,
            pred_horizon_s=self.safety_cfg.prediction_horizon_s,
        )
        info = {
            "stage": self.stage,
            "success": cycle_done,
            "collision": collision,
            "missed": missed,
            "human_clearance": float(h_clear),
            "self_clearance": float(s_clear),
            "shield_triggered": bool(shield_triggered),
            "active_retreat": bool(retreat_triggered),
            "intervention": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
            "acc_norm": acc_norm,
            "jerk_norm": jerk_norm,
            "residual_norm": float(np.linalg.norm(u_res)),
            "links": self.ik.link_positions(self.q),
            "obstacle": obstacle,
            "target_pos": self.target_pos.copy(),
            "carried": self.carried,
        }
        return state, float(reward), terminated, truncated, info
