from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from paper_hrc.kinematics import JakaURDFKinematics


@dataclass
class ObstacleState:
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.035
    length: float = 0.34
    axis: np.ndarray | None = None


@dataclass
class SafetyConfig:
    safe_distance: float = 0.26
    hard_stop_distance: float = 0.11
    prediction_horizon_s: float = 0.50
    max_action_norm: float = 0.018
    slow_down_gain: float = 0.22
    active_retreat_enabled: bool = True
    active_retreat_trigger_distance: float = 0.14
    active_retreat_pretrigger_distance: float = 0.26
    active_retreat_release_distance: float = 0.30
    active_retreat_min_closing_speed: float = 0.008
    active_retreat_action_norm: float = 0.016
    active_retreat_upward_bias: float = 0.30
    active_retreat_hold_steps: int = 10
    active_retreat_ttc_horizon_s: float = 1.00
    active_retreat_probe_radius: float = 0.040
    active_retreat_min_clearance_gain: float = 0.001
    self_hard_margin_m: float = 0.040
    ee_floor_z: float = 0.22

    @classmethod
    def from_dict(cls, d: dict, self_hard_margin_m: float = 0.040, ee_floor_z: float = 0.22) -> "SafetyConfig":
        fields = set(cls.__dataclass_fields__.keys())
        kw = {k: v for k, v in d.items() if k in fields}
        kw["self_hard_margin_m"] = float(self_hard_margin_m)
        kw["ee_floor_z"] = float(ee_floor_z)
        return cls(**kw)


@dataclass
class SafetyDecision:
    safe_delta_xyz: np.ndarray
    min_distance_now: float
    min_distance_pred: float
    intervention: str
    scale: float
    closing_speed: float
    retreat_active: bool
    time_to_pretrigger_s: float
    risk_probe_index: int


class PredictiveSafetyShield:
    """Deterministic multi-probe predictive safety shield (repaired Safety-v3.2-r2 contract).

    Key properties:
    1. Forecasts exogenous human capsule motion across the TTC horizon while
       committing only the single-step candidate robot displacement (fixes the
       original Safety-v3.2 over-extrapolation deadlock).
    2. Monitors TCP plus all robot link probes against the full human-arm capsule.
    3. Enforces active retreat with minimum hold steps and geometric release hysteresis.
    4. Also provides joint-space final verification (human clearance + all-stage self-clearance + floor).
    """

    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self._retreat_active = False
        self._retreat_hold_remaining = 0

    def reset(self) -> None:
        self._retreat_active = False
        self._retreat_hold_remaining = 0

    def filter_cartesian(
        self,
        delta_xyz: np.ndarray,
        ee_position: np.ndarray,
        obstacle: ObstacleState,
        dt: float,
        robot_probe_points: np.ndarray | None = None,
    ) -> SafetyDecision:
        u = np.asarray(delta_xyz, dtype=float).copy()
        u_norm = float(np.linalg.norm(u))
        if u_norm > self.cfg.max_action_norm:
            u = u / (u_norm + 1e-9) * self.cfg.max_action_norm

        p = np.asarray(ee_position, dtype=float)
        obs_p = np.asarray(obstacle.position, dtype=float)
        obs_v = np.asarray(obstacle.velocity, dtype=float)

        probes = [p]
        if robot_probe_points is not None:
            for pt in np.asarray(robot_probe_points, dtype=float).reshape(-1, 3):
                if np.all(np.isfinite(pt)) and not np.allclose(pt, p, atol=1e-6):
                    probes.append(pt)
        probe_array = np.asarray(probes, dtype=float)
        probe_radii = np.zeros(len(probes), dtype=float)
        if len(probes) > 1:
            probe_radii[1:] = max(0.0, float(self.cfg.active_retreat_probe_radius))

        d_now_vals, closest_now_vals = self._clearances(probe_array, probe_radii, obs_p, obstacle)
        risk_idx = int(np.argmin(d_now_vals))
        d_now = float(d_now_vals[risk_idx])
        closest_now = closest_now_vals[risk_idx]
        away_now = self._unit(probe_array[risk_idx] - closest_now)

        robot_speed = u / max(float(dt), 1e-6)
        closing_speed = float(np.dot(obs_v - robot_speed, away_now))

        pred_obs = obs_p + obs_v * self.cfg.prediction_horizon_s
        pred_next = probe_array + u
        d_pred_vals, closest_pred_vals = self._clearances(pred_next, probe_radii, pred_obs, obstacle)
        d_pred_idx = int(np.argmin(d_pred_vals))
        d_pred = float(d_pred_vals[d_pred_idx])
        closest_pred = closest_pred_vals[d_pred_idx]

        intervention = "none"
        scale = 1.0

        trigger = float(self.cfg.active_retreat_trigger_distance)
        pretrigger = max(trigger, float(self.cfg.active_retreat_pretrigger_distance))
        release = max(trigger, float(self.cfg.active_retreat_release_distance))
        if closing_speed >= float(self.cfg.active_retreat_min_closing_speed):
            t_pre = max(0.0, (d_now - pretrigger) / max(closing_speed, 1e-9))
        else:
            t_pre = float("inf")

        ttc_obs = obs_p + obs_v * max(0.0, float(self.cfg.active_retreat_ttc_horizon_s))
        ttc_one_step = float(np.min(self._clearances(probe_array + u, probe_radii, ttc_obs, obstacle)[0]))
        predictive_risk = bool(
            closing_speed >= float(self.cfg.active_retreat_min_closing_speed)
            and t_pre <= max(0.0, float(self.cfg.active_retreat_ttc_horizon_s))
            and ttc_one_step <= pretrigger
        )
        retreat_risk = bool(
            self.cfg.active_retreat_enabled
            and (d_now <= pretrigger or predictive_risk)
            and (
                closing_speed >= float(self.cfg.active_retreat_min_closing_speed)
                or d_pred <= float(self.cfg.hard_stop_distance)
            )
        )

        if retreat_risk:
            self._retreat_active = True
            self._retreat_hold_remaining = max(0, int(self.cfg.active_retreat_hold_steps))
        elif self._retreat_active:
            if self._retreat_hold_remaining > 0:
                self._retreat_hold_remaining -= 1
            elif d_now >= release:
                self._retreat_active = False

        if self._retreat_active and self.cfg.active_retreat_enabled:
            retreat_dir = self._unit(away_now + float(self.cfg.active_retreat_upward_bias) * np.array([0.0, 0.0, 1.0]))
            retreat_u = retreat_dir * min(float(self.cfg.max_action_norm), max(0.0, float(self.cfg.active_retreat_action_norm)))
            next_obs = obs_p + obs_v * max(float(dt), 0.0)
            cur_c = float(np.min(self._clearances(probe_array + u, probe_radii, next_obs, obstacle)[0]))
            ret_c = float(np.min(self._clearances(probe_array + retreat_u, probe_radii, next_obs, obstacle)[0]))
            if ret_c >= cur_c + float(self.cfg.active_retreat_min_clearance_gain):
                u = retreat_u
            intervention = "active_retreat"
            scale = 0.0
        elif d_now <= self.cfg.hard_stop_distance:
            away = self._unit(probe_array[risk_idx] - closest_now)
            outward = max(0.0, float(np.dot(u, away)))
            u = away * min(outward, self.cfg.max_action_norm * 0.5)
            intervention = "hard_stop_project_outward"
            scale = 0.0
        elif d_pred < self.cfg.safe_distance:
            away_pred = self._unit(pred_next[d_pred_idx] - closest_pred)
            inward = float(np.dot(u, -away_pred))
            if inward > 0.0:
                u = u + inward * away_pred
                intervention = "remove_inward_component"
            margin = max(0.0, d_pred - self.cfg.hard_stop_distance)
            denom = max(1e-6, self.cfg.safe_distance - self.cfg.hard_stop_distance)
            scale = float(np.clip(self.cfg.slow_down_gain + margin / denom, 0.0, 1.0))
            u = u * scale
            if intervention == "none":
                intervention = "slow_down"

        return SafetyDecision(
            safe_delta_xyz=u,
            min_distance_now=d_now,
            min_distance_pred=d_pred,
            intervention=intervention,
            scale=scale,
            closing_speed=closing_speed,
            retreat_active=bool(self._retreat_active),
            time_to_pretrigger_s=t_pre,
            risk_probe_index=risk_idx,
        )

    def verify_joint_step(
        self,
        ik: JakaURDFKinematics,
        q_prev: np.ndarray,
        q_cand: np.ndarray,
        obstacle: ObstacleState,
        dt: float,
        max_joint_delta: float = 0.032,
    ) -> tuple[np.ndarray, str, float, float]:
        """Final joint-space safety verification (all-probe human clearance + self-clearance + table floor)."""
        q_prev = ik.clamp(q_prev)
        q_cand = ik.clamp(q_cand)
        obs_next = ObstacleState(
            position=np.asarray(obstacle.position, float) + np.asarray(obstacle.velocity, float) * dt,
            velocity=np.asarray(obstacle.velocity, float).copy(),
            radius=obstacle.radius,
            length=obstacle.length,
            axis=obstacle.axis,
        )
        h_prev = min(self.robot_human_clearance(ik, q_prev, obstacle), self.robot_human_clearance(ik, q_prev, obs_next))
        h_cand = min(self.robot_human_clearance(ik, q_cand, obstacle), self.robot_human_clearance(ik, q_cand, obs_next))
        s_prev = ik.self_clearance(q_prev)
        s_cand = ik.self_clearance(q_cand)
        ee_z_prev = float(ik.fk(q_prev)[2])
        ee_z_cand = float(ik.fk(q_cand)[2])

        tag = "none"
        q_out = q_cand

        # 1) All-stage self-collision floor
        if s_cand < self.cfg.self_hard_margin_m and s_cand < s_prev - 1e-6:
            _, grad = ik.self_clearance_gradient(q_prev)
            gn = float(np.linalg.norm(grad))
            if gn > 1e-6:
                dq = q_out - q_prev
                g_u = grad / gn
                inward = float(np.dot(dq, g_u))
                if inward < 0.0:
                    dq = dq - inward * g_u
                q_try = ik.clamp(q_prev + np.clip(dq + 0.3 * max_joint_delta * g_u, -max_joint_delta, max_joint_delta))
                q_out = q_try if ik.self_clearance(q_try) >= s_prev - 1e-5 else q_prev.copy()
            else:
                q_out = q_prev.copy()
            tag = "self_collision_guard"

        # 2) Table floor guard
        if float(ik.fk(q_out)[2]) < self.cfg.ee_floor_z and float(ik.fk(q_out)[2]) < ee_z_prev - 1e-6:
            q_out = q_prev.copy()
            tag = "ee_floor_guard"

        # 3) Joint-space human clearance guard (handles non-TCP elbow/forearm intrusion)
        h_out = min(self.robot_human_clearance(ik, q_out, obstacle), self.robot_human_clearance(ik, q_out, obs_next))
        if h_out < self.cfg.hard_stop_distance and h_out < h_prev - 1e-6:
            # Greedy 1-step joint escape maximizing predicted human clearance while preserving self-clearance & floor
            best_q = q_prev.copy()
            best_h = h_prev
            step = min(max_joint_delta, 0.025)
            for idx in range(len(q_prev)):
                for sign in (-1.0, 1.0):
                    dq = np.zeros_like(q_prev)
                    dq[idx] = sign * step
                    qt = ik.clamp(q_prev + dq)
                    if float(ik.fk(qt)[2]) < self.cfg.ee_floor_z:
                        continue
                    if ik.self_clearance(qt) < min(s_prev, self.cfg.self_hard_margin_m) - 1e-5:
                        continue
                    ht = min(self.robot_human_clearance(ik, qt, obstacle), self.robot_human_clearance(ik, qt, obs_next))
                    if ht > best_h + 1e-6:
                        best_h = ht
                        best_q = qt
            q_out = best_q
            h_out = best_h
            tag = "joint_human_escape"

        return q_out, tag, float(h_out), float(ik.self_clearance(q_out))

    def robot_human_clearance(self, ik: JakaURDFKinematics, q: np.ndarray, obstacle: ObstacleState) -> float:
        pts = ik.link_positions(q)
        # TCP is index -1 (radius 0); interior link joints get probe radius
        probe_radii = np.full(len(pts), max(0.0, float(self.cfg.active_retreat_probe_radius)), dtype=float)
        probe_radii[-1] = 0.0
        dists, _ = self._clearances(pts, probe_radii, np.asarray(obstacle.position, float), obstacle)
        return float(np.min(dists))

    def _clearances(
        self,
        points: np.ndarray,
        probe_radii: np.ndarray,
        obstacle_center: np.ndarray,
        obstacle: ObstacleState,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        closest_pts = [
            self._closest_point_on_capsule(pt, obstacle_center, obstacle.length, obstacle.axis)
            for pt in points
        ]
        dists = np.asarray(
            [
                float(np.linalg.norm(pt - cp) - obstacle.radius - rad)
                for pt, cp, rad in zip(points, closest_pts, probe_radii)
            ],
            dtype=float,
        )
        return dists, closest_pts

    @staticmethod
    def _closest_point_on_capsule(
        point: np.ndarray,
        center: np.ndarray,
        length: float,
        axis: np.ndarray | None = None,
    ) -> np.ndarray:
        half = 0.5 * max(0.0, float(length))
        if half <= 1e-9:
            return center
        arm_axis = np.array([0.0, 1.0, 0.0], dtype=float) if axis is None else np.asarray(axis, dtype=float)
        n = float(np.linalg.norm(arm_axis))
        arm_axis = np.array([0.0, 1.0, 0.0], dtype=float) if n < 1e-9 else arm_axis / n
        return center + arm_axis * np.clip(float(np.dot(point - center, arm_axis)), -half, half)

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return np.array([0.0, 0.0, 1.0], dtype=float) if n < 1e-9 else v / n
