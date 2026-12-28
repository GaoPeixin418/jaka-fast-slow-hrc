"""Pure-NumPy residual fast actor & observation builder (zero gymnasium/torch dependency).
Safe to import inside D:\\isaacsim\\python.bat as well as Conda Python.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield


def build_fast_rl_obs_np(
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

    return np.concatenate(
        [
            ee,
            np.clip(goal_vec, -1.0, 1.0),
            np.array([min(goal_dist, 1.5)], dtype=float),
            u_dir,
            np.clip(rel_h_now, -1.0, 1.0),
            np.array([np.clip(human_clearance, -0.2, 1.5)], float),
            np.clip(np.asarray(obstacle.velocity, float), -0.5, 0.5),
            np.array([np.clip(closing_speed, -0.5, 0.5)], float),
            np.clip(rel_h_pred, -1.0, 1.0),
            stage_oh,
            np.clip(np.asarray(prev_action, float).reshape(3), -1.0, 1.0),
        ]
    ).astype(np.float32)


class FastResidualActorNP:
    """Deterministic NumPy MLP actor loaded from .npz (<0.05 ms/step)."""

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
