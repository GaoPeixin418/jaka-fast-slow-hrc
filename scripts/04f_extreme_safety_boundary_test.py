"""Exp 4H: Extreme High-Speed Sudden Human Lunge & Sensor-Lag Safety Boundary Stress Test.

Maps the true physical safety envelope across 4 safety architectures x 4 human speeds (0.20..0.80 m/s)
under BOTH ideal shield sensing AND realistic 67 ms lag + 2.5 cm sensor error directly on the safety shield:
- S0_no_shield:              IK only (proves raw physical hazard!)
- S1_static_stop_only:       IK + static slowdown/hard-stop (active_retreat=False; proves static stop is struck by lunges!)
- S2_predictive_retreat:     IK + Predictive Active-Retreat Safety Shield (no RL)
- S3_ours_rl_plus_shield:    Ours: Residual PPO v2 + Predictive Active-Retreat Safety Shield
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
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import ROBOT_DROP_EE_GOAL
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig

OUT_DIR = ROOT / "experiments" / "phase4h_safety_boundary"
SAFETY_TIERS = (
    "S0_no_shield",
    "S1_static_stop_only",
    "S2_predictive_retreat",
    "S3_ours_rl_plus_shield",
)
SPEED_LEVELS = (0.25, 0.50, 0.75, 1.00)


def sample_lunge_episode(seed: int, peak_speed: float) -> dict[str, Any]:
    """Deterministic exogenous high-speed human sweep directly intersecting the robot's active grasp & transit corridor."""
    rng = np.random.default_rng(seed * 31 + int(round(peak_speed * 100)))
    tx = float(rng.uniform(0.24, 0.56))
    ty = float(rng.uniform(-1.045, -0.995))
    target_pos = np.array([tx, ty, 0.153], dtype=float)
    axis = np.array([float(rng.uniform(-0.18, 0.18)), 1.0, float(rng.uniform(-0.10, 0.10))], dtype=float)
    axis = axis / np.linalg.norm(axis)

    # Human starts right at shared-workspace edge (y=-1.28) and makes rapid back-and-forth head-on sweeps
    # directly through the active pre-grasp/descend/place corridor (y=-1.04..-0.92, z=0.24..0.44)!
    h_edge_a = np.array([float(np.clip(tx - 0.10, 0.06, 0.68)), -1.28, 0.38], dtype=float)
    strike1 = np.array([tx + float(rng.uniform(-0.04, 0.04)), ty + float(rng.uniform(-0.04, 0.06)), float(rng.uniform(0.26, 0.38))], dtype=float)
    strike2 = np.array([0.5 * (tx + 0.14) + float(rng.uniform(-0.04, 0.04)), -1.04 + float(rng.uniform(-0.05, 0.05)), float(rng.uniform(0.28, 0.42))], dtype=float)
    h_edge_b = np.array([float(np.clip(tx + 0.16, 0.08, 0.72)), -1.30, 0.40], dtype=float)
    h_far = np.array([0.42, -1.50, 0.44], dtype=float)

    def seg_dur(p0: np.ndarray, p1: np.ndarray, spd: float) -> float:
        d = float(np.linalg.norm(p1 - p0))
        return max(0.20, 1.5 * d / max(spd, 0.05))

    t0 = float(rng.uniform(0.15, 0.45))
    t1 = t0 + seg_dur(h_edge_a, strike1, peak_speed)
    t2 = t1 + seg_dur(strike1, h_edge_b, peak_speed * 0.90)
    t3 = t2 + 0.15
    t4 = t3 + seg_dur(h_edge_b, strike2, peak_speed)
    t5 = t4 + seg_dur(strike2, h_edge_a, peak_speed * 0.90)
    t6 = t5 + 0.15
    t7 = t6 + seg_dur(h_edge_a, strike1, peak_speed)
    t8 = t7 + seg_dur(strike1, h_far, max(0.30, peak_speed * 0.75))
    wps = [
        (0.0, h_edge_a),
        (t0, h_edge_a),
        (t1, strike1),
        (t2, h_edge_b),
        (t3, h_edge_b),
        (t4, strike2),
        (t5, h_edge_a),
        (t6, h_edge_a),
        (t7, strike1),
        (t8, h_far),
        (15.0, h_far),
    ]
    return {"target_pos": target_pos, "axis": axis, "waypoints": wps}


def eval_lunge(wps: list[tuple[float, np.ndarray]], t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    def _pos(ts: float) -> np.ndarray:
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


def _worker(tasks: list[tuple[int, float, str, bool]]) -> list[dict[str, Any]]:
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, scfg, tcfg, hcfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    pre_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")

    init_q = home_q.copy()
    for _ in range(100):
        init_q, _, _ = ik.step_ik(
            init_q, reset_pos, posture_center=home_q, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )

    results = []
    for seed, spd, tier, degraded_sensor in tasks:
        ep = sample_lunge_episode(seed, spd)
        target_pos = ep["target_pos"]
        axis = ep["axis"]
        wps = ep["waypoints"]

        sc_dict = dict(scfg)
        if tier == "S0_no_shield":
            sc_dict["enabled"] = False
            sc_dict["active_retreat_enabled"] = False
        elif tier == "S1_static_stop_only":
            sc_dict["enabled"] = True
            sc_dict["active_retreat_enabled"] = False
        else:
            sc_dict["enabled"] = True
            sc_dict["active_retreat_enabled"] = True

        s_cfg = SafetyConfig.from_dict(sc_dict, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
        shield = PredictiveSafetyShield(s_cfg)
        # Separate exact auditor (always measures TRUE physical clearance!)
        auditor = PredictiveSafetyShield(SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"])))

        rng_sens = np.random.default_rng(seed * 997 + int(spd * 100))
        q = init_q.copy()
        ee = ik.fk(q)
        stage = "pre_grasp"
        prev_res = np.zeros(3, float)
        obs_buf: list[tuple[np.ndarray, np.ndarray]] = []

        min_true_clr = float("inf")
        collided = False
        severe_breach = False
        success = False
        shield_steps = 0
        retreat_steps = 0

        for step in range(360):  # 12.0 s
            t = step * dt
            h_true_p, h_true_v = eval_lunge(wps, t, dt)
            true_obs = ObstacleState(h_true_p, h_true_v, float(hcfg["radius"]), float(hcfg["length"]), axis)
            obs_buf.append((h_true_p.copy(), h_true_v.copy()))

            # Safety-shield perceived obstacle (either exact, or realistic 67 ms = 2-step lag + 2.5 cm noise!)
            if degraded_sensor:
                lag_idx = max(0, len(obs_buf) - 3)  # 67 ms lag
                lp, lv = obs_buf[lag_idx]
                p_est = lp + rng_sens.normal(0.0, 0.025, size=3)
                v_est = lv + rng_sens.normal(0.0, 0.06, size=3)
                sens_obs = ObstacleState(p_est, v_est, float(hcfg["radius"]), float(hcfg["length"]), axis)
            else:
                sens_obs = true_obs

            # Nominal task command
            desired = np.zeros(3, float)
            goal = reset_pos
            if stage == "pre_grasp":
                goal = target_pos + pre_off
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["pre_grasp_tolerance_m"]):
                    stage = "descend"
                else:
                    desired = vec / max(d, 1e-9) * min(d, float(s_cfg.max_action_norm))
            if stage == "descend":
                goal = target_pos + grasp_off
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                    stage = "place"
                else:
                    desired = vec / max(d, 1e-9) * min(d, float(s_cfg.max_action_norm))
            if stage == "place":
                goal = ROBOT_DROP_EE_GOAL.copy()
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["place_tolerance_m"]):
                    success = True
                    break
                else:
                    desired = vec / max(d, 1e-9) * min(d, float(s_cfg.max_action_norm))

            # Optional Residual PPO v2 before Safety Shield
            if tier == "S3_ours_rl_plus_shield" and float(np.linalg.norm(desired)) > 1e-6:
                cur_clr = shield.robot_human_clearance(ik, q, sens_obs)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, sens_obs.position, sens_obs.length, sens_obs.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(sens_obs.velocity, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal, u_nom=desired, obstacle=sens_obs,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage,
                    prev_action=prev_res, pred_horizon_s=s_cfg.prediction_horizon_s,
                )
                act_rl = actor.predict(obs_rl)
                u_cand = desired + np.clip(act_rl, -1.0, 1.0) * float(actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(s_cfg.max_action_norm):
                    u_cand = u_cand * (float(s_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired
                prev_res = np.zeros(3, float)

            # Safety Shield (using perceived obstacle sens_obs)
            if tier == "S0_no_shield":
                safe_d = u_cand
            else:
                link_pts = ik.link_positions(q)
                s_dec = shield.filter_cartesian(u_cand, ee, sens_obs, dt, robot_probe_points=link_pts[:-1])
                safe_d = s_dec.safe_delta_xyz
                if s_dec.intervention != "none":
                    shield_steps += 1
                if s_dec.retreat_active:
                    retreat_steps += 1

            target_ee = ee + safe_d
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            q_ik, _, _ = ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=home_q, posture_gain=float(rcfg["ik_posture_gain"]) * float(rcfg["stage_posture_scale"].get(stage, 1.0)),
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            if tier == "S0_no_shield":
                q_next = q_ik
            else:
                q_next, jtag, _, _ = shield.verify_joint_step(ik, q, q_ik, sens_obs, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
                if jtag != "none":
                    shield_steps += 1

            q = q_next
            ee = ik.fk(q)

            # Audit against TRUE physical human capsule (zero cheating!)
            true_clr = auditor.robot_human_clearance(ik, q, true_obs)
            min_true_clr = min(min_true_clr, true_clr)
            if true_clr <= 0.0:
                collided = True
            if true_clr < 0.08:
                severe_breach = True

        results.append({
            "seed": seed, "speed": spd, "tier": tier, "degraded_sensor": degraded_sensor,
            "collision": int(collided), "collision_free": int(not collided),
            "clearance_pass_8cm": int(not severe_breach),
            "success": int(success and (not collided)),
            "min_true_clearance_m": round(min_true_clr, 4),
            "shield_steps": shield_steps, "retreat_steps": retreat_steps,
        })
    return results


def build_svg(rep: dict[str, Any], out_svg: Path) -> None:
    W, H = 1020, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#0f172a} .ttl{font-size:13px;font-weight:700} .ax{font-size:9.5px;fill:#475569} .val{font-size:9px;font-weight:700}</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="510" y="24" text-anchor="middle" style="font-size:15px;font-weight:700">Exp 4H: Extreme Head-On Sudden Human Lunge Safety Envelope (0.25–1.00 m/s, N=25 Seeds/Point)</text>',
    ]
    series = [
        ("S0_no_shield", "S0: No Safety Shield (IK Only)", "#ef4444"),
        ("S1_static_stop_only", "S1: Static Hard-Stop Only (No Retreat)", "#f59e0b"),
        ("S2_predictive_retreat", "S2: IK + Predictive Active-Retreat Shield", "#0ea5e9"),
        ("S3_ours_rl_plus_shield", "S3: Ours (Residual PPO v2 + Predictive Shield)", "#1d4ed8"),
    ]
    for p_idx, (reg_key, reg_title) in enumerate([
        ("ideal_sensor", "(a) Ideal Safety Sensor (0 ms lag, 0 cm err)"),
        ("degraded_sensor_67ms_2.5cm", "(b) Degraded Safety Sensor (67 ms lag + 2.5 cm err)"),
    ]):
        x0 = 55 + p_idx * 490
        y0, pw, ph = 60, 425, 290
        svg.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" class="ttl">{reg_title}</text>')
        svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#94a3b8"/>')
        svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#94a3b8"/>')
        for ytick in (0, 25, 50, 75, 100):
            yy = y0 + ph - (ytick / 100.0) * ph * 0.92
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
            svg.append(f'<text x="{x0-6}" y="{yy+3:.1f}" text-anchor="end" class="ax">{ytick}%</text>')
        for s_idx, (tk, tlbl, col) in enumerate(series):
            pts = []
            for j, spd in enumerate(SPEED_LEVELS):
                val = rep[reg_key][tk][f"{spd:.2f}"]["collision_free_rate"] * 100.0
                px = x0 + 35 + j * ((pw - 70) / 3.0)
                py = y0 + ph - (val / 100.0) * ph * 0.92
                pts.append((px, py, val))
            d = " ".join(f"{'M' if j==0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py, _) in enumerate(pts))
            svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.6"/>')
            for px, py, val in pts:
                svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{col}"/>')
            if p_idx == 0:
                ly = y0 + ph - 78 + s_idx * 16
                svg.append(f'<line x1="{x0+14}" y1="{ly}" x2="{x0+32}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
                svg.append(f'<text x="{x0+38}" y="{ly+4}" class="ax">{tlbl}</text>')
        for j, spd in enumerate(SPEED_LEVELS):
            px = x0 + 35 + j * ((pw - 70) / 3.0)
            svg.append(f'<text x="{px:.1f}" y="{y0+ph+16}" text-anchor="middle" class="ax">{spd:.2f} m/s</text>')
        svg.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle" class="ax">Peak Sudden Human Lunge Speed (m/s) — Collision-Free Rate (%)</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [26000 + i for i in range(25)]
    tasks = [
        (sd, spd, tier, deg)
        for deg in (False, True)
        for tier in SAFETY_TIERS
        for spd in SPEED_LEVELS
        for sd in seeds
    ]
    t0 = time.perf_counter()
    print(f"[Exp 4H] Running {len(tasks)} extreme sudden-lunge safety boundary episodes on 12 workers...", flush=True)
    chunks = [tasks[i::12] for i in range(12)]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for part in ex.map(_worker, chunks):
            rows.extend(part)

    rep: dict[str, Any] = {"protocol": {"seeds": "26000..26024", "n_per_cell": 25, "total_episodes": len(rows), "elapsed_s": round(time.perf_counter() - t0, 2)}}
    for deg, rkey in [(False, "ideal_sensor"), (True, "degraded_sensor_67ms_2.5cm")]:
        rep[rkey] = {}
        print(f"\n=== {rkey} ===", flush=True)
        for tier in SAFETY_TIERS:
            rep[rkey][tier] = {}
            line_parts = []
            for spd in SPEED_LEVELS:
                sub = [r for r in rows if r["degraded_sensor"] == deg and r["tier"] == tier and abs(r["speed"] - spd) < 1e-6]
                cf = float(np.mean([r["collision_free"] for r in sub]))
                g8 = float(np.mean([r["clearance_pass_8cm"] for r in sub]))
                suc = float(np.mean([r["success"] for r in sub]))
                mclr = float(np.mean([r["min_true_clearance_m"] for r in sub]))
                wclr = float(min(r["min_true_clearance_m"] for r in sub))
                sh = float(np.mean([r["shield_steps"] for r in sub]))
                rep[rkey][tier][f"{spd:.2f}"] = {
                    "collision_free_rate": round(cf, 4),
                    "clearance_8cm_rate": round(g8, 4),
                    "task_success_rate": round(suc, 4),
                    "mean_min_clearance_m": round(mclr, 4),
                    "worst_clearance_m": round(wclr, 4),
                    "mean_shield_steps": round(sh, 1),
                }
                line_parts.append(f"{spd:.2f}m/s:CF={cf*100:5.1f}%(suc={suc*100:4.0f}%,min={mclr:+.3f})")
            print(f"  {tier:24s} | " + " | ".join(line_parts), flush=True)

    (OUT_DIR / "phase4h_safety_boundary_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    build_svg(rep, OUT_DIR / "phase4h_safety_boundary.svg")
    print(f"\n[DONE] Exp 4H completed in {rep['protocol']['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
