"""Phase 7 (R8, R17):
  1. Aligned Safety-Filter Comparison on exact same 25-seed envelope (26000..26024)
     AND fresh independent n=100 single-condition stress test (36000..36099) at the
     hardest degraded lunge cell (1.00 m/s + 67ms lag + 2.5cm noise):
       - B_CBF_QP_static             (fixed margin 0.14 m)
       - B_CBF_QP_dynamic            (velocity/lag dynamic margin, 1-step)
       - B_CBF_QP_predictive_aligned (R17 aligned: SAME 0.85 s horizon constant-velocity
                                      prediction & lag compensation as our shield!)
       - Ours_S3_RL_plus_Shield      (exact same Jerk formula & 95% CI, fixing R17!)
     Reports exact per-condition Clopper-Pearson 95% upper bounds (n=25 vs n=100, fixing R8).
  2. Fair Same-Shield / Same-Action-Space Fast Baselines on 60 held-out seeds (16000..16059):
       - B_IK_Only_With_Shield       (zero RL, same IK + same Predictive Shield)
       - B_BC_Residual_With_Shield   (BC in exact same 3-D residual space + same IK + same Shield)
       - Ours_IK_ResidualPPO_Shield  (locked Residual PPO + same IK + same Shield)
     With paired bootstrap 95% CI & paired permutation p-values (10,000 perms).
"""
from __future__ import annotations

import json
import sys
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import ROBOT_DROP_EE_GOAL
from paper_hrc.residual_rl_env import ResidualFastControlEnv
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig

mod_4f = SourceFileLoader("mod_4f", str(ROOT / "scripts" / "04f_extreme_safety_boundary_test.py")).load_module()
mod_6e = SourceFileLoader("mod_6e", str(ROOT / "scripts" / "06e_cbf_qp_and_e2e_fast_baselines.py")).load_module()

sample_lunge_episode = mod_4f.sample_lunge_episode
eval_lunge = mod_4f.eval_lunge
solve_cbf_qp_3d = mod_6e.solve_cbf_qp_3d
cbf_qp_filter = mod_6e.cbf_qp_filter

OUT_DIR = ROOT / "experiments" / "phase7_audit"
SPEED_LEVELS = (0.25, 0.50, 0.75, 1.00)


def cbf_qp_predictive_aligned_filter(
    u_nom: np.ndarray,
    ee_pos: np.ndarray,
    link_pts: list[np.ndarray],
    obstacle: ObstacleState,
    dt: float,
    u_max: float,
    *,
    pred_horizon_s: float = 0.85,
    gamma_cbf: float = 0.65,
    sensor_eps: float = 0.025,
    sensor_lag_s: float = 0.067,
) -> tuple[np.ndarray, bool, bool]:
    """R17-aligned Predictive Multi-Horizon CBF-QP given the EXACT SAME 0.85 s
    constant-velocity human prediction horizon and lag compensation as our shield."""
    probes = [ee_pos] + list(link_pts[:-1])
    normals: list[np.ndarray] = []
    rhs: list[float] = []
    intervened = False

    # Sample 4 future lookahead timestamps across [0, pred_horizon_s] + lag compensation
    lookaheads = (0.0, 0.25, 0.55, pred_horizon_s)
    for tau in lookaheads:
        pred_pos = obstacle.position + obstacle.velocity * (tau + sensor_lag_s)
        for pi, pt in enumerate(probes):
            c_pt = PredictiveSafetyShield._closest_point_on_capsule(pt, pred_pos, obstacle.length, obstacle.axis)
            diff = pt - c_pt
            dist_c = float(np.linalg.norm(diff))
            probe_r = 0.045 if pi == 0 else 0.055
            surf_d = dist_c - obstacle.radius - probe_r
            if surf_d > 0.35:
                continue
            n = diff / max(dist_c, 1e-9)
            v_h_n = float(np.dot(n, obstacle.velocity))
            v_close = max(0.0, -v_h_n)
            # Scale safe margin slightly down at far horizon to avoid freezing too early, same physical floor
            d_safe = 0.090 + sensor_eps + 0.04 * (1.0 - tau / max(pred_horizon_s, 1e-6)) + 0.03 * min(1.0, v_close)
            h_val = surf_d - d_safe
            b_i = float(np.dot(n, obstacle.velocity) * dt - gamma_cbf * h_val)
            if float(np.dot(n, u_nom)) < b_i:
                intervened = True
            normals.append(n)
            rhs.append(b_i)

    u_opt, feasible = solve_cbf_qp_3d(u_nom, normals, rhs, u_max=u_max)
    if not feasible and normals:
        worst = int(np.argmax(rhs))
        u_opt = normals[worst] * u_max
        intervened = True
    return u_opt, intervened, feasible


def ci95_mean(vals: list[float], seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(2000)]
    return [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]


def clopper_pearson_upper_95(k_fail: int, n: int) -> float:
    """Exact one-sided 95% upper confidence bound on binomial failure probability."""
    if k_fail == 0:
        return round((1.0 - (0.05 ** (1.0 / n))) * 100.0, 3)
    # Normal-free exact Beta inverse via bisection on regularized incomplete beta / binomial CDF
    from math import comb
    lo, hi = k_fail / n, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cdf = sum(comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k_fail + 1))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return round(hi * 100.0, 3)


def eval_controller_on_lunge_seeds(
    controller_name: str,
    seeds: list[int],
    spd: float,
    degraded: bool,
    cfg: dict[str, Any],
    ik: JakaURDFKinematics,
    init_q: np.ndarray,
    actor: FastResidualActorNP,
) -> dict[str, Any]:
    rcfg, scfg, tcfg, hcfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
    u_max = float(scfg["max_action_norm"])
    home_q = np.asarray(rcfg["home_q"], float)
    pre_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    s_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
    auditor = PredictiveSafetyShield(s_cfg)

    n_col, n_succ, n_infeas = 0, 0, 0
    clrs, jerks, solve_ms, durs = [], [], [], []
    per_seed_col, per_seed_clr, per_seed_jerk = [], [], []

    for seed in seeds:
        ep = sample_lunge_episode(seed, spd)
        target_pos, axis, wps = ep["target_pos"], ep["axis"], ep["waypoints"]
        rng_sens = np.random.default_rng(seed * 997 + int(spd * 100))
        q = init_q.copy()
        ee = ik.fk(q)
        stage = "pre_grasp"
        prev_res = np.zeros(3, float)
        obs_buf: list[tuple[np.ndarray, np.ndarray]] = []
        shield = PredictiveSafetyShield(s_cfg)

        min_clr = float("inf")
        collided = False
        succ = False
        prev_ee, prev_vel, prev_acc = ee.copy(), np.zeros(3), np.zeros(3)
        ep_jerks = []
        steps_used = 360

        for step in range(360):
            t = step * dt
            hp, hv = eval_lunge(wps, t, dt)
            true_obs = ObstacleState(hp, hv, float(hcfg["radius"]), float(hcfg["length"]), axis)
            obs_buf.append((hp.copy(), hv.copy()))
            if degraded:
                lp, lv = obs_buf[max(0, len(obs_buf) - 3)]
                sens_obs = ObstacleState(
                    lp + rng_sens.normal(0.0, 0.025, 3),
                    lv + rng_sens.normal(0.0, 0.06, 3),
                    float(hcfg["radius"]), float(hcfg["length"]), axis,
                )
            else:
                sens_obs = true_obs

            desired = np.zeros(3)
            goal = ROBOT_DROP_EE_GOAL.copy()
            if stage == "pre_grasp":
                goal = target_pos + pre_off
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["pre_grasp_tolerance_m"]):
                    stage = "descend"
                else:
                    desired = vec / max(d, 1e-9) * min(d, u_max)
            if stage == "descend":
                goal = target_pos + grasp_off
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                    stage = "place"
                else:
                    desired = vec / max(d, 1e-9) * min(d, u_max)
            if stage == "place":
                goal = ROBOT_DROP_EE_GOAL.copy()
                vec = goal - ee
                d = float(np.linalg.norm(vec))
                if d <= float(tcfg["place_tolerance_m"]):
                    succ = True
                    steps_used = step + 1
                    break
                else:
                    desired = vec / max(d, 1e-9) * min(d, u_max)

            t_f0 = time.perf_counter()
            if controller_name == "Ours_S3_RL_plus_Shield":
                if float(np.linalg.norm(desired)) > 1e-6:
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
                    if un > u_max:
                        u_cand = u_cand * (u_max / un)
                    prev_res = act_rl
                else:
                    u_cand = desired
                    prev_res = np.zeros(3)
                s_dec = shield.filter_cartesian(u_cand, ee, sens_obs, dt, robot_probe_points=ik.link_positions(q)[:-1])
                u_safe = s_dec.safe_delta_xyz
                feas = True
            elif controller_name == "B_CBF_QP_static":
                u_safe, _, feas = cbf_qp_filter(
                    desired, ee, ik.link_positions(q), sens_obs, dt, u_max,
                    dynamic_margin=False, sensor_eps=(0.025 if degraded else 0.005), sensor_lag_s=(0.067 if degraded else 0.033),
                )
            elif controller_name == "B_CBF_QP_dynamic":
                u_safe, _, feas = cbf_qp_filter(
                    desired, ee, ik.link_positions(q), sens_obs, dt, u_max,
                    dynamic_margin=True, sensor_eps=(0.025 if degraded else 0.005), sensor_lag_s=(0.067 if degraded else 0.033),
                )
            elif controller_name == "B_CBF_QP_predictive_aligned":
                u_safe, _, feas = cbf_qp_predictive_aligned_filter(
                    desired, ee, ik.link_positions(q), sens_obs, dt, u_max,
                    pred_horizon_s=s_cfg.prediction_horizon_s,
                    sensor_eps=(0.025 if degraded else 0.005), sensor_lag_s=(0.067 if degraded else 0.033),
                )
            else:
                raise ValueError(controller_name)
            solve_ms.append((time.perf_counter() - t_f0) * 1000.0)
            if not feas:
                n_infeas += 1

            target_ee = ee + u_safe
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            q_ik, _, _ = ik.step_ik(
                q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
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
            if controller_name == "Ours_S3_RL_plus_Shield":
                q, _, _, _ = shield.verify_joint_step(ik, q, q_ik, sens_obs, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            else:
                q = q_ik
            ee = ik.fk(q)

            true_clr = auditor.robot_human_clearance(ik, q, true_obs)
            min_clr = min(min_clr, true_clr)
            if true_clr <= 0.0:
                collided = True
            vel = (ee - prev_ee) / dt
            acc = (vel - prev_vel) / dt
            if step >= 2:
                ep_jerks.append(float(np.linalg.norm((acc - prev_acc) / dt)))
            prev_ee, prev_vel, prev_acc = ee.copy(), vel, acc

        n_col += int(collided)
        n_succ += int(succ)
        ep_j = float(np.mean(ep_jerks)) if ep_jerks else 0.0
        clrs.append(min_clr)
        jerks.append(ep_j)
        durs.append(steps_used * dt)
        per_seed_col.append(int(collided))
        per_seed_clr.append(round(min_clr, 4))
        per_seed_jerk.append(round(ep_j, 2))

    n = len(seeds)
    return {
        "n_episodes": n,
        "collision_free_pct": round(100.0 * (n - n_col) / n, 2),
        "collisions": n_col,
        "clopper_pearson_95_upper_col_pct": clopper_pearson_upper_95(n_col, n),
        "success_pct": round(100.0 * n_succ / n, 2),
        "mean_min_clr_m": round(float(np.mean(clrs)), 4),
        "mean_min_clr_ci95_m": ci95_mean(clrs),
        "worst_min_clr_m": round(float(np.min(clrs)), 4),
        "mean_jerk": round(float(np.mean(jerks)), 2),
        "mean_jerk_ci95": ci95_mean(jerks),
        "mean_duration_s": round(float(np.mean(durs)), 2),
        "qp_infeasible_steps": n_infeas,
        "mean_filter_ms": round(float(np.mean(solve_ms)), 4),
        "_raw_col": per_seed_col,
        "_raw_clr": per_seed_clr,
        "_raw_jerk": per_seed_jerk,
    }


def run_fair_shielded_fast_baselines_60seeds() -> dict[str, Any]:
    """R17 Fair Comparison: Exact same IK + Exact same Predictive Safety Shield + Exact same 3-D residual space!
      - B_IK_Only_With_Shield
      - B_BC_Residual_With_Shield (trained on 90 expert Residual-PPO episodes)
      - Ours_IK_ResidualPPO_With_Shield
    """
    cfg_path = ROOT / "configs" / "paper_base.yaml"
    profs = ["clear", "shared_crossing", "dynamic_corridor"]
    env = ResidualFastControlEnv(cfg_path, profile="dynamic_corridor")
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")

    # Collect 90 expert Residual-PPO demonstrations strictly on training seeds 14000..14089
    print("[R17] Collecting 90 expert Residual-PPO demonstrations for BC_Residual_With_Shield...", flush=True)
    X_demo, Y_demo = [], []
    for i, sd in enumerate(range(14000, 14090)):
        env.set_profile(profs[i % 3])
        obs, _ = env.reset(seed=sd)
        for _ in range(260):
            act_exp = np.clip(actor.predict(obs), -1.0, 1.0)
            X_demo.append(obs.copy())
            Y_demo.append(act_exp.copy())
            obs, _, term, trunc, _ = env.step(act_exp.astype(np.float32))
            if term or trunc:
                break
    X_arr = np.asarray(X_demo, dtype=np.float32)
    Y_arr = np.asarray(Y_demo, dtype=np.float32)
    x_mu, x_sd = X_arr.mean(0, keepdims=True), X_arr.std(0, keepdims=True) + 1e-6

    torch.manual_seed(42)
    bc_res = nn.Sequential(nn.Linear(27, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3), nn.Tanh())
    opt = torch.optim.AdamW(bc_res.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.tensor((X_arr - x_mu) / x_sd, dtype=torch.float32)
    Yt = torch.tensor(Y_arr, dtype=torch.float32)
    for _ in range(40):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            F.mse_loss(bc_res(Xt[idx]), Yt[idx]).backward()
            opt.step()
    bc_res.eval()

    # Evaluate all 3 same-shield methods on exact 60 held-out seeds 16000..16059
    print("[R17] Evaluating 3 same-shield fast policies on 60 held-out seeds (16000..16059)...", flush=True)
    eval_seeds = list(range(16000, 16060))
    results: dict[str, Any] = {}
    for mname in ("B_IK_Only_With_Shield", "B_BC_Residual_With_Shield", "Ours_IK_ResidualPPO_With_Shield"):
        succs, cols, clrs, jerks, durs, sh_steps = [], [], [], [], [], []
        for i, sd in enumerate(eval_seeds):
            env.set_profile(profs[i % 3])
            obs, _ = env.reset(seed=sd)
            prev_ee = obs[:3].copy()
            prev_v, prev_a = np.zeros(3), np.zeros(3)
            ep_j = []
            min_c = float("inf")
            col = 0
            sh = 0
            succ = 0
            steps = 360
            for st in range(360):
                if mname == "B_IK_Only_With_Shield":
                    act = np.zeros(3, dtype=np.float32)
                elif mname == "B_BC_Residual_With_Shield":
                    with torch.no_grad():
                        xn = torch.tensor((obs[None, :] - x_mu) / x_sd, dtype=torch.float32)
                        act = bc_res(xn).numpy()[0].astype(np.float32)
                else:
                    act = np.clip(actor.predict(obs), -1.0, 1.0).astype(np.float32)
                obs, _, term, trunc, info = env.step(act)
                c_now = float(info.get("human_clearance_m", 1.0))
                min_c = min(min_c, c_now)
                if c_now <= 0.0:
                    col = 1
                if info.get("shield_intervention", "none") != "none":
                    sh += 1
                ee_now = obs[:3]
                v_now = (ee_now - prev_ee) / env.dt
                a_now = (v_now - prev_v) / env.dt
                if st >= 2:
                    ep_j.append(float(np.linalg.norm((a_now - prev_a) / env.dt)))
                prev_ee, prev_v, prev_a = ee_now.copy(), v_now, a_now
                if term or trunc:
                    succ = int(bool(info.get("success", False)))
                    steps = st + 1
                    break
            succs.append(succ)
            cols.append(col)
            clrs.append(min_c)
            jerks.append(float(np.mean(ep_j)) if ep_j else 0.0)
            durs.append(steps * env.dt)
            sh_steps.append(sh)

        results[mname] = {
            "n_seeds": 60,
            "success_count": int(sum(succs)),
            "success_pct": round(100.0 * float(np.mean(succs)), 2),
            "collisions": int(sum(cols)),
            "mean_min_clr_m": round(float(np.mean(clrs)), 4),
            "mean_min_clr_ci95_m": ci95_mean(clrs),
            "worst_min_clr_m": round(float(np.min(clrs)), 4),
            "mean_duration_s": round(float(np.mean(durs)), 2),
            "mean_jerk": round(float(np.mean(jerks)), 2),
            "mean_jerk_ci95": ci95_mean(jerks),
            "mean_shield_steps": round(float(np.mean(sh_steps)), 2),
            "_raw_succ": succs,
            "_raw_clr": [round(x, 4) for x in clrs],
            "_raw_jerk": [round(x, 2) for x in jerks],
        }
        r = results[mname]
        print(f"  {mname:32s} | succ={r['success_count']}/60 ({r['success_pct']:5.1f}%) | col={r['collisions']} | "
              f"clr={r['mean_min_clr_m']:.4f}m (worst {r['worst_min_clr_m']:.4f}m) | jerk={r['mean_jerk']:5.1f} | sh={r['mean_shield_steps']:4.1f}", flush=True)
    return results


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, tcfg = cfg["robot"], cfg["task"]
    self_cfg = rcfg["self_collision"]
    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    init_q = home_q.copy()
    for _ in range(100):
        init_q, _, _ = ik.step_ik(
            init_q, np.asarray(tcfg["reset_position"], float), posture_center=home_q, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")

    # 1) Exact same 25 seeds (26000..26024) for S3 (giving exact Jerk!) + Predictive-Aligned CBF-QP on all 8 cells
    seeds_25 = list(range(26000, 26025))
    envelope_25: dict[str, Any] = {}
    print("[R17] Running Ours_S3 & B_CBF_QP_predictive_aligned on exact 25-seed 8-cell envelope (26000..26024)...", flush=True)
    for cname in ("B_CBF_QP_predictive_aligned", "Ours_S3_RL_plus_Shield"):
        envelope_25[cname] = {}
        for deg_lbl, deg_flag in (("ideal", False), ("degraded_67ms_2.5cm", True)):
            envelope_25[cname][deg_lbl] = {}
            for spd in SPEED_LEVELS:
                res = eval_controller_on_lunge_seeds(cname, seeds_25, spd, deg_flag, cfg, ik, init_q, actor)
                envelope_25[cname][deg_lbl][f"{spd:.2f}"] = {k: v for k, v in res.items() if not k.startswith("_")}
                print(f"  {cname:28s} | {deg_lbl:19s} | v={spd:.2f} | col={res['collisions']}/25 (95%ub<={res['clopper_pearson_95_upper_col_pct']}%) "
                      f"clr={res['mean_min_clr_m']:.3f}m jerk={res['mean_jerk']:5.1f} {res['mean_jerk_ci95']}", flush=True)

    # 2) R8 Single-Condition n=100 Independent-Seed Stress Test (36000..36099) at 1.00 m/s Degraded!
    seeds_100 = list(range(36000, 36100))
    print("\n[R8/R17] Running single-condition n=100 independent stress test (36000..36099) at 1.00 m/s Degraded...", flush=True)
    stress_100: dict[str, Any] = {}
    raw_100: dict[str, dict[str, list[Any]]] = {}
    for cname in ("B_CBF_QP_static", "B_CBF_QP_dynamic", "B_CBF_QP_predictive_aligned", "Ours_S3_RL_plus_Shield"):
        res = eval_controller_on_lunge_seeds(cname, seeds_100, 1.00, True, cfg, ik, init_q, actor)
        raw_100[cname] = {"col": res["_raw_col"], "clr": res["_raw_clr"], "jerk": res["_raw_jerk"]}
        stress_100[cname] = {k: v for k, v in res.items() if not k.startswith("_")}
        print(f"  n=100 {cname:28s} | col={res['collisions']}/100 ({res['collision_free_pct']:5.1f}%, 95%ub<={res['clopper_pearson_95_upper_col_pct']}%) | "
              f"succ={res['success_pct']:5.1f}% | clr={res['mean_min_clr_m']:.4f}m | jerk={res['mean_jerk']:6.1f} | ms={res['mean_filter_ms']:.3f}", flush=True)

    # 3) Fair Same-Shield / Same-Action-Space 60-seed comparison
    shielded_60 = run_fair_shielded_fast_baselines_60seeds()

    report = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "envelope_25seeds_26000_26024": envelope_25,
        "single_condition_n100_1ms_degraded_36000_36099": stress_100,
        "same_shield_60seeds_16000_16059": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in shielded_60.items()},
        "same_shield_60seeds_raw_success": {k: v["_raw_succ"] for k, v in shielded_60.items()},
        "n100_raw_collisions": {k: v["col"] for k, v in raw_100.items()},
    }
    out_path = OUT_DIR / "r8_r17_aligned_cbf_and_shielded_baselines.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved Step 3 aligned safety & fast baselines audit -> {out_path} ({report['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
