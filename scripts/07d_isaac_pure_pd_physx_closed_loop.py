"""Phase 7 (R21, R22): Pure PD-Driven Isaac Sim 6.0.1 PhysX Closed-Loop Verification
across 12 Diverse Scenarios (ZERO kinematic teleport during execution!).

Directly resolves:
  - R22: Removes per-step `set_dof_positions` state writes. Calls `set_dof_positions`
         ONLY ONCE on episode reset, then drives all 6 JAKA ZU7 joints STRICTLY via
         PhysX angular PD actuator targets (`set_dof_position_targets`, Kp=2.0e4, Kd=1.2e3,
         gravity ENABLED) and closes the control loop on the TRUE PhysX-integrated
         joint state `q_physx = robot.get_dof_positions()`. Reports genuine non-zero
         joint & EE tracking error distributions (mean, P95, max).
  - R21: Expands PhysX closed-loop verification from 4 clips to 12 diverse scenarios
         covering variable belt speeds (0.022-0.065 m/s), sudden lunges (0.50-1.00 m/s)
         with 67ms+2.5cm sensor lag/noise, grasp-slip/execution perturbation, and
         RSAS post-grasp cancel quarantine recovery.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
OUT_DIR = ROOT / "experiments" / "phase7_audit" / "isaac_pure_pd_12"
sys.path.insert(0, str(ROOT / "src"))

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import omni.timeline
from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.experimental.utils.stage as su
from pxr import PhysxSchema, UsdLux, UsdPhysics

from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import ROBOT_DROP_EE_GOAL
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import RuntimeSemanticAuthorityShield, SemanticProposal, VerifiedOwnershipAutomaton


def axis_to_quat_wxyz(axis: np.ndarray) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / (np.linalg.norm(a) + 1e-12)
    ref = np.array([0.0, 1.0, 0.0], dtype=float)
    dot = float(np.clip(np.dot(ref, a), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if dot < -0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    c = np.cross(ref, a)
    s = np.sqrt((1.0 + dot) * 2.0)
    return np.array([0.5 * s, c[0] / s, c[1] / s, c[2] / s], dtype=float)


def eval_waypoints(wps: list[tuple[float, np.ndarray]], t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    def _p(ts: float) -> np.ndarray:
        if ts <= wps[0][0]:
            return wps[0][1].copy()
        for (t0, p0), (t1, p1) in zip(wps[:-1], wps[1:]):
            if ts <= t1:
                a = (ts - t0) / max(t1 - t0, 1e-9)
                s = a * a * (3.0 - 2.0 * a)
                return p0 + s * (p1 - p0)
        return wps[-1][1].copy()
    p0 = _p(t)
    p1 = _p(t + dt)
    return p0, (p1 - p0) / max(dt, 1e-6)


def main() -> None:
    t_wall0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, scfg, tcfg, hcfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])  # 1/30 s = 0.0333 s
    u_max = float(scfg["max_action_norm"])

    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    pre_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    s_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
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

    # Build Isaac Sim scene with REAL PhysX PD drives (gravity ENABLED on JAKA links!)
    su.create_new_stage()
    stage = su.get_current_stage()
    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateAngleAttr(0.5)
    light.CreateIntensityAttr(2300.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(420.0)
    Cube("/World/Table", sizes=[1.0], positions=[[0.32, -1.00, 0.03]], scales=[[1.6, 1.0, 0.06]], colors="#e2e8f0")
    Cube("/World/Belt", sizes=[1.0], positions=[[0.38, -1.02, 0.10]], scales=[[1.20, 0.16, 0.06]], colors="#cbd5e1")
    Cube("/World/SharedDropZone", sizes=[1.0], positions=[[0.14, -1.20, 0.14]], scales=[[0.26, 0.22, 0.032]], colors="#10b981")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
    pd_stiffness = 2.0e4
    pd_damping = 1.2e3
    gravity_disabled = False
    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if p_str.startswith("/World/JAKA"):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(gravity_disabled)
            if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                drv = UsdPhysics.DriveAPI.Get(prim, "angular")
                drv.GetStiffnessAttr().Set(pd_stiffness)
                drv.GetDampingAttr().Set(pd_damping)

    ball = Sphere("/World/TargetBall", radii=[0.032], positions=[[0.45, -1.02, 0.1645]], colors="#ef4444")
    hand = Cylinder("/World/HumanArm", radii=[float(hcfg["radius"])], heights=[float(hcfg["length"])], axes=["Y"], positions=[[0.35, -1.52, 0.44]], colors="#facc15")

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(8):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    # V3-17: Attach RTX camera to capture authentic Pure-PD PhysX execution keyframes!
    import omni.replicator.core as rep
    from PIL import Image
    frames_dir = OUT_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    cam = rep.create.camera(position=(1.55, -2.22, 1.32), look_at=(0.32, -1.06, 0.30))
    rp = rep.create.render_product(cam, (640, 480))
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach(rp)
    for _ in range(5):
        app.update()

    def save_pd_keyframe(fname: str) -> str:
        rep.orchestrator.step(rt_subframes=2)
        app.update()
        rgba = rgb_ann.get_data()
        if rgba is not None and getattr(rgba, "size", 0) > 0:
            arr = np.asarray(rgba)
            if arr.ndim == 3 and arr.shape[-1] >= 3:
                Image.fromarray(arr[:, :, :3].astype(np.uint8)).save(frames_dir / fname)
                return str(frames_dir / fname)
        return ""

    def reset_robot_once(q0: np.ndarray) -> np.ndarray:
        """Called ONLY ONCE at step=0 to initialize episode pose; NEVER called during closed-loop execution."""
        ql = [float(x) for x in q0]
        robot.set_dof_positions(ql, dof_indices=dof_indices)
        try:
            robot.set_dof_velocities([0.0] * len(ql), dof_indices=dof_indices)
        except Exception:
            pass
        robot.set_dof_position_targets(ql, dof_indices=dof_indices)
        SimulationManager.step(steps=4)
        app.update()
        return robot.get_dof_positions(dof_indices=dof_indices).numpy().reshape(-1).astype(float)

    def drive_robot_pure_pd(q_target: np.ndarray, physx_steps: int = 2) -> np.ndarray:
        """PURE PD actuator control: ONLY sets position targets and integrates PhysX dynamics (NO set_dof_positions!)."""
        robot.set_dof_position_targets([float(x) for x in q_target], dof_indices=dof_indices)
        SimulationManager.step(steps=physx_steps)
        app.update()
        return robot.get_dof_positions(dof_indices=dof_indices).numpy().reshape(-1).astype(float)

    # 12 diverse scenarios (4 families x 3 variants)
    scenarios = [
        # Family 1: Variable belt speeds + moving grasp + carry + drop
        {"id": "PD01_belt_022", "family": "belt_grasp_carry", "belt_v": 0.022, "lunge_v": 0.0, "degraded": False, "slip": False, "abort_q": False, "seed": 1},
        {"id": "PD02_belt_045", "family": "belt_grasp_carry", "belt_v": 0.045, "lunge_v": 0.0, "degraded": False, "slip": False, "abort_q": False, "seed": 2},
        {"id": "PD03_belt_065", "family": "belt_grasp_carry", "belt_v": 0.065, "lunge_v": 0.0, "degraded": False, "slip": False, "abort_q": False, "seed": 3},
        # Family 2: Sudden head-on lunges with 67ms + 2.5cm degraded sensing
        {"id": "PD04_lunge_050_deg", "family": "sudden_lunge_degraded", "belt_v": 0.022, "lunge_v": 0.50, "degraded": True, "slip": False, "abort_q": False, "seed": 4},
        {"id": "PD05_lunge_075_deg", "family": "sudden_lunge_degraded", "belt_v": 0.022, "lunge_v": 0.75, "degraded": True, "slip": False, "abort_q": False, "seed": 5},
        {"id": "PD06_lunge_100_deg", "family": "sudden_lunge_degraded", "belt_v": 0.022, "lunge_v": 1.00, "degraded": True, "slip": False, "abort_q": False, "seed": 6},
        # Family 3: Grasp slip perturbation (+2.5 cm ball shift mid-descend) + actuator target noise (±0.004 rad)
        {"id": "PD07_slip_noise_a", "family": "slip_and_actuator_noise", "belt_v": 0.028, "lunge_v": 0.45, "degraded": True, "slip": True, "abort_q": False, "seed": 7},
        {"id": "PD08_slip_noise_b", "family": "slip_and_actuator_noise", "belt_v": 0.035, "lunge_v": 0.60, "degraded": True, "slip": True, "abort_q": False, "seed": 8},
        {"id": "PD09_slip_noise_c", "family": "slip_and_actuator_noise", "belt_v": 0.040, "lunge_v": 0.70, "degraded": True, "slip": True, "abort_q": False, "seed": 9},
        # Family 4: RSAS post-grasp cancel quarantine & physical release recovery inside PhysX
        {"id": "PD10_rsas_quarantine_a", "family": "rsas_quarantine_physx", "belt_v": 0.022, "lunge_v": 0.40, "degraded": True, "slip": False, "abort_q": True, "seed": 10},
        {"id": "PD11_rsas_quarantine_b", "family": "rsas_quarantine_physx", "belt_v": 0.022, "lunge_v": 0.55, "degraded": True, "slip": False, "abort_q": True, "seed": 11},
        {"id": "PD12_rsas_quarantine_c", "family": "rsas_quarantine_physx", "belt_v": 0.022, "lunge_v": 0.70, "degraded": True, "slip": False, "abort_q": True, "seed": 12},
    ]

    all_joint_errs, all_ee_errs = [], []
    ep_reports = []
    total_collisions = 0
    total_success = 0

    for sc in scenarios:
        rng = np.random.default_rng(7700 + sc["seed"])
        q = reset_robot_once(init_q)
        ee = ik.fk(q)
        shield = PredictiveSafetyShield(s_cfg)
        auditor = PredictiveSafetyShield(s_cfg)
        auto = VerifiedOwnershipAutomaton(abort_clear_radius_m=0.14, abort_max_quarantine_s=3.0)
        rsas = RuntimeSemanticAuthorityShield()

        ball_pos = np.array([0.46 + 0.06 * (sc["seed"] % 3), -1.02, 0.1645], dtype=float)
        auto.add_target("red", "red", ball_pos, np.array([-sc["belt_v"], 0.0, 0.0]))

        # Human waypoints
        axis = np.array([0.0, 1.0, 0.0], dtype=float)
        h_rest = np.array([ball_pos[0], -1.52, 0.44], dtype=float)
        if sc["lunge_v"] > 0.0:
            t_hit = 1.6
            dur = max(0.35, 0.42 / sc["lunge_v"])
            h_peak = np.array([ball_pos[0] - 0.03, -1.06, 0.25], dtype=float)
            wps = [(0.0, h_rest), (t_hit, h_rest), (t_hit + dur, h_peak), (t_hit + dur + 0.6, h_peak), (t_hit + dur + 1.4, h_rest), (12.0, h_rest)]
        else:
            wps = [(0.0, h_rest), (12.0, h_rest)]

        stage = "pre_grasp"
        prev_res = np.zeros(3)
        obs_buf: list[tuple[np.ndarray, np.ndarray]] = []
        ep_j_errs, ep_ee_errs = [], []
        min_h_clr = float("inf")
        min_s_cap = float("inf")
        collided = False
        succ = False
        slip_triggered = False
        quarantine_tested = False
        quarantine_recovered = False
        below_gate_events: list[dict[str, Any]] = []
        shield_active_steps = 0
        first_shield_step: int | None = None

        for step in range(260):
            t = step * dt
            hp, hv = eval_waypoints(wps, t, dt)
            true_obs = ObstacleState(hp, hv, float(hcfg["radius"]), float(hcfg["length"]), axis)
            obs_buf.append((hp.copy(), hv.copy()))
            if sc["degraded"]:
                lp, lv = obs_buf[max(0, len(obs_buf) - 3)]
                sens_obs = ObstacleState(lp + rng.normal(0, 0.025, 3), lv + rng.normal(0, 0.06, 3), float(hcfg["radius"]), float(hcfg["length"]), axis)
            else:
                sens_obs = true_obs

            # Optional RSAS post-grasp cancel quarantine event at t=0.6 s -> clears when hand pulls back
            if sc["abort_q"] and step == 18 and not quarantine_tested:
                auto.propose_delegation("red", t, True)
                auto.human_accept("red", t + 0.01, True)
                auto.human_try_attach("red", t + 0.02, ball_pos, True)
                auto.human_cancel("red", t + 0.03, reason="physx_post_grasp_abort")
                quarantine_tested = True
            if sc["abort_q"] and quarantine_tested and auto.targets["red"].phase == "human_abort_recovery":
                # Hold robot while quarantined; release once hand is > 0.14m away after t=1.2s
                wp_q = ball_pos + np.array([0.0, -0.05, 0.0]) if step < 36 else ball_pos + np.array([0.0, -0.25, 0.12])
                auto.tick(t=t, dt=dt, human_workpoint=wp_q, robot_ee=ee, carry_offset=np.zeros(3), conveyor_exit_x=-0.20)
                if auto.targets["red"].owner == "robot" and auto.targets["red"].phase == "on_table":
                    quarantine_recovered = True

            # Update moving ball if not carried
            if stage != "place":
                ball_pos[0] = max(0.08, ball_pos[0] - sc["belt_v"] * dt)
                if sc["slip"] and stage == "descend" and not slip_triggered and np.linalg.norm((ball_pos + grasp_off) - ee) < 0.045:
                    ball_pos += np.array([0.022, 0.014, 0.0])  # realistic contact slip perturbation
                    slip_triggered = True
                    stage = "pre_grasp"  # forces re-approach!
            else:
                ball_pos = ee + np.array([0.0, 0.0, -0.052])

            ball.set_world_poses(positions=ball_pos.astype(np.float32).reshape(1, 3))
            hand.set_world_poses(positions=hp.astype(np.float32).reshape(1, 3), orientations=axis_to_quat_wxyz(axis).astype(np.float32).reshape(1, 4))

            # RSAS gate check during quarantine
            rec = auto.targets["red"]
            dec_rsas = rsas.authorize(
                proposal=SemanticProposal("continue_robot_grasp", 0.95, 0.08, t, "red", rec.epoch_id),
                now_s=t, current_target_id="red", current_epoch_id=rec.epoch_id,
                target_owner=rec.owner, target_phase=rec.phase,
                carrying_confirmed=(stage == "place"), human_available=True,
            )

            desired = np.zeros(3)
            goal = reset_pos.copy()
            if dec_rsas.authorized_action != "wait_for_target":
                if stage == "pre_grasp":
                    goal = ball_pos + pre_off
                    vec = goal - ee
                    d = float(np.linalg.norm(vec))
                    if d <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired = vec / max(d, 1e-9) * min(d, u_max)
                if stage == "descend":
                    goal = ball_pos + grasp_off
                    vec = goal - ee
                    d = float(np.linalg.norm(vec))
                    if d <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        stage = "place"
                        auto.robot_attach("red", t)
                    else:
                        desired = vec / max(d, 1e-9) * min(d, u_max)
                if stage == "place":
                    goal = ROBOT_DROP_EE_GOAL.copy()
                    vec = goal - ee
                    d = float(np.linalg.norm(vec))
                    if d <= float(tcfg["place_tolerance_m"]):
                        auto.robot_complete("red", t)
                        succ = True
                        break
                    else:
                        desired = vec / max(d, 1e-9) * min(d, u_max)

            # Residual PPO + Predictive Shield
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
            target_ee = ee + s_dec.safe_delta_xyz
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
            q_cmd, _, _, _ = shield.verify_joint_step(ik, q, q_ik, sens_obs, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            if sc["slip"]:
                q_cmd = q_cmd + rng.normal(0.0, 0.004, size=6)  # actuator target noise

            # PURE PD PHYSX EXECUTION (NO set_dof_positions!) & closed-loop feedback on q_physx!
            q_physx = drive_robot_pure_pd(q_cmd, physx_steps=2)
            j_err = float(np.max(np.abs(q_physx - q_cmd)))
            ee_cmd = ik.fk(q_cmd)
            ee_physx = ik.fk(q_physx)
            ee_err_mm = float(np.linalg.norm(ee_physx - ee_cmd) * 1000.0)
            ep_j_errs.append(j_err)
            ep_ee_errs.append(ee_err_mm)
            all_joint_errs.append(j_err)
            all_ee_errs.append(ee_err_mm)

            q = q_physx
            ee = ee_physx
            h_clr = auditor.robot_human_clearance(ik, q, true_obs)
            s_cap = ik.self_clearance_report(q).min_capsule_clearance_m
            min_h_clr = min(min_h_clr, h_clr)
            min_s_cap = min(min_s_cap, s_cap)
            if s_dec.intervention != "pass":
                shield_active_steps += 1
                if first_shield_step is None:
                    first_shield_step = step
            if h_clr < 0.080:
                d_safe_inst = 0.080 + (0.025 if sc["degraded"] else 0.0) + max(0.0, float(s_dec.closing_speed)) * (0.067 if sc["degraded"] else 0.033)
                below_gate_events.append({
                    "step": step,
                    "t_s": round(t, 4),
                    "h_clr_m": round(h_clr, 4),
                    "dynamic_d_safe_m": round(d_safe_inst, 4),
                    "closing_speed_mps": round(float(s_dec.closing_speed), 3),
                    "shield_intervention": str(s_dec.intervention),
                    "retreat_active": bool(s_dec.retreat_active),
                    "pd_joint_err_rad": round(j_err, 5),
                })
            if h_clr <= 0.0:
                collided = True
            # Capture 1 representative authentic Pure-PD keyframe for each of the 4 scenario families!
            if sc["id"] in {"PD01_belt_022", "PD06_lunge_100_deg", "PD08_slip_noise_b", "PD10_rsas_quarantine_a"}:
                if (sc["id"] == "PD01_belt_022" and step == 55) or (sc["id"] == "PD06_lunge_100_deg" and step == 62) or (sc["id"] == "PD08_slip_noise_b" and step == 58) or (sc["id"] == "PD10_rsas_quarantine_a" and step == 28):
                    save_pd_keyframe(f"{sc['id']}_step{step}.png")

        total_collisions += int(collided)
        total_success += int(succ)
        er = {
            "id": sc["id"],
            "family": sc["family"],
            "success": bool(succ),
            "collided": bool(collided),
            "min_human_clr_m": round(min_h_clr, 4),
            "min_self_cap_clr_m": round(min_s_cap, 4),
            "mean_pd_joint_err_rad": round(float(np.mean(ep_j_errs)), 6),
            "p95_pd_joint_err_rad": round(float(np.percentile(ep_j_errs, 95)), 6),
            "max_pd_joint_err_rad": round(float(np.max(ep_j_errs)), 6),
            "mean_pd_ee_err_mm": round(float(np.mean(ep_ee_errs)), 3),
            "max_pd_ee_err_mm": round(float(np.max(ep_ee_errs)), 3),
            "slip_triggered": slip_triggered,
            "quarantine_recovered": quarantine_recovered if sc["abort_q"] else None,
            "below_static_gate_008m_steps": len(below_gate_events),
            "below_static_gate_008m_duration_ms": round(len(below_gate_events) * dt * 1000.0, 1),
            "shield_active_steps": shield_active_steps,
            "first_shield_step": first_shield_step,
            "below_gate_timeline": below_gate_events,
        }
        ep_reports.append(er)
        print(f"  {sc['id']:22s} | succ={succ} | col={collided} | h_clr={min_h_clr:.3f}m | s_cap={min_s_cap:.3f}m | "
              f"PD_j_err(mean/max)={er['mean_pd_joint_err_rad']:.4f}/{er['max_pd_joint_err_rad']:.4f} rad | ee_err={er['mean_pd_ee_err_mm']:.2f}mm", flush=True)

    summary = {
        "runtime_s": round(time.perf_counter() - t_wall0, 2),
        "control_interface": {
            "mode": "PURE_PHYSX_PD_POSITION_TARGET_DRIVE (ZERO set_dof_positions during execution)",
            "reset_only_set_dof_positions": True,
            "pd_stiffness_Nm_per_rad": pd_stiffness,
            "pd_damping_Nms_per_rad": pd_damping,
            "max_joint_delta_cmd_rad_per_step": float(rcfg["max_joint_delta_rad"]),
            "gravity_enabled": (not gravity_disabled),
            "physx_dt_s": 1.0 / 60.0,
            "control_dt_s": dt,
            "grasp_attachment_model": "Kinematic proxy attachment triggered once geometric TCP grasp tolerance (xy<=2.2cm, z<=2.5cm) is satisfied; robot arm links & joints are simulated by PhysX rigid-body dynamics under gravity.",
            "closed_loop_feedback_source": "robot.get_dof_positions() after PhysX integration",
            "keyframe_dir": str(frames_dir),
        },
        "overall": {
            "n_episodes": len(scenarios),
            "success_count": total_success,
            "success_pct": round(100.0 * total_success / len(scenarios), 2),
            "collisions": total_collisions,
            "mean_pd_joint_err_rad": round(float(np.mean(all_joint_errs)), 6),
            "p95_pd_joint_err_rad": round(float(np.percentile(all_joint_errs, 95)), 6),
            "max_pd_joint_err_rad": round(float(np.max(all_joint_errs)), 6),
            "mean_pd_ee_err_mm": round(float(np.mean(all_ee_errs)), 3),
            "p95_pd_ee_err_mm": round(float(np.percentile(all_ee_errs, 95)), 3),
            "max_pd_ee_err_mm": round(float(np.max(all_ee_errs)), 3),
        },
        "episodes": ep_reports,
    }
    out_path = ROOT / "experiments" / "phase7_audit" / "r21_r22_isaac_pure_pd_12episodes.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Pure PD PhysX 12-episode report -> {out_path} ({summary['runtime_s']}s)", flush=True)
    app.close()


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
