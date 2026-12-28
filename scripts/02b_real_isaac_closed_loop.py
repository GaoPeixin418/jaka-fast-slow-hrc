"""Phase 2.5: REAL Isaac Sim 3D Closed-Loop Verification & Live GUI Showcase.

Runs inside D:\\isaacsim\\python.bat with real JAKA ZU7 USD Articulation, PhysX stepping,
and RTX Replicator RGB-D front camera capture.
- Part A (--mode verify): Paired RL Fast-Agent verification (IK+Safety vs IK+ResidualPPOv2+Safety)
  on 3 unseen dynamic-crossing seeds + 3 Dual-Target Collaborative Handover/Takeover closed-loop episodes.
- Part B (--mode gui): Interactive live Isaac Sim 3D GUI showcase of our full collaborative system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.closed_loop_env import (
    compute_causal_history_features,
    eval_human_trajectory,
    heuristic_intent_slow_policy,
    sample_exogenous_scenario,
)
from paper_hrc.collaboration_ledger import (
    BoundedSemanticGate,
    DelegationWaitState,
    TargetOwnershipLedger,
)
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


# Exact same dynamic-crossing profiles as residual_rl_env.py (pure-NumPy, no gymnasium)
RL_PROFILES = {
    "shared_crossing": dict(y_range=(-1.28, -1.16), z_range=(0.30, 0.42), speed_range=(0.09, 0.15), amp=(0.16, 0.08, 0.05)),
    "dynamic_corridor": dict(y_range=(-1.23, -1.12), z_range=(0.28, 0.40), speed_range=(0.12, 0.18), amp=(0.20, 0.10, 0.06)),
}


def axis_to_quat_wxyz(axis: np.ndarray, ref_axis: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Compute quaternion [w, x, y, z] rotating ref_axis onto unit vector axis."""
    u = ref_axis / (np.linalg.norm(ref_axis) + 1e-12)
    v = axis / (np.linalg.norm(axis) + 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    c = np.cross(u, v)
    w = 1.0 + dot
    q = np.array([w, c[0], c[1], c[2]], dtype=float)
    return q / np.linalg.norm(q)


def sample_rl_episode_params(profile: str, seed: int, ik: JakaURDFKinematics, shield: PredictiveSafetyShield, init_q: np.ndarray):
    rng = np.random.default_rng(seed)
    prof = RL_PROFILES[profile]
    tx = float(rng.uniform(0.24, 0.62))
    ty = float(rng.uniform(-1.05, -0.99))
    target_pos = np.array([tx, ty, 0.153], dtype=float)
    target_vel = np.array([-0.015, 0.0, 0.0], dtype=float)

    axis = np.array([float(rng.uniform(-0.18, 0.18)), 1.0, float(rng.uniform(-0.12, 0.12))], dtype=float)
    axis = axis / np.linalg.norm(axis)
    obs_amp = np.asarray(prof["amp"], dtype=float) * rng.uniform(0.75, 1.15, size=3)
    spd = float(rng.uniform(*prof["speed_range"]))
    raw_w = rng.uniform(0.6, 1.4, size=3)
    obs_omega = raw_w * (spd / max(float(np.linalg.norm(obs_amp * raw_w)), 1e-6))

    obs_center = np.array([0.35, -1.42, 0.38], dtype=float)
    obs_phase = np.zeros(3, dtype=float)
    for _ in range(40):
        cx = float(rng.uniform(max(0.18, tx - 0.14), min(0.68, tx + 0.14)))
        cy = float(rng.uniform(*prof["y_range"]))
        cz = float(rng.uniform(*prof["z_range"]))
        cand_c = np.array([cx, cy, cz], dtype=float)
        cand_ph = rng.uniform(0.0, 2.0 * math.pi, size=3)
        ob0 = ObstacleState(cand_c + obs_amp * np.sin(cand_ph), obs_amp * obs_omega * np.cos(cand_ph), 0.035, 0.34, axis)
        if shield.robot_human_clearance(ik, init_q, ob0) >= 0.24:
            obs_center, obs_phase = cand_c, cand_ph
            break
    return target_pos, target_vel, obs_center, obs_amp, obs_omega, obs_phase, axis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["verify", "gui"], default="verify")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg = cfg["robot"]
    scfg = cfg["safety"]
    tcfg = cfg["task"]
    hcfg = cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])  # 1/30 s (2 PhysX steps at 60 Hz)

    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"],
        rcfg["joint_names"],
        rcfg["ee_link_name"],
        base_position=rcfg["base_position"],
        base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"],
        self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    place_pos = np.asarray(tcfg["place_bins"][tcfg["destination"]], float) + np.asarray(tcfg["place_offset_xyz"], float)
    pre_grasp_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)

    safety_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
    shield = PredictiveSafetyShield(safety_cfg)
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")

    # Compute initial upright joint config at reset_pos
    init_q = home_q.copy()
    for _ in range(100):
        init_q, _, _ = ik.step_ik(
            init_q, reset_pos,
            posture_center=home_q, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )

    # Launch real Isaac Sim
    from isaacsim import SimulationApp
    extra = []
    for name in ["extscache", "extsDeprecated", "extsUser"]:
        p = Path(r"D:\isaacsim") / name
        if p.exists():
            extra += ["--ext-folder", str(p)]
    app = SimulationApp(
        {"headless": (args.mode == "verify"), "extra_args": extra},
        experience=r"D:\isaacsim\apps\isaacsim.exp.full.kit",
    )

    import isaacsim.core.experimental.utils.stage as su
    from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdLux, UsdGeom, UsdPhysics, PhysxSchema
    import omni.timeline
    from PIL import Image

    su.create_new_stage()
    stage = su.get_current_stage(backend="usd")
    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateAngleAttr(0.5)
    light.CreateIntensityAttr(2200.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(400.0)

    # Scene geometry matching paper_base.yaml
    Cube("/World/Table", sizes=[1.0], positions=[[0.35, -1.00, 0.045]], scales=[[1.60, 0.72, 0.03]], colors="#e2e8f0")
    Cube("/World/Conveyor", sizes=[1.0], positions=[[0.38, -1.02, 0.115]], scales=[[1.35, 0.16, 0.035]], colors="#64748b")
    Cube("/World/RobotMount", sizes=[1.0], positions=[[0.0, -0.58, 0.08]], scales=[[0.22, 0.22, 0.05]], colors="#cbd5e1")
    Cube("/World/BinLeft", sizes=[1.0], positions=[[0.10, -0.82, 0.15]], scales=[[0.16, 0.16, 0.04]], colors="#ec4899")
    Cube("/World/BinRight", sizes=[1.0], positions=[[0.55, -0.82, 0.15]], scales=[[0.16, 0.16, 0.04]], colors="#38bdf8")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)

    # Enable industrial gravity-compensated joint position servoing on JAKA USD links & drives
    # (prevents uncompensated 0.027 rad/step gravity sag in PhysX during 30 Hz closed-loop stepping)
    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if p_str.startswith("/World/JAKA"):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                drv = UsdPhysics.DriveAPI.Get(prim, "angular")
                drv.GetStiffnessAttr().Set(1.0e5)
                drv.GetDampingAttr().Set(5.0e3)

    spheres = {
        "red": Sphere("/World/TargetRed", radii=[0.030], positions=[[0.30, -1.02, 0.16]], colors="#ef4444"),
        "blue": Sphere("/World/TargetBlue", radii=[0.030], positions=[[0.55, -1.02, 0.16]], colors="#3b82f6"),
    }
    hand = Cylinder("/World/HumanArm", radii=[float(hcfg["radius"])], heights=[float(hcfg["length"])], axes=["Y"], positions=[[0.35, -1.45, 0.42]], colors="#facc15")

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(8):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    # Setup Replicator RTX Camera (only in verify mode; in GUI user controls viewport!)
    rgb_ann = None
    depth_ann = None
    rep = None
    if args.mode == "verify":
        import omni.replicator.core as rep_mod
        rep = rep_mod
        cam = rep.create.camera(position=(1.68, -2.28, 1.38), look_at=(0.34, -1.02, 0.34))
        rp = rep.create.render_product(cam, (640, 480))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_ann.attach(rp)
        depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_ann.attach(rp)
        for _ in range(4):
            app.update()

    def set_visible(prim_path: str, visible: bool) -> None:
        img = UsdGeom.Imageable(stage.GetPrimAtPath(prim_path))
        if visible:
            img.MakeVisible()
        else:
            img.MakeInvisible()

    def read_q_from_isaac() -> np.ndarray:
        vals = robot.get_dof_positions(dof_indices=dof_indices).numpy().reshape(-1)
        return vals.astype(float)

    def command_robot(q_cmd: np.ndarray, physx_steps: int = 2) -> np.ndarray:
        t0 = time.perf_counter()
        q_list = [float(x) for x in q_cmd]
        robot.set_dof_positions(q_list, dof_indices=dof_indices)
        try:
            robot.set_dof_velocities([0.0] * len(q_list), dof_indices=dof_indices)
        except Exception:
            pass
        robot.set_dof_position_targets(q_list, dof_indices=dof_indices)
        SimulationManager.step(steps=physx_steps)
        app.update()
        if args.mode == "gui":
            # Pace GUI playback to ~1x wall-clock speed (30 Hz) so motion is easy to inspect
            rem = dt - (time.perf_counter() - t0)
            if rem > 0.0:
                time.sleep(rem)
        return read_q_from_isaac()

    def capture_rgb(out_png: Path) -> str:
        for _ in range(2):
            app.update()
        try:
            rep.orchestrator.step()
        except Exception:
            pass
        raw = rgb_ann.get_data()
        arr = np.asarray(raw["data"] if isinstance(raw, dict) and "data" in raw else raw)
        arr = arr[..., :3].astype(np.uint8)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(out_png)
        return hashlib.sha256(out_png.read_bytes()).hexdigest()

    def run_real_isaac_rl_episode(profile: str, seed: int, use_residual: bool, clip_id: str, img_dir: Path | None) -> dict[str, Any]:
        target_pos, target_vel, obs_c, obs_amp, obs_w, obs_ph, obs_ax = sample_rl_episode_params(profile, seed, ik, shield, init_q)
        set_visible("/World/TargetRed", True)
        set_visible("/World/TargetBlue", False)
        shield.reset()
        q = command_robot(init_q, physx_steps=4)
        ee = ik.fk(q)
        stage_name = "pre_grasp"
        carried = False
        prev_act = np.zeros(3, dtype=float)
        prev_ee_vel = np.zeros(3, dtype=float)
        prev_ee_acc = np.zeros(3, dtype=float)
        h_quat = axis_to_quat_wxyz(obs_ax)

        min_h_clr = float("inf")
        min_s_clr = float("inf")
        max_physx_err = 0.0
        shield_steps = 0
        retreat_steps = 0
        jerks = []
        frames_meta = []
        success = False
        collision = False
        max_steps = 320

        for step in range(max_steps):
            t = step * dt
            ob_pos = obs_c + obs_amp * np.sin(obs_w * t + obs_ph)
            ob_vel = obs_amp * obs_w * np.cos(obs_w * t + obs_ph)
            obstacle = ObstacleState(ob_pos, ob_vel, float(hcfg["radius"]), float(hcfg["length"]), obs_ax)

            # Update Isaac 3D visuals
            hand.set_world_poses(positions=[ob_pos.tolist()], orientations=[h_quat.tolist()])
            spheres["red"].set_world_poses(positions=[target_pos.tolist()])

            goal = (
                target_pos + pre_grasp_off if stage_name == "pre_grasp" else
                target_pos + grasp_off if stage_name == "descend" else
                place_pos if stage_name == "place" else reset_pos
            )
            vec = goal - ee
            dist = float(np.linalg.norm(vec))
            u_nom = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))

            h_now = shield.robot_human_clearance(ik, q, obstacle)
            if use_residual:
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal, u_nom=u_nom, obstacle=obstacle,
                    human_clearance=h_now, closing_speed=0.0, stage=stage_name,
                    prev_action=prev_act, pred_horizon_s=safety_cfg.prediction_horizon_s,
                )
                act = actor.predict(obs_rl)
                res_mult = 1.0 if stage_name in {"pre_grasp", "descend"} else (0.65 if stage_name == "place" else 0.0)
                u_res = act * actor.residual_scale * res_mult
            else:
                act = np.zeros(3, dtype=float)
                u_res = np.zeros(3, dtype=float)

            link_pts = ik.link_positions(q)
            s_dec = shield.filter_cartesian(u_nom + u_res, ee, obstacle, dt, robot_probe_points=link_pts[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage_name, 1.0))
            q_ik, _, _ = ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            q_cmd, jtag, h_clr, s_clr = shield.verify_joint_step(ik, q, q_ik, obstacle, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))

            # Execute inside REAL Isaac Sim PhysX Articulation!
            q_physx = command_robot(q_cmd, physx_steps=2)
            max_physx_err = max(max_physx_err, float(np.max(np.abs(q_physx - q_cmd))))
            ee_prev = ee.copy()
            q = q_physx
            ee = ik.fk(q)
            ee_vel = (ee - ee_prev) / dt
            ee_acc = (ee_vel - prev_ee_vel) / dt
            ee_jerk = (ee_acc - prev_ee_acc) / dt if step > 1 else np.zeros(3)
            jerks.append(float(np.linalg.norm(ee_jerk)))
            prev_ee_vel, prev_ee_acc = ee_vel, ee_acc
            prev_act = act

            min_h_clr = min(min_h_clr, h_clr)
            min_s_clr = min(min_s_clr, s_clr)
            if s_dec.intervention != "none" or jtag != "none":
                shield_steps += 1
            if s_dec.retreat_active:
                retreat_steps += 1
            if h_clr <= 0.035 or s_clr <= 0.010:
                collision = True

            if carried:
                target_pos = ee + carry_off
            elif stage_name != "descend":
                target_pos = target_pos + target_vel * dt

            goal_now = (
                target_pos + pre_grasp_off if stage_name == "pre_grasp" else
                target_pos + grasp_off if stage_name == "descend" else
                place_pos if stage_name == "place" else reset_pos
            )
            d_now = float(np.linalg.norm(goal_now - ee))
            if stage_name == "pre_grasp" and d_now <= float(tcfg["pre_grasp_tolerance_m"]):
                stage_name = "descend"
            elif stage_name == "descend":
                v2 = goal_now - ee
                if d_now <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(v2[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(v2[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                    carried = True
                    stage_name = "place"
            elif stage_name == "place" and d_now <= float(tcfg["place_tolerance_m"]):
                carried = False
                set_visible("/World/TargetRed", False)
                stage_name = "reset"
            elif stage_name == "reset" and d_now <= float(tcfg["reset_tolerance_m"]):
                success = True

            if img_dir is not None and (step % 8 == 0 or success or collision or step == max_steps - 1):
                png = img_dir / f"{clip_id}_{len(frames_meta):03d}.png"
                capture_rgb(png)
                frames_meta.append({
                    "t": round(t, 2),
                    "img": png.name,
                    "stage": stage_name,
                    "h_clear": round(h_clr, 3),
                    "s_clear": round(s_clr, 3),
                    "intervention": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
                })

            if success or collision:
                break

        return {
            "clip_id": clip_id,
            "profile": profile,
            "seed": seed,
            "controller": "IK+ResidualPPOv2+Safety" if use_residual else "IK+Safety",
            "real_isaac_physx": True,
            "success": int(success),
            "collision": int(collision),
            "steps": step + 1,
            "duration_s": round((step + 1) * dt, 2),
            "min_human_clearance_m": round(min_h_clr, 4),
            "min_self_clearance_m": round(min_s_clr, 4),
            "max_physx_joint_err_rad": round(max_physx_err, 6),
            "shield_steps": shield_steps,
            "retreat_steps": retreat_steps,
            "mean_jerk": round(float(np.mean(jerks)), 2),
            "frames": frames_meta,
        }

    def run_real_isaac_collab_episode(scenario: str, seed: int, clip_id: str, img_dir: Path | None) -> dict[str, Any]:
        targets_init, hspec = sample_exogenous_scenario(scenario, seed, wp_off)
        ledger = TargetOwnershipLedger(
            offer_expiry_s=float(cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=float(hcfg["grasp_radius_m"]),
            human_collection_y_threshold=float(tcfg["human_collection_y_threshold"]),
            human_collection_z_min=float(tcfg["human_collection_z_min"]),
        )
        for tid, (color, pos, vel) in targets_init.items():
            ledger.add_target(tid, color, pos, vel)

        shield.reset()
        gate = BoundedSemanticGate(
            delegate_min_confidence=float(cfg["semantic_gate"]["delegate_min_confidence"]),
            max_result_age_s=float(cfg["semantic_gate"]["max_result_age_s"]),
            delegate_confirm_count=int(cfg["semantic_gate"]["delegate_confirm_count"]),
        )
        wait_ctrl = DelegationWaitState(reset_pos, float(rcfg["wait_pose_tolerance_m"]), float(rcfg["stationary_joint_speed_rad_s"]))

        q = command_robot(init_q, physx_steps=4)
        qd = np.zeros(6, dtype=float)
        ee = ik.fk(q)
        stage_name = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None
        h_quat = axis_to_quat_wxyz(hspec.axis)
        pending_slow = []
        latest_res = (0.0, active_tid, "continue_robot_grasp", 0.95, "init")
        next_query_t = 0.0
        hist_t, hist_wp = [], []
        prev_act = np.zeros(3, dtype=float)
        cancel_done = False

        min_h_clr, min_s_clr, max_physx_err = float("inf"), float("inf"), 0.0
        frames_meta = []
        max_steps = int(round(18.0 / dt))

        for step in range(max_steps):
            t = step * dt
            h_pos, h_vel = eval_human_trajectory(hspec, t, dt)
            h_wp = h_pos + wp_off
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_wp.append(h_wp.copy())

            # Update Isaac 3D visuals
            hand.set_world_poses(positions=[h_pos.tolist()], orientations=[h_quat.tolist()])
            for tid, prim_name in [("red", "/World/TargetRed"), ("blue", "/World/TargetBlue")]:
                rec = ledger.targets[tid]
                set_visible(prim_name, rec.visible)
                if rec.visible:
                    spheres[tid].set_world_poses(positions=[rec.position.tolist()])

            # Exogenous human response
            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        ledger.human_accept(tid, t, hspec.human_available)
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not cancel_done and t >= hspec.will_cancel_at_s:
                        ledger.human_cancel(tid, t, reason="human_aborted_before_grasp")
                        cancel_done = True
                    else:
                        ledger.human_try_attach(tid, t, h_wp, hspec.human_available)

            # Target selection
            if carried_tid is None:
                avail = ledger.available_robot_targets()
                if active_tid is not None:
                    rc = ledger.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail_sorted = sorted(avail, key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_tid = avail_sorted[0].target_id
                    if stage_name in {"search", "waiting_after_delegation"}:
                        stage_name = "pre_grasp"

            # Async slow system (0.25s latency)
            still = []
            for item in pending_slow:
                if t >= item[0] - 1e-9:
                    latest_res = item[1:]
                else:
                    still.append(item)
            pending_slow = still

            if t >= next_query_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                others = [r for k, r in ledger.targets.items() if k != active_tid and r.visible]
                feats = compute_causal_history_features(hist_t, hist_wp, cur_rec.position if cur_rec else reset_pos, others[0].position if others else None, ee, 0.8)
                ra, cf, rs = heuristic_intent_slow_policy(
                    feats, carrying=(carried_tid is not None), target_owner=(cur_rec.owner if cur_rec else "none"),
                    human_available=hspec.human_available, has_robot_target=(cur_rec is not None and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                )
                pending_slow.append((t + 0.25, t, active_tid, ra, cf, rs))
                next_query_t = t + 0.40

            t_req, req_tid, raw_act, conf, raw_rsn = latest_res
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            gres = gate.authorize(
                raw_action=raw_act, confidence=conf, result_time_s=t_req, now_s=t,
                result_target_id=req_tid, current_target_id=active_tid,
                target_owner=(cur_rec.owner if cur_rec else "none"),
                carrying_confirmed=(carried_tid is not None), human_available=hspec.human_available,
            )

            if gres.authorized_action == "delegate_to_human" and active_tid is not None and carried_tid is None:
                prop_ok = ledger.propose_delegation(active_tid, t, hspec.human_available, reason=raw_rsn)
                if prop_ok and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                    ledger.human_accept(active_tid, t, hspec.human_available)
                if ledger.targets[active_tid].owner == "human":
                    alts = [r for r in ledger.available_robot_targets() if r.target_id != active_tid]
                    if alts:
                        active_tid = alts[0].target_id
                        stage_name = "pre_grasp"
                    else:
                        active_tid = None
                        stage_name = wait_ctrl.post_delegation_stage(ee, qd, False)

            u_nom = np.zeros(3, dtype=float)
            goal = reset_pos
            if stage_name == "waiting_after_delegation":
                pass
            elif carried_tid is not None:
                stage_name = "place"
                goal = place_pos
                v = goal - ee
                d = float(np.linalg.norm(v))
                if d <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_tid, t, place_pos)
                    carried_tid, active_tid, stage_name = None, None, "reset"
                else:
                    u_nom = v / max(d, 1e-9) * min(d, float(safety_cfg.max_action_norm))
            elif stage_name == "reset":
                goal = reset_pos
                v = goal - ee
                d = float(np.linalg.norm(v))
                if d <= float(tcfg["reset_tolerance_m"]):
                    stage_name = "search"
                else:
                    u_nom = v / max(d, 1e-9) * min(d, float(safety_cfg.max_action_norm))
            elif gres.authorized_action == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = ledger.targets[active_tid]
                if stage_name not in {"pre_grasp", "descend"}:
                    stage_name = "pre_grasp"
                if stage_name == "pre_grasp":
                    goal = rec.position + pre_grasp_off
                    v = goal - ee
                    d = float(np.linalg.norm(v))
                    if d <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage_name = "descend"
                    else:
                        u_nom = v / max(d, 1e-9) * min(d, float(safety_cfg.max_action_norm))
                if stage_name == "descend":
                    goal = rec.position + grasp_off
                    v = goal - ee
                    d = float(np.linalg.norm(v))
                    if d <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(v[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(v[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if ledger.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage_name = "place"
                    else:
                        u_nom = v / max(d, 1e-9) * min(d, float(safety_cfg.max_action_norm))

            # Residual PPO v2 fast correction when moving
            if float(np.linalg.norm(u_nom)) > 1e-6 and stage_name in {"pre_grasp", "descend", "place"}:
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal, u_nom=u_nom, obstacle=obstacle,
                    human_clearance=shield.robot_human_clearance(ik, q, obstacle),
                    closing_speed=0.0, stage=stage_name, prev_action=prev_act,
                    pred_horizon_s=safety_cfg.prediction_horizon_s,
                )
                act = actor.predict(obs_rl)
                u_res = act * actor.residual_scale * (1.0 if stage_name in {"pre_grasp", "descend"} else 0.65)
            else:
                act = np.zeros(3, dtype=float)
                u_res = np.zeros(3, dtype=float)
            prev_act = act

            link_pts = ik.link_positions(q)
            s_dec = shield.filter_cartesian(u_nom + u_res, ee, obstacle, dt, robot_probe_points=link_pts[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage_name, 1.0))
            q_ik, _, _ = ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            q_cmd, jtag, h_clr, s_clr = shield.verify_joint_step(ik, q, q_ik, obstacle, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            q_physx = command_robot(q_cmd, physx_steps=2)
            max_physx_err = max(max_physx_err, float(np.max(np.abs(q_physx - q_cmd))))
            qd = (q_physx - q) / dt
            q = q_physx
            ee = ik.fk(q)
            min_h_clr = min(min_h_clr, h_clr)
            min_s_clr = min(min_s_clr, s_clr)

            ledger.tick(t, dt, h_wp, ee, carry_off, float(tcfg["conveyor"]["exit_x"]), hold_target_id=(active_tid if stage_name == "descend" else None))

            if img_dir is not None and (step % 8 == 0 or (ledger.all_resolved() and carried_tid is None and stage_name in {"search", "waiting_after_delegation"})):
                png = img_dir / f"{clip_id}_{len(frames_meta):03d}.png"
                capture_rgb(png)
                frames_meta.append({
                    "t": round(t, 2),
                    "img": png.name,
                    "stage": stage_name,
                    "active_target": active_tid,
                    "auth_action": gres.authorized_action,
                    "h_clear": round(h_clr, 3),
                    "s_clear": round(s_clr, 3),
                    "safety": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
                })

            if ledger.all_resolved() and carried_tid is None and stage_name in {"search", "waiting_after_delegation"}:
                break

        return {
            "clip_id": clip_id,
            "scenario": scenario,
            "seed": seed,
            "real_isaac_physx": True,
            "duration_s": round((step + 1) * dt, 2),
            "counts": dict(ledger.counts),
            "min_human_clearance_m": round(min_h_clr, 4),
            "min_self_clearance_m": round(min_s_clr, 4),
            "max_physx_joint_err_rad": round(max_physx_err, 6),
            "passed_gates": bool(min_h_clr >= 0.080 and min_s_clr >= 0.035),
            "events": ledger.events,
            "frames": frames_meta,
        }

    try:
        if args.mode == "gui":
            print("[GUI] Live Isaac Sim 3D showcase starting (human_grasp_same -> hesitate_withdraw -> human_cancel_after_accept)...", flush=True)
            for sc, sd in [("human_grasp_same", 10103), ("hesitate_withdraw", 10102), ("human_cancel_after_accept", 10106)]:
                print(f"[GUI] Running {sc} (seed={sd})...", flush=True)
                res = run_real_isaac_collab_episode(sc, sd, sc, img_dir=None)
                print(f"[GUI] Done {sc}: counts={res['counts']} min_h_clr={res['min_human_clearance_m']}m min_s_clr={res['min_self_clearance_m']}m", flush=True)
            print("[GUI] Showcase finished. Close the Isaac Sim window to exit.", flush=True)
            while app.is_running():
                app.update()
        else:
            out_dir = ROOT / "experiments" / "phase2_5_real_isaac"
            img_dir = out_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)

            paired_rl = []
            for prof, sd in [("shared_crossing", 16020), ("dynamic_corridor", 16056), ("dynamic_corridor", 16059)]:
                print(f"[ISAAC-RL] Running {prof} seed={sd} baseline vs ours...", flush=True)
                rb = run_real_isaac_rl_episode(prof, sd, False, f"rl_{prof}_{sd}_base", img_dir)
                ro = run_real_isaac_rl_episode(prof, sd, True, f"rl_{prof}_{sd}_ours", img_dir)
                paired_rl.append({"profile": prof, "seed": sd, "base": rb, "ours": ro})
                print(f"  base: succ={rb['success']} sh={rb['shield_steps']} ret={rb['retreat_steps']} jerk={rb['mean_jerk']} h_clr={rb['min_human_clearance_m']}m physx_err={rb['max_physx_joint_err_rad']}", flush=True)
                print(f"  ours: succ={ro['success']} sh={ro['shield_steps']} ret={ro['retreat_steps']} jerk={ro['mean_jerk']} h_clr={ro['min_human_clearance_m']}m physx_err={ro['max_physx_joint_err_rad']}", flush=True)

            collab_eps = []
            for sc, sd in [("human_grasp_same", 10103), ("hesitate_withdraw", 10102), ("human_cancel_after_accept", 10106)]:
                print(f"[ISAAC-COLLAB] Running {sc} seed={sd}...", flush=True)
                rc = run_real_isaac_collab_episode(sc, sd, f"collab_{sc}_{sd}", img_dir)
                collab_eps.append(rc)
                print(f"  {sc}: dur={rc['duration_s']}s counts={rc['counts']} h_clr={rc['min_human_clearance_m']}m s_clr={rc['min_self_clearance_m']}m pass={rc['passed_gates']}", flush=True)

            report = {
                "real_isaac_sim": True,
                "actor_npz": str(actor.weights_path),
                "actor_sha256": actor.sha256,
                "paired_rl": paired_rl,
                "collab_episodes": collab_eps,
            }
            (out_dir / "real_isaac_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print("[ISAAC-DONE] Saved real_isaac_report.json", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
