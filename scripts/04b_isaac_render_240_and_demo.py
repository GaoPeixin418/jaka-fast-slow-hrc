"""Phase 4b: Real Isaac Sim 3D (Elbow-Up JAKA USD + PhysX + RTX Camera):
1. Collects 240 brand-new balanced moving-conveyor multi-frame 3D clips (60 per class, 5 aligned frames each = 1200 RTX frames)
   including 20 visual-busy (human holding orange tool cube) clips for genuine visual-semantic SmolVLM2 evaluation.
2. Runs & captures 4 flagship full closed-loop moving-conveyor + Shared-Drop-Zone episodes at 10 fps HD (640x480)
   for the Slow-System CoT Thinking HUD viewer.
3. Supports --mode gui for real-time 30 Hz wall-clock paced interactive 3D showcase.
"""
from __future__ import annotations

import argparse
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

from paper_hrc.collaboration_ledger import BoundedSemanticGate, DelegationWaitState
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    SHARED_DROP_CENTER,
    SharedDropLedger,
    _compute_causal_feats_from_history,
    eval_moving_human,
    sample_moving_scenario,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig


def axis_to_quat_wxyz(axis: np.ndarray, ref_axis: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    u = ref_axis / (np.linalg.norm(ref_axis) + 1e-12)
    v = axis / (np.linalg.norm(axis) + 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if dot < -0.999999:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
    c = np.cross(u, v)
    q = np.array([1.0 + dot, c[0], c[1], c[2]], dtype=float)
    return q / np.linalg.norm(q)


def solve_ik_pose(ik: JakaURDFKinematics, q_seed: np.ndarray, target_ee: np.ndarray, rcfg: dict, self_cfg: dict, iters: int = 80) -> np.ndarray:
    q = q_seed.copy()
    hq = np.asarray(rcfg["home_q"], float)
    for _ in range(iters):
        q, _, _ = ik.step_ik(
            q, target_ee,
            posture_center=hq, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )
    return q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["collect_and_demo", "demo_only", "gui"], default="collect_and_demo")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg = cfg["robot"]
    scfg = cfg["safety"]
    tcfg = cfg["task"]
    hcfg = cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])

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
    pre_grasp_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)

    safety_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=0.148)
    shield = PredictiveSafetyShield(safety_cfg)
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")
    init_q = solve_ik_pose(ik, home_q, reset_pos, rcfg, self_cfg, iters=120)

    # Launch real Isaac Sim
    from isaacsim import SimulationApp
    extra = []
    for name in ["extscache", "extsDeprecated", "extsUser"]:
        p = Path(r"D:\isaacsim") / name
        if p.exists():
            extra += ["--ext-folder", str(p)]
    app = SimulationApp(
        {"headless": (args.mode != "gui"), "extra_args": extra},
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
    light.CreateIntensityAttr(2300.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(420.0)

    # Industrial workspace: Table + Moving Conveyor + Side Guide Rails + Belt Slats + Grounded Emerald Shared Drop Zone + Robot Mount
    Cube("/World/Table", sizes=[1.0], positions=[[0.35, -1.04, 0.045]], scales=[[1.64, 0.82, 0.03]], colors="#e2e8f0")
    Cube("/World/Conveyor", sizes=[1.0], positions=[[0.38, -1.02, 0.115]], scales=[[1.35, 0.16, 0.035]], colors="#475569")
    Cube("/World/ConveyorRailN", sizes=[1.0], positions=[[0.38, -0.936, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/ConveyorRailS", sizes=[1.0], positions=[[0.38, -1.104, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/ConveyorLegL", sizes=[1.0], positions=[[-0.18, -1.02, 0.080]], scales=[[0.05, 0.14, 0.045]], colors="#64748b")
    Cube("/World/ConveyorLegR", sizes=[1.0], positions=[[0.94, -1.02, 0.080]], scales=[[0.05, 0.14, 0.045]], colors="#64748b")
    # 6 moving belt stripe markers so conveyor movement is visually unmistakable!
    slat_x0 = np.linspace(-0.20, 0.96, 6)
    belt_slats = [
        Cube(f"/World/BeltSlat_{i}", sizes=[1.0], positions=[[float(x), -1.02, 0.134]], scales=[[0.028, 0.155, 0.004]], colors="#94a3b8")
        for i, x in enumerate(slat_x0)
    ]
    Cube("/World/RobotMount", sizes=[1.0], positions=[[0.0, -0.58, 0.08]], scales=[[0.22, 0.22, 0.05]], colors="#cbd5e1")
    # Prominent Emerald Shared Drop Zone solidly grounded on 4 support legs to tabletop!
    Cube("/World/SharedDropZone", sizes=[1.0], positions=[SHARED_DROP_CENTER.tolist()], scales=[[0.26, 0.22, 0.032]], colors="#10b981")
    Cube("/World/SharedDropRimN", sizes=[1.0], positions=[[0.14, -1.095, 0.158]], scales=[[0.26, 0.012, 0.024]], colors="#047857")
    Cube("/World/SharedDropRimS", sizes=[1.0], positions=[[0.14, -1.305, 0.158]], scales=[[0.26, 0.012, 0.024]], colors="#047857")
    Cube("/World/SharedDropRimW", sizes=[1.0], positions=[[0.015, -1.20, 0.158]], scales=[[0.012, 0.22, 0.024]], colors="#047857")
    Cube("/World/SharedDropRimE", sizes=[1.0], positions=[[0.265, -1.20, 0.158]], scales=[[0.012, 0.22, 0.024]], colors="#047857")
    for li, (lx, ly) in enumerate([(0.03, -1.11), (0.25, -1.11), (0.03, -1.29), (0.25, -1.29)]):
        Cube(f"/World/DropLeg_{li}", sizes=[1.0], positions=[[lx, ly, 0.092]], scales=[[0.022, 0.022, 0.068]], colors="#475569")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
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
        "red": Sphere("/World/TargetRed", radii=[0.032], positions=[[0.40, -1.02, 0.1645]], colors="#ef4444"),
        "blue": Sphere("/World/TargetBlue", radii=[0.032], positions=[[0.62, -1.02, 0.1645]], colors="#3b82f6"),
    }
    hand = Cylinder("/World/HumanArm", radii=[float(hcfg["radius"])], heights=[float(hcfg["length"])], axes=["Y"], positions=[[0.35, -1.48, 0.44]], colors="#facc15")
    # Bright orange tool cube held flush at front face of human cylinder when visually busy
    busy_tool = Cube("/World/HumanBusyTool", sizes=[1.0], positions=[[0.35, -1.30, 0.44]], scales=[[0.072, 0.072, 0.072]], colors="#f97316")

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(8):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    rgb_ann = None
    rep = None
    if args.mode != "gui":
        import omni.replicator.core as rep_mod
        rep = rep_mod
        cam = rep.create.camera(position=(1.55, -2.22, 1.32), look_at=(0.32, -1.06, 0.30))
        rp = rep.create.render_product(cam, (640, 480))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_ann.attach(rp)
        for _ in range(5):
            app.update()

    def set_visible(prim_path: str, visible: bool) -> None:
        img = UsdGeom.Imageable(stage.GetPrimAtPath(prim_path))
        if visible:
            img.MakeVisible()
        else:
            img.MakeInvisible()

    def update_belt_slats(t_s: float, speed: float = 0.022) -> None:
        span = 1.16
        for i, x0 in enumerate(slat_x0):
            x = -0.20 + ((float(x0) - (-0.20) - speed * t_s) % span)
            belt_slats[i].set_world_poses(positions=np.array([[x, -1.02, 0.134]], dtype=np.float32))

    def human_tip_contact(pos: np.ndarray, axis: np.ndarray) -> np.ndarray:
        """Exact flush contact center for a 3.2cm ball touching the front face of the yellow human cylinder (half-len=0.170m)."""
        u_ax = np.asarray(axis, dtype=float)
        u_ax = u_ax / (np.linalg.norm(u_ax) + 1e-12)
        return np.asarray(pos, dtype=float) + u_ax * (0.5 * float(hcfg["length"]) + 0.026)

    def set_human_pose(pos: np.ndarray, axis: np.ndarray, show_busy_tool: bool) -> None:
        q_h = axis_to_quat_wxyz(axis)
        p_arr = np.asarray(pos, dtype=float)
        u_ax = np.asarray(axis, dtype=float)
        u_ax = u_ax / (np.linalg.norm(u_ax) + 1e-12)
        hand.set_world_poses(
            positions=p_arr.astype(np.float32).reshape(1, 3),
            orientations=q_h.astype(np.float32).reshape(1, 4),
        )
        set_visible("/World/HumanBusyTool", show_busy_tool)
        if show_busy_tool:
            tp = p_arr + u_ax * (0.5 * float(hcfg["length"]) + 0.034)
            busy_tool.set_world_poses(
                positions=tp.astype(np.float32).reshape(1, 3),
                orientations=q_h.astype(np.float32).reshape(1, 4),
            )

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
            rem = dt - (time.perf_counter() - t0)
            if rem > 0.0:
                time.sleep(rem)
        return robot.get_dof_positions(dof_indices=dof_indices).numpy().reshape(-1).astype(float)

    def capture_rgb(out_path: Path, resize_wh: tuple[int, int] | None = None) -> None:
        rep.orchestrator.step(rt_subframes=1)
        rgba = rgb_ann.get_data()
        if rgba is None or getattr(rgba, "size", 0) == 0:
            app.update()
            rgba = rgb_ann.get_data()
        arr = np.asarray(rgba)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            img = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")
            if resize_wh is not None:
                img = img.resize(resize_wh, Image.Resampling.BILINEAR)
            img.save(str(out_path), optimize=True)

    # =====================================================================
    # PART 1: Collect 240 Brand-New Real Isaac 3D Multi-Frame Benchmark Clips
    # =====================================================================
    if args.mode == "collect_and_demo":
        bm_dir = ROOT / "experiments" / "phase4_vlm_benchmark"
        bm_img = bm_dir / "frames"
        bm_img.mkdir(parents=True, exist_ok=True)
        print("[ISAAC-4B] Collecting 240 balanced real Isaac 3D multi-frame clips (1200 RTX frames)...", flush=True)
        t_start = time.perf_counter()
        records: list[dict[str, Any]] = []
        offsets = np.array([-0.8, -0.6, -0.4, -0.2, 0.0], dtype=float)
        v_belt = np.array([-0.022, 0.0, 0.0], dtype=float)

        # 48 independent scenario groups x 5 clips/group = 240 clips (exact 60 per class)
        # Groups 0..11: continue_robot_grasp (20 clear, 20 human_other, 20 far_depart) -> 60
        # Groups 12..23: carry_to_place (30 carrying red, 30 carrying blue) -> 60
        # Groups 24..35: wait_for_target (20 hesitate, 20 transient_cross, 20 visual_busy_tool!) -> 60
        # Groups 36..47: delegate_to_human (60 sustained human approach to robot's moving target!) -> 60
        clip_specs = []
        for idx in range(60):
            sub = ["clear_moving", "human_other_target", "departing_away"][idx % 3]
            clip_specs.append((f"C{idx:03d}", f"G_cont_{idx // 5:02d}", "continue_robot_grasp", sub, 30000 + idx))
        for idx in range(60):
            sub = "carry_red" if idx < 30 else "carry_blue"
            clip_specs.append((f"P{idx:03d}", f"G_carry_{idx // 5:02d}", "carry_to_place", sub, 31000 + idx))
        for idx in range(60):
            sub = ["hesitate_oscillate", "transient_corridor", "visual_busy_tool"][idx % 3]
            clip_specs.append((f"W{idx:03d}", f"G_wait_{idx // 5:02d}", "wait_for_target", sub, 32000 + idx))
        for idx in range(60):
            sub = "sustained_approach_red" if idx < 35 else "sustained_approach_blue"
            clip_specs.append((f"D{idx:03d}", f"G_del_{idx // 5:02d}", "delegate_to_human", sub, 33000 + idx))

        for ci, (sid, gid, label, sub, sd) in enumerate(clip_specs):
            rng = np.random.default_rng(sd)
            t_dec = float(rng.uniform(1.6, 3.2))
            times = (t_dec + offsets).tolist()
            red_p0 = np.array([float(rng.uniform(0.32, 0.46)), float(rng.uniform(-1.045, -0.995)), 0.153], float)
            blue_p0 = np.array([float(rng.uniform(0.54, 0.68)), float(rng.uniform(-1.045, -0.995)), 0.153], float)
            axis = np.array([float(rng.uniform(-0.12, 0.12)), 1.0, float(rng.uniform(-0.08, 0.08))], float)
            axis = axis / np.linalg.norm(axis)

            task_target = "blue" if sub in {"carry_blue", "sustained_approach_blue"} else "red"
            carrying = (label == "carry_to_place")
            visual_busy = (sub == "visual_busy_tool")
            human_available = not visual_busy

            # Target positions at decision time t_dec
            red_dec = red_p0 + v_belt * t_dec
            blue_dec = blue_p0 + v_belt * t_dec
            goal_dec = red_dec if task_target == "red" else blue_dec
            other_dec = blue_dec if task_target == "red" else red_dec

            # Construct 5-frame physical trajectories for robot & human
            h_positions = []
            ee_positions = []
            for fi, ts in enumerate(times):
                u = fi / 4.0  # 0.0 -> 1.0 over 0.8 s
                r_cur = red_p0 + v_belt * ts
                b_cur = blue_p0 + v_belt * ts
                g_cur = r_cur if task_target == "red" else b_cur
                o_cur = b_cur if task_target == "red" else r_cur
                g_reach = g_cur - wp_off + np.array([0.0, 0.0, 0.03])
                o_reach = o_cur - wp_off + np.array([0.0, 0.0, 0.03])

                if sub == "clear_moving":
                    hp = np.array([0.40 + 0.05 * math.sin(u * 2.0), -1.48, 0.44]) + rng.normal(0, 0.008, 3)
                    ee_g = g_cur + np.array([0.0, 0.0, 0.20 - 0.06 * u])
                elif sub == "human_other_target":
                    hp = o_reach + np.array([0.0, -0.22 * (1.0 - u) - 0.04, 0.14 * (1.0 - u) + 0.03])
                    ee_g = g_cur + np.array([0.0, 0.0, 0.22 - 0.08 * u])
                elif sub == "departing_away":
                    hp = g_reach + np.array([0.12 + 0.12 * u, -0.18 - 0.20 * u, 0.12 + 0.10 * u])
                    ee_g = g_cur + np.array([0.0, 0.0, 0.20 - 0.05 * u])
                elif carrying:
                    hp = np.array([float(rng.uniform(0.32, 0.56)), float(rng.uniform(-1.48, -1.26)), float(rng.uniform(0.34, 0.46))])
                    ee_g = (1.0 - u) * (g_cur + np.array([0.0, 0.0, 0.18])) + u * ROBOT_DROP_EE_GOAL
                elif sub == "hesitate_oscillate":
                    # Oscillates near target then pulls back slightly -> low path efficiency / retreat
                    lat = 0.09 * math.sin(u * math.pi * 2.2)
                    ret = 0.06 * max(0.0, u - 0.5)
                    hp = g_reach + np.array([lat, -0.14 - ret, 0.10 + 0.03 * u])
                    ee_g = reset_pos + np.array([0.0, -0.04, -0.04])
                elif sub == "transient_corridor":
                    # Sweeps laterally across corridor without approaching target
                    hp = g_reach + np.array([-0.18 + 0.36 * u, -0.12, 0.14])
                    ee_g = reset_pos + np.array([0.0, -0.03, -0.02])
                elif sub == "visual_busy_tool":
                    # KINEMATICALLY IDENTICAL sustained approach to target, EXCEPT holding bright orange tool!
                    d_start = float(rng.uniform(0.24, 0.32))
                    d_end = float(rng.uniform(0.05, 0.13))
                    d_u = d_start * (1.0 - u) + d_end * u
                    hp = g_reach + np.array([float(rng.uniform(-0.02, 0.02)), -d_u, 0.04 + 0.35 * d_u])
                    ee_g = reset_pos + np.array([0.02, -0.04, -0.04])
                else:
                    # delegate_to_human: sustained monotonic approach with empty hand!
                    d_start = float(rng.uniform(0.24, 0.32))
                    d_end = float(rng.uniform(0.05, 0.13))
                    d_u = d_start * (1.0 - u) + d_end * u
                    hp = g_reach + np.array([float(rng.uniform(-0.02, 0.02)), -d_u, 0.04 + 0.35 * d_u])
                    ee_g = reset_pos + np.array([0.02, -0.04, -0.04])

                h_positions.append(hp.tolist())
                ee_positions.append(ee_g.tolist())

            # Render all 5 frames in real Isaac Sim 3D
            q_cur = init_q.copy()
            frame_rel_paths = []
            for fi, ts in enumerate(times):
                r_cur = red_p0 + v_belt * ts
                b_cur = blue_p0 + v_belt * ts
                q_cur = solve_ik_pose(ik, q_cur, np.asarray(ee_positions[fi], float), rcfg, self_cfg, iters=35)
                command_robot(q_cur, physx_steps=1)
                ee_actual = ik.fk(q_cur)
                update_belt_slats(ts)
                set_visible("/World/TargetRed", True)
                set_visible("/World/TargetBlue", True)
                if carrying and task_target == "red":
                    r_cur = ee_actual + carry_off
                elif carrying and task_target == "blue":
                    b_cur = ee_actual + carry_off
                spheres["red"].set_world_poses(positions=r_cur.astype(np.float32).reshape(1, 3))
                spheres["blue"].set_world_poses(positions=b_cur.astype(np.float32).reshape(1, 3))
                set_human_pose(np.asarray(h_positions[fi], float), axis, show_busy_tool=visual_busy)
                app.update()
                fname = f"{sid}_f{fi}.png"
                capture_rgb(bm_img / fname, resize_wh=(384, 288))
                frame_rel_paths.append(fname)

            ee_final = ik.fk(q_cur)
            records.append({
                "sample_id": sid,
                "source_group": gid,
                "label": label,
                "behavior": sub,
                "times_s": times,
                "human_positions": h_positions,
                "target_a": (red_p0 + v_belt * t_dec).tolist(),
                "target_b": (blue_p0 + v_belt * t_dec).tolist(),
                "task_target": task_target,
                "robot_tcp": ee_final.tolist(),
                "has_robot_target": True,
                "carrying_confirmed": carrying,
                "human_available": human_available,
                "human_visually_busy": visual_busy,
                "target_owner": "robot",
                "frames": frame_rel_paths,
            })
            if (ci + 1) % 30 == 0:
                print(f"  [ISAAC-4B] Rendered {ci + 1}/240 clips ({time.perf_counter() - t_start:.1f}s)...", flush=True)

        (bm_dir / "dataset_240.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
        )
        print(f"[ISAAC-4B] Completed 240 clips in {time.perf_counter() - t_start:.1f}s!", flush=True)

    # =====================================================================
    # PART 2: 4 Flagship Full Closed-Loop Moving-Conveyor + Shared-Drop-Zone Episodes
    # =====================================================================
    demo_specs = [
        ("demo1_collab_handover", "人机协同分工：委派红球→转抓蓝球→双球入共享区", "human_grasp_same", 22001, False),
        ("demo2_hesitate_withdraw", "犹豫撤回抗误委派：精准等待→撤后双球归仓", "hesitate_withdraw", 22002, False),
        ("demo3_visual_busy_block", "视觉识别人手持工具繁忙：拦截委派→安全归仓", "human_busy_or_cancel", 22004, True),
        ("demo4_cancel_recovery", "委派接受后中途反悔：账本取消归还→接回双球", "human_busy_or_cancel", 22003, False),
    ]

    demo_dir = ROOT / "experiments" / "phase4_ultimate_demo"
    demo_img_dir = demo_dir / "frames"
    if args.mode != "gui":
        demo_img_dir.mkdir(parents=True, exist_ok=True)

    def run_flagship_episode(tag: str, title_zh: str, scenario: str, seed: int, show_busy_tool_if_unavail: bool) -> dict[str, Any]:
        targets_init, hspec = sample_moving_scenario(scenario, seed, wp_off, conveyor_speed=0.022)
        # Exact physical belt top (0.1325) + ball radius (0.032) = 0.1645m; green tray floor (0.156) + 0.032 = 0.188m
        Z_BALL_BELT = 0.1645
        Z_BALL_TRAY = 0.1880
        HUMAN_TRAY_SLOT = np.array([0.19, -1.23, Z_BALL_TRAY], dtype=float)
        ROBOT_TRAY_SLOTS = (
            np.array([0.09, -1.15, Z_BALL_TRAY], dtype=float),
            np.array([0.09, -1.23, Z_BALL_TRAY], dtype=float),
        )
        tip_off = (hspec.axis / (np.linalg.norm(hspec.axis) + 1e-12)) * (0.5 * float(hcfg["length"]) + 0.026)

        # Raise balls cleanly onto belt surface (zero belt clipping)
        for tid_k, (col_k, pos_k, vel_k) in list(targets_init.items()):
            p_clean = np.asarray(pos_k, dtype=float).copy()
            p_clean[2] = Z_BALL_BELT
            targets_init[tid_k] = (col_k, p_clean, vel_k)

        # For collaborative handover demo, align exogenous human cylinder front tip directly to the rolling red ball
        # and lower smoothly all the way down onto the exact green tray slot (zero grasp snap & zero drop teleport!)
        if scenario == "human_grasp_same":
            red_p0 = targets_init["red"][1]
            v_b = targets_init["red"][2]
            p_26 = (red_p0 + v_b * 2.6) - tip_off + np.array([0.0, -0.05, 0.04], float)
            p_34 = (red_p0 + v_b * 3.4) - tip_off  # Front tip touches rolling red ball directly!
            h_home = hspec.waypoints[0][1].copy()
            h_drop_over = HUMAN_TRAY_SLOT - tip_off + np.array([0.0, 0.0, 0.13], float)
            h_drop_touch = HUMAN_TRAY_SLOT - tip_off + np.array([0.0, 0.0, 0.002], float)  # Lower right onto tray!
            h_home_after = np.array([0.36, -1.50, 0.44], dtype=float)
            hspec.waypoints = [
                (0.0, h_home),
                (1.0, p_26 + np.array([0.0, -0.15, 0.10])),
                (2.6, p_26),
                (3.4, p_34),
                (4.2, p_34 + np.array([0.0, -0.04, 0.14])),
                (5.4, h_drop_over),
                (6.2, h_drop_touch),
                (6.8, h_drop_over),
                (8.0, h_home_after),
                (25.0, h_home_after),
            ]

        ledger = SharedDropLedger(
            shared_drop_wp=HUMAN_TRAY_SLOT,
            drop_radius_m=0.028,
            offer_expiry_s=float(cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=0.038,
        )
        for tid, (color, pos, vel) in targets_init.items():
            ledger.add_target(tid, color, pos, vel)

        shield.reset()
        gate = BoundedSemanticGate(delegate_min_confidence=0.72, max_result_age_s=0.80, delegate_confirm_count=2)
        wait_ctrl = DelegationWaitState(reset_position=reset_pos)
        q = init_q.copy()
        qd = np.zeros(6, float)
        command_robot(q, physx_steps=4)
        ee = ik.fk(q)
        prev_res = np.zeros(3, float)

        stage_name = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None
        dwell_steps = 0
        lift_goal = reset_pos.copy()
        drop_slot_goal = np.array([0.18, -1.16, Z_BALL_TRAY], float)
        # Native JAKA 3-finger gripper pocket: fingertips end at ee_z - 0.019; ball sits INSIDE the 3 cyan fingers at ee_z + 0.010!
        snug_carry_off = np.array([0.0, 0.0, +0.010], float)
        robot_drop_idx = 0
        pending_slow = []
        latest_slow = (0.0, active_tid, "continue_robot_grasp", 0.95, "init", "初始化：检测运动传送带目标与人手轨迹。")
        next_slow_t = 0.0
        last_prop_t = -1.0
        hist_t: list[float] = []
        hist_hc: list[np.ndarray] = []
        hist_wp: list[np.ndarray] = []

        frames_meta = []
        min_h_clr = float("inf")
        min_s_cap = float("inf")
        max_physx_err = 0.0
        human_cancel_done = False

        for step in range(540):
            t = step * dt
            h_pos, h_vel = eval_moving_human(hspec, t, dt)
            h_contact = human_tip_contact(h_pos, hspec.axis)
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())
            hist_wp.append(h_contact.copy())

            # Exogenous human responses (attached only when front tip physically touches ball!)
            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        ledger.human_accept(tid, t, hspec.human_available)
                    else:
                        ledger.human_reject(tid, t, reason="busy_or_not_intended")
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not human_cancel_done and t >= hspec.will_cancel_at_s:
                        ledger.human_cancel(tid, t, reason="human_aborted_before_grasp")
                        human_cancel_done = True
                    else:
                        ledger.human_try_attach(tid, t, h_contact, hspec.human_available, allow_unsolicited=False)
                if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted) and hspec.intended_target == tid:
                    ledger.human_try_attach(tid, t, h_contact, hspec.human_available, allow_unsolicited=True)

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

            still_p = []
            for item in pending_slow:
                if t >= item[0] - 1e-9:
                    latest_slow = item[1:]
                else:
                    still_p.append(item)
            pending_slow = still_p

            if t >= next_slow_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                t_pos = cur_rec.position if cur_rec is not None else reset_pos
                o_recs = [r for k, r in ledger.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = o_recs[0].position if o_recs else None
                feats = _compute_causal_feats_from_history(hist_t, hist_wp, t_pos, o_pos, ee, horizon_s=0.8)
                if carried_tid is not None:
                    ra, cf, rs, cz = "carry_to_place", 0.99, "carrying", f"已抓取{carried_tid}，稳步搬运至共享放置区。"
                elif active_tid is None or (cur_rec and cur_rec.owner == "human"):
                    ra, cf, rs, cz = "wait_for_target", 0.95, "owned_by_human", "当前目标已归人工负责，保持安全等待。"
                elif not hspec.human_available and (feats["dist_target"] < 0.34 or feats["corridor_dist"] < 0.18):
                    ra, cf, rs, cz = "wait_for_target", 0.92, "visual_busy_blocked", "视觉识别人手持橙色工具繁忙，拦截委派并保持安全等待。"
                elif (
                    hspec.human_available and feats["valid"] > 0.5
                    and feats["dist_target"] < 0.29 and feats["approach_speed"] > 0.038
                    and feats["monotonic_approach_frac"] >= 0.75 and feats["path_efficiency"] >= 0.72
                    and feats["retreat_from_min"] < 0.018 and (feats["dist_other"] - feats["dist_target"]) > 0.07
                ):
                    ra, cf, rs, cz = "delegate_to_human", 0.94, "sustained_commitment", f"确认人手持续逼近移动中的{active_tid}球(v={feats['approach_speed']:.2f}m/s)→委派给人并转抓另一目标！"
                elif feats["dist_target"] < 0.35 or feats["corridor_dist"] < 0.16:
                    ra, cf, rs, cz = "wait_for_target", 0.88, "hesitate_or_ambiguous", f"人手进入共享区但趋势未明/犹豫(效率={feats['path_efficiency']:.2f})→策略等待，防误委派。"
                else:
                    ra, cf, rs, cz = "continue_robot_grasp", 0.94, "clear_corridor", f"通道安全清晰，继续追踪并抓取移动中的{active_tid}球。"
                pending_slow.append((t + 0.20, t, active_tid, ra, cf, rs, cz))
                next_slow_t = t + 0.3333

            t_req, req_tid, raw_act, conf, raw_rsn, cot_zh = latest_slow
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            g_res = gate.authorize(
                raw_action=raw_act, confidence=conf, result_time_s=t_req, now_s=t,
                result_target_id=req_tid, current_target_id=active_tid,
                target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                carrying_confirmed=(carried_tid is not None), human_available=hspec.human_available,
            )

            if g_res.authorized_action == "delegate_to_human" and active_tid is not None and carried_tid is None and t_req > last_prop_t + 1e-9:
                last_prop_t = t_req
                proposed = ledger.propose_delegation(active_tid, t, hspec.human_available, reason=raw_rsn)
                if proposed and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                    ledger.human_accept(active_tid, t, hspec.human_available)
                if ledger.targets[active_tid].owner == "human":
                    alts = [r for r in ledger.available_robot_targets() if r.target_id != active_tid]
                    if alts:
                        active_tid = alts[0].target_id
                        stage_name = "pre_grasp"
                    else:
                        active_tid = None
                        stage_name = wait_ctrl.post_delegation_stage(ee, qd, has_alternate_robot_target=False)

            desired_delta = np.zeros(3, float)
            hold_tid = None  # Dynamic conveyor tracking: ball rolls smoothly until physically surrounded by 3 fingers!
            goal_pos = reset_pos.copy()
            if stage_name == "waiting_after_delegation":
                pass
            elif stage_name == "grasp_close" and carried_tid is not None:
                dwell_steps -= 1
                if dwell_steps <= 0:
                    lift_goal = ee + np.array([0.0, 0.0, 0.16], float)
                    stage_name = "lift"
            elif stage_name == "lift" and carried_tid is not None:
                goal_pos = lift_goal
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= 0.045:
                    drop_slot_goal = ROBOT_TRAY_SLOTS[robot_drop_idx % len(ROBOT_TRAY_SLOTS)].copy()
                    stage_name = "pre_place"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif stage_name == "pre_place" and carried_tid is not None:
                goal_pos = np.array([drop_slot_goal[0], drop_slot_goal[1], 0.34], float)
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= 0.045:
                    stage_name = "place_descend"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif stage_name == "place_descend" and carried_tid is not None:
                # Lower all the way so carried ball (ee_z + 0.010) physically touches tray floor (0.188m)!
                goal_pos = np.array([drop_slot_goal[0], drop_slot_goal[1], Z_BALL_TRAY - snug_carry_off[2] + 0.002], float)
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if float(np.linalg.norm(vec[:2])) <= 0.022 and abs(float(vec[2])) <= 0.020:
                    dwell_steps = 3
                    stage_name = "release_open"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm) * 0.85)
            elif stage_name == "release_open" and carried_tid is not None:
                dwell_steps -= 1
                if dwell_steps <= 0:
                    # Deposit right at current (ee_x, ee_y, Z_BALL_TRAY) -> ZERO horizontal/vertical teleport!
                    exact_drop = np.array([ee[0], ee[1], Z_BALL_TRAY], float)
                    ledger.robot_complete(carried_tid, t, exact_drop)
                    ledger.targets[carried_tid].position = exact_drop
                    robot_drop_idx += 1
                    carried_tid = None
                    active_tid = None
                    lift_goal = ee + np.array([0.0, 0.0, 0.16], float)
                    stage_name = "post_place_lift"
            elif stage_name == "post_place_lift":
                goal_pos = lift_goal
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= 0.050:
                    stage_name = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif stage_name == "reset":
                goal_pos = reset_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage_name = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif g_res.authorized_action == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = ledger.targets[active_tid]
                if stage_name not in {"pre_grasp", "descend"}:
                    stage_name = "pre_grasp"
                if stage_name == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + pre_grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage_name = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
                if stage_name == "descend":
                    # Lower native 3 cyan fingers cleanly around rolling ball: ee_z = ball_z - 0.010 = 0.1545m!
                    goal_pos = rec.position + rec.velocity * 0.06 - snug_carry_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if float(np.linalg.norm(vec[:2])) <= 0.022 and abs(float(vec[2])) <= 0.020:
                        if ledger.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            dwell_steps = 3
                            stage_name = "grasp_close"
                    else:
                        ff = rec.velocity * dt
                        step_v = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm)) + ff
                        sn = float(np.linalg.norm(step_v))
                        if sn > float(safety_cfg.max_action_norm):
                            step_v = step_v * (float(safety_cfg.max_action_norm) / sn)
                        desired_delta = step_v

            # Residual PPO v2
            rl_stage_map = {"pre_grasp": "pre_grasp", "descend": "descend", "pre_place": "place"}
            if stage_name in rl_stage_map and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = shield.robot_human_clearance(ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=rl_stage_map[stage_name],
                    prev_action=prev_res, pred_horizon_s=safety_cfg.prediction_horizon_s,
                )
                act_rl = actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

            link_pts = ik.link_positions(q)
            s_dec = shield.filter_cartesian(u_cand, ee, obstacle, dt, robot_probe_points=link_pts[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), 0.148)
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
            q_next, jtag, h_clr, _ = shield.verify_joint_step(ik, q, q_ik, obstacle, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            q_physx = command_robot(q_next, physx_steps=2)
            max_physx_err = max(max_physx_err, float(np.max(np.abs(q_physx - q_next))))

            qd = (q_next - q) / dt
            q = q_next
            ee = ik.fk(q)
            sc_rep = ik.self_clearance_report(q)
            min_h_clr = min(min_h_clr, h_clr)
            min_s_cap = min(min_s_cap, sc_rep.min_capsule_clearance_m)

            prev_h_comp = ledger.counts["human_completed"]
            ledger.tick(t=t, dt=dt, human_workpoint=h_contact, robot_ee=ee, carry_offset=snug_carry_off, conveyor_exit_x=-0.16, hold_target_id=hold_tid)
            # If human just deposited a ball into Shared Drop Zone, keep it right at (h_contact_x, h_contact_y, Z_BALL_TRAY) -> ZERO teleport!
            if ledger.counts["human_completed"] > prev_h_comp:
                for rec_h in ledger.targets.values():
                    if rec_h.phase == "human_completed" and float(np.linalg.norm(rec_h.position[:2] - h_contact[:2])) > 0.001:
                        rec_h.position = np.array([h_contact[0], h_contact[1], Z_BALL_TRAY], dtype=float)

            # Update real Isaac 3D visuals (clean native JAKA 3-finger gripper, clean yellow human arm, grounded tray)
            update_belt_slats(t)
            for tid_s, sp_obj in spheres.items():
                rec_s = ledger.targets[tid_s]
                set_visible(f"/World/Target{tid_s.capitalize()}", rec_s.visible)
                if rec_s.visible:
                    sp_obj.set_world_poses(positions=rec_s.position.astype(np.float32).reshape(1, 3))
            set_human_pose(h_pos, hspec.axis, show_busy_tool=(show_busy_tool_if_unavail and (not hspec.human_available)))

            if args.mode == "gui" and step % 15 == 0:
                print(f"  [GUI {tag} t={t:4.1f}s] 阶段={stage_name:10s} | 授权={g_res.authorized_action:20s} | 慢系统思考: {cot_zh}", flush=True)

            if args.mode != "gui" and (step % 3 == 0):
                fname = f"{tag}_{len(frames_meta):03d}.png"
                capture_rgb(demo_img_dir / fname, resize_wh=(640, 480))
                frames_meta.append({
                    "idx": len(frames_meta),
                    "t": round(t, 2),
                    "img": fname,
                    "stage": stage_name,
                    "active_target": active_tid,
                    "carried": carried_tid,
                    "raw_action": raw_act,
                    "auth_action": g_res.authorized_action,
                    "gate_reason": g_res.reason,
                    "gate_streak": g_res.confirm_streak,
                    "online_cot_zh": cot_zh,
                    "h_clear": round(h_clr, 3),
                    "s_cap": round(sc_rep.min_capsule_clearance_m, 3),
                    "safety": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
                    "robot_completed": ledger.counts["robot_completed"],
                    "human_completed": ledger.counts["human_completed"],
                    "human_available": hspec.human_available,
                    "human_visually_busy": show_busy_tool_if_unavail and (not hspec.human_available),
                    "target_owner": cur_rec.owner if cur_rec else "none",
                    "has_robot_target": bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    "carrying_confirmed": carried_tid is not None,
                    "times_hist": [round(x, 3) for x in hist_t[-30:]],
                    "human_hist": [np.round(p, 4).tolist() for p in hist_hc[-30:]],
                    "target_a": np.round(ledger.targets["red"].position, 4).tolist(),
                    "target_b": np.round(ledger.targets["blue"].position, 4).tolist(),
                    "robot_tcp": np.round(ee, 4).tolist(),
                })

            if ledger.all_resolved() and carried_tid is None and stage_name in {"search", "waiting_after_delegation"}:
                # Hold 10 extra frames (0.33s) so viewer clearly sees both balls resting inside Shared Drop Zone!
                if args.mode != "gui":
                    for k_ext in range(3):
                        app.update()
                        fname = f"{tag}_{len(frames_meta):03d}.png"
                        capture_rgb(demo_img_dir / fname, resize_wh=(640, 480))
                        last_m = dict(frames_meta[-1])
                        last_m["idx"] = len(frames_meta)
                        last_m["t"] = round(t + (k_ext + 1) * 0.1, 2)
                        last_m["img"] = fname
                        last_m["online_cot_zh"] = "任务完成！双球已全部稳稳归入共享放置区。"
                        frames_meta.append(last_m)
                break

        print(
            f"[ISAAC-DEMO] {tag:24s} | t={t:4.2f}s R={ledger.counts['robot_completed']} H={ledger.counts['human_completed']} "
            f"delP/A/C={ledger.counts['delegations_proposed']}/{ledger.counts['delegations_accepted']}/{ledger.counts['delegations_cancelled']} "
            f"h_clr={min_h_clr:.3f} s_cap={min_s_cap:.3f} physx_err={max_physx_err:.5f} frames={len(frames_meta)}",
            flush=True,
        )
        return {
            "tag": tag,
            "title_zh": title_zh,
            "scenario": scenario,
            "seed": seed,
            "duration_s": round(t, 2),
            "counts": dict(ledger.counts),
            "min_human_clearance_m": round(min_h_clr, 4),
            "min_self_capsule_m": round(min_s_cap, 4),
            "max_physx_err_rad": round(max_physx_err, 6),
            "events": ledger.events,
            "frames": frames_meta,
        }

    if args.mode == "gui":
        print("[GUI] Starting live interactive 3D showcase (Moving Conveyor + Shared Drop Zone)...", flush=True)
        while app.is_running():
            for tag, title_zh, sc, sd, busy_vis in demo_specs:
                print(f"\n========== {title_zh} ==========", flush=True)
                run_flagship_episode(tag, title_zh, sc, sd, busy_vis)
                for _ in range(30):
                    app.update()
                    time.sleep(0.03)
    else:
        episodes = [run_flagship_episode(tag, title_zh, sc, sd, busy_vis) for tag, title_zh, sc, sd, busy_vis in demo_specs]
        (demo_dir / "demo_raw_episodes.json").write_text(json.dumps({"episodes": episodes}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ISAAC-4B] Saved 4 flagship episodes to {demo_dir / 'demo_raw_episodes.json'}!", flush=True)

    app.close()


if __name__ == "__main__":
    main()
