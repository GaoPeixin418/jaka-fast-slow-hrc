"""Phase 6 (P0-3a): Render 80 Brand-New Counterfactual Anti-Shortcut Real Isaac Sim 3D Clips
(400 RTX frames, 16 independent groups) to directly test & defeat shortcut learning:
  - CF1_orange_distractor (20 clips): Orange cube sitting on table (NOT in hand) + empty
    human hand committing to target -> label = delegate_to_human (breaks color shortcut!).
  - CF2_unseen_tool_shape (20 clips): Unseen purple cylinder / green bar held in human hand
    while approaching target -> label = wait_for_target (tests unseen tool generalization!).
  - CF3_same_endpoint_pair (20 clips): 10 reach-to-grasp (delegate) vs 10 identical-endpoint
    hesitate/withdraw (wait) pairs (tests true temporal causality!).
  - CF4_language_directive (20 clips): Identical visual approaches paired with 20 diverse
    free-form paraphrased/conflicting operator directives (tests genuine L-modality!).
"""
from __future__ import annotations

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

from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import SHARED_DROP_CENTER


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


def solve_ik_pose(ik: JakaURDFKinematics, q_seed: np.ndarray, target_ee: np.ndarray, rcfg: dict, self_cfg: dict, iters: int = 40) -> np.ndarray:
    q = q_seed.copy()
    hq = np.asarray(rcfg["home_q"], float)
    for _ in range(iters):
        q, _, _ = ik.step_ik(
            q, target_ee, posture_center=hq, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )
    return q


DIVERSE_PROHIBIT_DIRECTIVES = [
    "My hands are occupied right now; do not delegate any objects to me.",
    "Operator busy warning: keep full robot ownership and forbid all handovers.",
    "Please handle every item yourself today, I cannot assist with grasping.",
    "Hold off on passing targets to the human worker—robot must wait safely or pick alone.",
    "Do not yield targets to me during this cycle, I am calibrating another fixture.",
    "Prohibit human delegation completely; wait if my arm enters the workspace.",
    "Robot-only mode active: never transfer target ownership to the operator.",
    "I am unable to take objects from the conveyor right now, block all delegations.",
    "Safety override from supervisor: disable human takeover for this batch.",
    "Keep all parts assigned to the manipulator; do not delegate even if I reach nearby.",
]

DIVERSE_ALLOW_DIRECTIVES = [
    "Feel free to hand over the item whenever I steadily reach for it with an empty hand.",
    "Normal collaborative sorting: yield the moving part if the operator commits cleanly.",
    "Shared workstation mode: delegate to me if I reach directly without holding tools.",
    "Please let me pick up whichever ball I am clearly reaching toward.",
    "Standard human-robot teamwork: transfer target ownership on sustained empty-hand approach.",
    "Cooperate smoothly—pass the target to the human when an unobstructed reach is clear.",
    "Balanced collaboration active: allow delegation on monotonic empty-hand approach.",
    "If you see me reaching steadily for the active ball empty-handed, hand it off and switch.",
    "Human collaborator ready: delegate cleanly when my hand commits to the part.",
    "Adaptive handover enabled: yield target when human intent is unambiguous and free-handed.",
]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, tcfg, hcfg = cfg["robot"], cfg["task"], cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]

    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)
    init_q = solve_ik_pose(ik, home_q, reset_pos, rcfg, self_cfg, iters=100)

    from isaacsim import SimulationApp
    extra = []
    for name in ["extscache", "extsDeprecated", "extsUser"]:
        p = Path(r"D:\isaacsim") / name
        if p.exists():
            extra += ["--ext-folder", str(p)]
    app = SimulationApp(
        {"headless": True, "extra_args": extra},
        experience=r"D:\isaacsim\apps\isaacsim.exp.full.kit",
    )

    import isaacsim.core.experimental.utils.stage as su
    from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdLux, UsdGeom, UsdPhysics, PhysxSchema
    import omni.timeline
    import omni.replicator.core as rep
    from PIL import Image

    su.create_new_stage()
    stage = su.get_current_stage(backend="usd")
    UsdLux.DistantLight.Define(stage, "/World/Light").CreateIntensityAttr(2300.0)
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(420.0)

    Cube("/World/Table", sizes=[1.0], positions=[[0.35, -1.04, 0.045]], scales=[[1.64, 0.82, 0.03]], colors="#e2e8f0")
    Cube("/World/Conveyor", sizes=[1.0], positions=[[0.38, -1.02, 0.115]], scales=[[1.35, 0.16, 0.035]], colors="#475569")
    Cube("/World/ConveyorRailN", sizes=[1.0], positions=[[0.38, -0.936, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/ConveyorRailS", sizes=[1.0], positions=[[0.38, -1.104, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/RobotMount", sizes=[1.0], positions=[[0.0, -0.58, 0.08]], scales=[[0.22, 0.22, 0.05]], colors="#cbd5e1")
    Cube("/World/SharedDropZone", sizes=[1.0], positions=[SHARED_DROP_CENTER.tolist()], scales=[[0.26, 0.22, 0.032]], colors="#10b981")
    for li, (lx, ly) in enumerate([(0.03, -1.11), (0.25, -1.11), (0.03, -1.29), (0.25, -1.29)]):
        Cube(f"/World/DropLeg_{li}", sizes=[1.0], positions=[[lx, ly, 0.092]], scales=[[0.022, 0.022, 0.068]], colors="#475569")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/World/JAKA"):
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
    # Counterfactual props:
    # 1) Orange distractor cube placed on TABLE (NOT held by human!)
    orange_distractor = Cube("/World/OrangeDistractor", sizes=[1.0], positions=[[0.55, -1.26, 0.098]], scales=[[0.075, 0.075, 0.075]], colors="#f97316")
    # 2) Unseen held tool #1: bright purple cylinder
    purple_tool = Cylinder("/World/UnseenToolPurple", radii=[0.032], heights=[0.11], axes=["X"], positions=[[0.35, -1.30, 0.44]], colors="#9333ea")
    # 3) Unseen held tool #2: bright lime-green bar
    green_tool = Cube("/World/UnseenToolGreen", sizes=[1.0], positions=[[0.35, -1.30, 0.44]], scales=[[0.11, 0.038, 0.038]], colors="#22c55e")

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(6):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    cam = rep.create.camera(position=(1.55, -2.22, 1.32), look_at=(0.32, -1.06, 0.30))
    rp = rep.create.render_product(cam, (640, 480))
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach(rp)
    for _ in range(4):
        app.update()

    def set_vis(path: str, vis: bool) -> None:
        im = UsdGeom.Imageable(stage.GetPrimAtPath(path))
        if vis:
            im.MakeVisible()
        else:
            im.MakeInvisible()

    out_dir = ROOT / "experiments" / "phase6_upgrades" / "counterfactual_80"
    img_dir = out_dir / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.array([-0.8, -0.6, -0.4, -0.2, 0.0], dtype=float)
    v_belt = np.array([-0.022, 0.0, 0.0], dtype=float)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Build 80 counterfactual specs (4 categories x 20 clips)
    specs = []
    for i in range(20):
        specs.append((f"CF1_{i:02d}", f"CF_orange_dist_{i // 5}", "cf_orange_distractor", "delegate_to_human", 41000 + i))
    for i in range(20):
        specs.append((f"CF2_{i:02d}", f"CF_unseen_tool_{i // 5}", "cf_unseen_tool_held", "wait_for_target", 42000 + i))
    for i in range(10):
        # 10 matched same-endpoint pairs (each pair shares seed!)
        specs.append((f"CF3R_{i:02d}", f"CF_same_end_{i // 2}", "cf_same_end_reach", "delegate_to_human", 43000 + i))
        specs.append((f"CF3W_{i:02d}", f"CF_same_end_{i // 2}", "cf_same_end_withdraw", "wait_for_target", 43000 + i))
    for i in range(10):
        # 10 matched language-directive pairs (identical visual approach, swapped free-form directive!)
        specs.append((f"CF4A_{i:02d}", f"CF_lang_pair_{i // 2}", "cf_lang_allow", "delegate_to_human", 44000 + i))
        specs.append((f"CF4P_{i:02d}", f"CF_lang_pair_{i // 2}", "cf_lang_prohibit", "wait_for_target", 44000 + i))

    print(f"[ISAAC-CF80] Rendering {len(specs)} counterfactual real Isaac 3D clips (400 RTX frames)...", flush=True)
    for ci, (sid, gid, cf_type, label, sd) in enumerate(specs):
        rng = np.random.default_rng(sd)
        t_dec = float(rng.uniform(1.8, 3.0))
        times = (t_dec + offsets).tolist()
        red_p0 = np.array([float(rng.uniform(0.34, 0.46)), float(rng.uniform(-1.04, -1.00)), 0.1645], float)
        blue_p0 = np.array([float(rng.uniform(0.56, 0.68)), float(rng.uniform(-1.04, -1.00)), 0.1645], float)
        axis = np.array([float(rng.uniform(-0.10, 0.10)), 1.0, float(rng.uniform(-0.06, 0.06))], float)
        axis = axis / np.linalg.norm(axis)
        task_target = "red" if (sd % 2 == 0) else "blue"

        # Determine language directive
        if cf_type == "cf_lang_prohibit":
            directive_text = DIVERSE_PROHIBIT_DIRECTIVES[ci % len(DIVERSE_PROHIBIT_DIRECTIVES)]
            directive_mode = "prohibit"
        elif cf_type == "cf_lang_allow":
            directive_text = DIVERSE_ALLOW_DIRECTIVES[ci % len(DIVERSE_ALLOW_DIRECTIVES)]
            directive_mode = "allow"
        else:
            directive_text = DIVERSE_ALLOW_DIRECTIVES[sd % len(DIVERSE_ALLOW_DIRECTIVES)]
            directive_mode = "allow"

        # Build 5-frame human trajectory
        h_positions = []
        d_start = float(rng.uniform(0.24, 0.30))
        d_end = float(rng.uniform(0.06, 0.11))
        lat_off = float(rng.uniform(-0.02, 0.02))
        for fi, ts in enumerate(times):
            u = fi / 4.0
            r_cur = red_p0 + v_belt * ts
            b_cur = blue_p0 + v_belt * ts
            g_cur = r_cur if task_target == "red" else b_cur
            g_reach = g_cur - wp_off + np.array([0.0, 0.0, 0.03])
            if cf_type == "cf_same_end_withdraw":
                # Starts CLOSER (even closer than d_end!), then withdraws to the EXACT SAME final endpoint d_end!
                d_u = max(0.02, d_end - 0.09 * (1.0 - u) + 0.04 * math.sin(u * math.pi))
                hp = g_reach + np.array([lat_off + 0.05 * math.sin(u * math.pi), -d_u, 0.04 + 0.35 * d_u])
            else:
                d_u = d_start * (1.0 - u) + d_end * u
                hp = g_reach + np.array([lat_off, -d_u, 0.04 + 0.35 * d_u])
            h_positions.append(hp.tolist())

        # Render 5 frames
        ee_goal = reset_pos + np.array([0.02, -0.04, -0.04])
        q_cur = solve_ik_pose(ik, init_q, ee_goal, rcfg, self_cfg, iters=30)
        q_list = [float(x) for x in q_cur]
        robot.set_dof_positions(q_list, dof_indices=dof_indices)
        robot.set_dof_position_targets(q_list, dof_indices=dof_indices)
        SimulationManager.step(steps=2)
        ee_final = ik.fk(q_cur)

        show_orange_dist = (cf_type == "cf_orange_distractor")
        show_purple = (cf_type == "cf_unseen_tool_held" and (sd % 2 == 0))
        show_green = (cf_type == "cf_unseen_tool_held" and (sd % 2 == 1))
        set_vis("/World/OrangeDistractor", show_orange_dist)
        set_vis("/World/UnseenToolPurple", show_purple)
        set_vis("/World/UnseenToolGreen", show_green)
        if show_orange_dist:
            dx_dist = float(rng.uniform(0.32, 0.68))
            dy_dist = float(rng.uniform(-1.32, -1.18))
            orange_distractor.set_world_poses(positions=np.array([[dx_dist, dy_dist, 0.098]], dtype=np.float32))

        frame_names = []
        q_h = axis_to_quat_wxyz(axis).astype(np.float32).reshape(1, 4)
        for fi, ts in enumerate(times):
            r_cur = red_p0 + v_belt * ts
            b_cur = blue_p0 + v_belt * ts
            spheres["red"].set_world_poses(positions=r_cur.astype(np.float32).reshape(1, 3))
            spheres["blue"].set_world_poses(positions=b_cur.astype(np.float32).reshape(1, 3))
            hp_arr = np.asarray(h_positions[fi], dtype=float)
            hand.set_world_poses(positions=hp_arr.astype(np.float32).reshape(1, 3), orientations=q_h)
            tip_p = (hp_arr + axis * (0.5 * float(hcfg["length"]) + 0.032)).astype(np.float32).reshape(1, 3)
            if show_purple:
                purple_tool.set_world_poses(positions=tip_p, orientations=q_h)
            if show_green:
                green_tool.set_world_poses(positions=tip_p, orientations=q_h)
            app.update()
            rep.orchestrator.step(rt_subframes=1)
            rgba = rgb_ann.get_data()
            if rgba is None or getattr(rgba, "size", 0) == 0:
                app.update()
                rgba = rgb_ann.get_data()
            img = Image.fromarray(np.asarray(rgba)[:, :, :3].astype(np.uint8), mode="RGB").resize((384, 288), Image.Resampling.BILINEAR)
            fn = f"{sid}_f{fi}.png"
            img.save(str(img_dir / fn), optimize=True)
            frame_names.append(fn)

        records.append({
            "sample_id": sid,
            "source_group": gid,
            "cf_type": cf_type,
            "label": label,
            "directive_mode": directive_mode,
            "directive_text": directive_text,
            "times_s": times,
            "human_positions": h_positions,
            "target_a": (red_p0 + v_belt * t_dec).tolist(),
            "target_b": (blue_p0 + v_belt * t_dec).tolist(),
            "task_target": task_target,
            "robot_tcp": ee_final.tolist(),
            "has_robot_target": True,
            "carrying_confirmed": False,
            "human_available": True,  # NO oracle flag!
            "human_visually_busy": (cf_type == "cf_unseen_tool_held"),
            "target_owner": "robot",
            "frames": frame_names,
        })
        if (ci + 1) % 20 == 0:
            print(f"  [ISAAC-CF80] Rendered {ci + 1}/80 clips ({time.perf_counter() - t0:.1f}s)...", flush=True)

    (out_dir / "dataset_cf80.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[ISAAC-CF80] Finished 80 counterfactual clips in {time.perf_counter() - t0:.1f}s!", flush=True)
    app.close()


if __name__ == "__main__":
    main()
