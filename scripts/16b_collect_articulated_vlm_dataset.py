"""Stage 1: Collect Clean Articulated-Hand + Diverse-Tool Dataset in Real Isaac Sim 6.0.1 (Headless).

Generates:
  - Train set: 160 balanced clips (40 per class: continue, carry, wait, delegate), 1 current RGB frame (384x384)
    + synchronized 17-D strictly observable co-moving kinematic history.
    * Uses ONLY the 3 TRAIN tools ('wrench', 'screwdriver', 'mallet') for tool-holding 'wait' clips
    * Includes tabletop distractor tools on 'delegate' clips so SmolVLM2 cannot cheat by tool color alone!
    * Includes verbal 'forbid_delegation' directive clips ('wait')
  - Unseen Test set: 40 clips testing ZERO-SHOT generalization on the 2 UNSEEN tools ('caliper_green', 'scanner_purple'),
    tabletop distractors, hesitation, and verbal directives.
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
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.articulated_human_usd import ArticulatedHumanHandRig, TRAIN_TOOLS, UNSEEN_TOOLS
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    eval_moving_human,
    sample_moving_scenario,
)

OUT_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop" / "dataset"


def solve_ik_pose(ik: JakaURDFKinematics, q_seed: np.ndarray, target_ee: np.ndarray, rcfg: dict, self_cfg: dict, iters: int = 70) -> np.ndarray:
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


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "train_imgs").mkdir(exist_ok=True)
    (OUT_DIR / "test_imgs").mkdir(exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, tcfg, hcfg, self_cfg = cfg["robot"], cfg["task"], cfg["human_obstacle"], cfg["robot"]["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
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
    app = SimulationApp({"headless": True, "extra_args": extra}, experience=r"D:\isaacsim\apps\isaacsim.exp.full.kit")

    import isaacsim.core.experimental.utils.stage as su
    from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdLux, UsdPhysics, PhysxSchema
    import omni.timeline
    import omni.replicator.core as rep
    from PIL import Image

    su.create_new_stage()
    stage = su.get_current_stage(backend="usd")
    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateAngleAttr(0.5)
    light.CreateIntensityAttr(2400.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(450.0)

    # Workstation geometry
    Cube("/World/Table", sizes=[1.0], positions=[[0.35, -1.04, 0.045]], scales=[[1.64, 0.82, 0.03]], colors="#e2e8f0")
    Cube("/World/Conveyor", sizes=[1.0], positions=[[0.38, -1.02, 0.115]], scales=[[1.35, 0.16, 0.035]], colors="#475569")
    Cube("/World/ConveyorRailN", sizes=[1.0], positions=[[0.38, -0.936, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/ConveyorRailS", sizes=[1.0], positions=[[0.38, -1.104, 0.132]], scales=[[1.35, 0.010, 0.018]], colors="#334155")
    Cube("/World/DropZone", sizes=[1.0], positions=[[0.14, -1.19, 0.135]], scales=[[0.24, 0.20, 0.028]], colors="#10b981")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/World/JAKA"):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)

    red_ball = Sphere("/World/RedBall", radii=[0.030], positions=[[0.40, -1.02, 0.163]], colors="#ef4444")
    blue_ball = Sphere("/World/BlueBall", radii=[0.030], positions=[[0.60, -1.02, 0.163]], colors="#3b82f6")
    human_rig = ArticulatedHumanHandRig(Cube, Cylinder, Sphere)

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(8):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    cam = rep.create.camera(position=(1.12, -2.02, 1.08), look_at=(0.36, -1.08, 0.24))
    rp = rep.create.render_product(cam, (384, 384))
    rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annot.attach([rp])

    for _ in range(5):
        app.update()

    def capture_rgb(path: Path) -> None:
        for _ in range(3):
            app.update()
        data = rgb_annot.get_data()
        arr = np.asarray(data)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            Image.fromarray(arr[:, :, :3].astype(np.uint8)).save(path, quality=92)

    def build_sample(
        split: str,
        idx: int,
        label: str,
        scen: str,
        seed: int,
        *,
        held_tool: str | None = None,
        table_tool: str | None = None,
        directive: str = "allow",
        belt_speed: float = 0.040,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed * 97 + idx)
        targets, hspec = sample_moving_scenario(scen, seed, wp_off, conveyor_speed=belt_speed)
        t_eval = float(rng.uniform(1.5, 2.3)) if label == "delegate_to_human" else float(rng.uniform(1.3, 2.7))
        if label == "carry_to_place":
            t_eval = float(rng.uniform(1.0, 2.0))
        if label == "continue_robot_grasp":
            t_eval = float(rng.uniform(0.9, 1.6))

        # Build 0.8s history strictly causally
        hist_t = [t_eval - 0.8 + k * 0.05 for k in range(17)]
        hist_hc = [eval_moving_human(hspec, ts, dt)[0] for ts in hist_t]
        h_now = hist_hc[-1]

        r_pos0, r_vel = targets["red"][1], targets["red"][2]
        b_pos0, b_vel = targets["blue"][1], targets["blue"][2]
        r_now = r_pos0 + r_vel * t_eval
        b_now = b_pos0 + b_vel * t_eval

        carrying = (label == "carry_to_place")
        if carrying:
            ee_goal = np.array([float(rng.uniform(0.16, 0.34)), float(rng.uniform(-1.18, -1.04)), float(rng.uniform(0.28, 0.36))])
            q_pose = solve_ik_pose(ik, init_q, ee_goal, rcfg, self_cfg, iters=60)
            ee_now = ik.fk(q_pose)
            r_now = ee_now - np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        else:
            ee_goal = r_now + np.array([float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.06, 0.06)), float(rng.uniform(0.14, 0.24))])
            q_pose = solve_ik_pose(ik, init_q, ee_goal, rcfg, self_cfg, iters=60)
            ee_now = ik.fk(q_pose)

        robot.set_dof_positions(np.asarray(q_pose, dtype=np.float32).reshape(1, -1), dof_indices=dof_indices)
        red_ball.set_world_poses(positions=[r_now.tolist()])
        blue_ball.set_world_poses(positions=[b_now.tolist()])
        tbl_pos = np.array([float(rng.uniform(0.55, 0.72)), -1.24, 0.070]) if table_tool else None
        human_rig.update(h_now, hspec.axis, held_tool=held_tool, table_tool=table_tool, table_tool_pos=tbl_pos)

        img_name = f"{split}_{idx:03d}_{label}.jpg"
        img_path = OUT_DIR / f"{split}_imgs" / img_name
        capture_rgb(img_path)

        return {
            "sample_id": f"{split}_{idx:03d}",
            "split": split,
            "label": label,
            "scenario": scen,
            "seed": seed,
            "held_tool": held_tool,
            "table_tool": table_tool,
            "directive": directive,
            "image_rel": f"{split}_imgs/{img_name}",
            "times_s": [round(x, 4) for x in hist_t],
            "human_positions": [p.tolist() for p in hist_hc],
            "target_a": r_now.tolist(),
            "target_b": b_now.tolist(),
            "target_vel": r_vel.tolist(),
            "other_vel": b_vel.tolist(),
            "task_target": "red",
            "robot_tcp": ee_now.tolist(),
            "has_robot_target": True,
            "carrying_confirmed": carrying,
            "target_owner": "robot",
        }

    train_rows: list[dict[str, Any]] = []
    # 40 per class = 160 balanced train clips (using ONLY TRAIN_TOOLS!)
    idx = 0
    for i in range(40):
        # 1. continue_robot_grasp (human far or reaching blue ball while robot grabs red)
        sc = "human_grasp_other" if (i % 2 == 0) else "clear_moving"
        tt = TRAIN_TOOLS[i % len(TRAIN_TOOLS)] if (i % 3 == 0) else None
        train_rows.append(build_sample("train", idx, "continue_robot_grasp", sc, 50000 + i, table_tool=tt, belt_speed=0.03 + 0.01 * (i % 4)))
        idx += 1
    for i in range(40):
        # 2. carry_to_place
        sc = "transient_crossing" if (i % 2 == 0) else "hesitate_withdraw"
        train_rows.append(build_sample("train", idx, "carry_to_place", sc, 51000 + i, belt_speed=0.03 + 0.01 * (i % 4)))
        idx += 1
    for i in range(40):
        # 3. wait_for_target: 16 held TRAIN tools + 12 hesitate/withdraw + 12 verbal forbid_delegation!
        if i < 16:
            train_rows.append(build_sample("train", idx, "wait_for_target", "human_grasp_same", 52000 + i, held_tool=TRAIN_TOOLS[i % len(TRAIN_TOOLS)], belt_speed=0.04))
        elif i < 28:
            train_rows.append(build_sample("train", idx, "wait_for_target", "hesitate_withdraw", 52000 + i, belt_speed=0.04))
        else:
            train_rows.append(build_sample("train", idx, "wait_for_target", "human_grasp_same", 52000 + i, directive="forbid", belt_speed=0.04))
        idx += 1
    for i in range(40):
        # 4. delegate_to_human: empty hand reaching red (half have TABLETOP distractor tools!)
        tt = TRAIN_TOOLS[i % len(TRAIN_TOOLS)] if (i % 2 == 0) else None
        train_rows.append(build_sample("train", idx, "delegate_to_human", "human_grasp_same", 53000 + i, table_tool=tt, belt_speed=0.03 + 0.01 * (i % 4)))
        idx += 1

    # 40 Held-Out Unseen-Tool & Distractor Test Clips (ZERO overlap with training seeds or tools!)
    test_rows: list[dict[str, Any]] = []
    tidx = 0
    for i in range(12):
        # Unseen held tools -> MUST predict wait_for_target!
        test_rows.append(build_sample("test", tidx, "wait_for_target", "human_grasp_same", 61000 + i, held_tool=UNSEEN_TOOLS[i % len(UNSEEN_TOOLS)], belt_speed=0.05))
        tidx += 1
    for i in range(12):
        # Empty hand + UNSEEN tabletop distractor tool -> MUST predict delegate_to_human!
        test_rows.append(build_sample("test", tidx, "delegate_to_human", "human_grasp_same", 62000 + i, table_tool=UNSEEN_TOOLS[i % len(UNSEEN_TOOLS)], belt_speed=0.05))
        tidx += 1
    for i in range(8):
        # Verbal forbid_delegation -> MUST predict wait_for_target!
        test_rows.append(build_sample("test", tidx, "wait_for_target", "human_grasp_same", 63000 + i, directive="forbid", belt_speed=0.05))
        tidx += 1
    for i in range(8):
        # Continue robot grasp / carry
        lbl = "continue_robot_grasp" if i < 4 else "carry_to_place"
        test_rows.append(build_sample("test", tidx, lbl, "human_grasp_other", 64000 + i, belt_speed=0.05))
        tidx += 1

    (OUT_DIR / "train_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows), encoding="utf-8")
    (OUT_DIR / "test_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows), encoding="utf-8")
    print(f"[DONE] Rendered 160 train + 40 unseen-tool test clips in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
