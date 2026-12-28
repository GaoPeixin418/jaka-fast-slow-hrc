r"""Automated 6-Scenario Showcase Recorder INSIDE Real NVIDIA Isaac Sim 6.0.1!

Records 6 distinct HRC scenarios using:
  - Real JAKA ZU7 USD + Gravity-Enabled 60 Hz Pure-PD PhysX (ZERO runtime set_dof_positions)
  - Real Trained Residual PPO Fast Policy (residual_ppo_fast_actor_v2.npz)
  - Real 0.85 s Predictive Active-Retreat Safety Shield
  - Real Trained 18-D Historical Slow-System Ensemble (intent_slow_state_only_v1.npz)
  - Real RSAS Ownership Automaton & Authority Shield

Saves 15 FPS RTX RGB frames (720x540) + full per-frame telemetry JSON to:
  D:\jaka_vla_paper\demos\isaac_6scenarios_showcase\raw\
Then `12b_compose_showcase_videos.py` composites crisp Chinese HUDs & exports H.264 MP4s.
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
OUT_RAW = ROOT / "demos" / "isaac_6scenarios_showcase" / "raw"
sys.path.insert(0, str(ROOT / "src"))

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import omni.replicator.core as rep
import omni.timeline
from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.experimental.utils.stage as su
from PIL import Image
from pxr import PhysxSchema, UsdLux, UsdPhysics

from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    LABEL_TO_IDX,
    TemporalCommitmentFilter,
    extract_causal_state_18d,
    load_ensemble_bundle,
    predict_ensemble_proba,
)
from paper_hrc.kinematics import JakaURDFKinematics
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    _build_obs_row_for_slow_model,
    _compute_causal_feats_from_history,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)


def eval_wps(wps: list[tuple[float, np.ndarray]], t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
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


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "01_fast_only_compete",
        "title": "场景 1（对照组）：去掉慢系统 · 仅靠被动避障",
        "subtitle": "人手伸向红球时，机械臂虽不撞人但绝不让权，持续拉锯抢球",
        "mode": "fast_only",
        "belt_speed": 0.022,
        "duration_s": 8.0,
        "human_available": True,
        "prohibit": False,
        "auto_accept": False,
        "unsolicited_grasp": False,
        "abort_at_s": None,
        "wps": [
            (0.0, np.array([0.48, -1.42, 0.34])),
            (0.6, np.array([0.48, -1.42, 0.34])),
            (2.0, np.array([0.46, -1.03, 0.21])),
            (4.8, np.array([0.42, -1.03, 0.21])),
            (6.5, np.array([0.44, -1.42, 0.34])),
            (9.0, np.array([0.44, -1.42, 0.34])),
        ],
    },
    {
        "id": "02_active_delegation_handover",
        "title": "场景 2（核心亮点）：主动语义委派与人机并行分工",
        "subtitle": "人手伸向红球 → 慢系统识别接管意图 → RSAS 委派让权，机械臂转抓蓝球",
        "mode": "full",
        "belt_speed": 0.022,
        "duration_s": 10.5,
        "human_available": True,
        "prohibit": False,
        "auto_accept": True,
        "unsolicited_grasp": False,
        "abort_at_s": None,
        "wps": [
            (0.0, np.array([0.50, -1.44, 0.34])),
            (0.4, np.array([0.50, -1.44, 0.34])),
            (2.2, np.array([0.47, -1.01, 0.16])),
            (2.8, np.array([0.46, -1.01, 0.22])),
            (4.8, np.array([0.14, -1.20, 0.20])),
            (6.2, np.array([0.36, -1.44, 0.36])),
            (11.0, np.array([0.36, -1.44, 0.36])),
        ],
    },
    {
        "id": "03_hesitate_and_crossing",
        "title": "场景 3（核心亮点）：短暂横穿与犹豫撤回不乱委派",
        "subtitle": "人手靠近红球停顿后撤回 → 机械臂先保守等待，撤离后无缝恢复抓取",
        "mode": "full",
        "belt_speed": 0.022,
        "duration_s": 9.5,
        "human_available": True,
        "prohibit": False,
        "auto_accept": False,
        "unsolicited_grasp": False,
        "abort_at_s": None,
        "wps": [
            (0.0, np.array([0.34, -1.44, 0.34])),
            (0.5, np.array([0.34, -1.44, 0.34])),
            (1.6, np.array([0.47, -1.10, 0.24])),
            (2.2, np.array([0.54, -1.16, 0.28])),
            (3.3, np.array([0.56, -1.46, 0.38])),
            (10.0, np.array([0.56, -1.46, 0.38])),
        ],
    },
    {
        "id": "04_highspeed_lunge_retreat",
        "title": "场景 4（核心亮点）：0.90 m/s 高速突袭 · 预测主动外撤",
        "subtitle": "机械臂下探抓球瞬间遭遇高速迎面闯入 → 0.85s 预测安全盾触发主动外撤，0 碰撞",
        "mode": "full",
        "belt_speed": 0.022,
        "duration_s": 8.5,
        "human_available": True,
        "prohibit": True,  # focus on pure physical evasion during robot grasp
        "auto_accept": False,
        "unsolicited_grasp": False,
        "abort_at_s": None,
        "wps": [
            (0.0, np.array([0.48, -1.48, 0.42])),
            (1.5, np.array([0.48, -1.48, 0.42])),
            (1.98, np.array([0.45, -1.03, 0.24])),
            (2.65, np.array([0.45, -1.03, 0.24])),
            (3.6, np.array([0.48, -1.48, 0.42])),
            (9.0, np.array([0.48, -1.48, 0.42])),
        ],
    },
    {
        "id": "05_rsas_post_grasp_quarantine",
        "title": "场景 5（核心亮点）：RSAS 抓后取消物理隔离与安全恢复",
        "subtitle": "人手抓起红球后突发放弃 → 触发 0.14m 隔离锁定机械臂，撤手清场后安全补抓",
        "mode": "full",
        "belt_speed": 0.018,
        "duration_s": 10.5,
        "human_available": True,
        "prohibit": False,
        "auto_accept": True,
        "unsolicited_grasp": True,
        "abort_at_s": 2.9,
        "wps": [
            (0.0, np.array([0.50, -1.40, 0.32])),
            (1.6, np.array([0.49, -1.01, 0.16])),
            (2.9, np.array([0.49, -1.01, 0.24])),  # holds ball, then cancels at 2.9s!
            (4.5, np.array([0.49, -1.05, 0.24])),  # lingers inside 0.14m quarantine!
            (5.6, np.array([0.49, -1.44, 0.36])),  # pulls clear > 0.14m -> quarantine releases!
            (11.0, np.array([0.49, -1.44, 0.36])),
        ],
    },
    {
        "id": "06_tool_busy_and_prohibit",
        "title": "场景 6（核心亮点）：手持工具忙碌 + 禁止委派权限拦截",
        "subtitle": "操作员手持橙色工具靠近红球 → RSAS 拦截委派，机械臂柔性绕避并坚持自主抓放",
        "mode": "full",
        "belt_speed": 0.022,
        "duration_s": 9.5,
        "human_available": False,  # holding orange tool!
        "prohibit": True,
        "auto_accept": False,
        "unsolicited_grasp": False,
        "abort_at_s": None,
        "wps": [
            (0.0, np.array([0.48, -1.44, 0.34])),
            (0.6, np.array([0.48, -1.44, 0.34])),
            (2.0, np.array([0.46, -1.08, 0.24])),
            (3.6, np.array([0.42, -1.10, 0.26])),
            (4.8, np.array([0.46, -1.44, 0.36])),
            (10.0, np.array([0.46, -1.44, 0.36])),
        ],
    },
]


def main() -> None:
    t_wall0 = time.perf_counter()
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, scfg, tcfg, hcfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"]
    self_cfg = rcfg["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
    u_max = float(scfg["max_action_norm"])

    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    place_pos = np.array([0.14, -1.19, 0.245], float)
    pre_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)
    h_radius = float(hcfg["radius"])
    h_length = float(hcfg["length"])
    h_axis = np.asarray(hcfg["nominal_axis"], float)
    h_axis /= max(float(np.linalg.norm(h_axis)), 1e-9)

    s_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
    actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")
    slow_bundle = load_ensemble_bundle(ROOT / "models" / "intent_slow_state_only_v1.npz")

    init_q = home_q.copy()
    for _ in range(120):
        init_q, _, _ = ik.step_ik(
            init_q, reset_pos, posture_center=home_q, posture_gain=0.40,
            target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
            tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
            orientation_weight=float(rcfg["ik_orientation_weight"]),
            self_soft_margin=float(self_cfg["soft_margin_m"]),
            self_hard_margin=float(self_cfg["hard_margin_m"]),
        )

    # Build Isaac Sim 6.0.1 Scene with Real Gravity-Enabled Pure-PD PhysX
    su.create_new_stage()
    stage = su.get_current_stage()
    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateAngleAttr(0.5)
    light.CreateIntensityAttr(2300.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(420.0)

    Cube("/World/Table", sizes=[1.0], positions=[[0.32, -1.00, 0.03]], scales=[[1.6, 1.0, 0.06]], colors="#e2e8f0")
    Cube("/World/Belt", sizes=[1.0], positions=[[0.38, -1.02, 0.10]], scales=[[1.20, 0.16, 0.06]], colors="#94a3b8")
    Cube("/World/SharedDropZone", sizes=[1.0], positions=[[0.14, -1.20, 0.14]], scales=[[0.26, 0.22, 0.032]], colors="#10b981")

    su.add_reference_to_stage(usd_path=cfg["assets"]["usd_path"], path="/World/JAKA")
    XformPrim("/World/JAKA", positions=[rcfg["base_position"]], reset_xform_op_properties=True)
    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if p_str.startswith("/World/JAKA"):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
            if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                drv = UsdPhysics.DriveAPI.Get(prim, "angular")
                drv.GetStiffnessAttr().Set(2.0e4)
                drv.GetDampingAttr().Set(1.2e3)

    red_prim = Sphere("/World/RedBall", radii=[0.032], positions=[[0.52, -1.01, 0.153]], colors="#ef4444")
    blue_prim = Sphere("/World/BlueBall", radii=[0.032], positions=[[0.66, -1.03, 0.153]], colors="#3b82f6")
    hand_prim = Cylinder("/World/HumanArm", radii=[h_radius], heights=[h_length], axes=["Y"], positions=[[0.48, -1.52, 0.34]], colors="#facc15")
    tool_prim = Cube("/World/ToolProp", sizes=[1.0], positions=[[0.48, -1.40, -5.0]], scales=[[0.038, 0.15, 0.038]], colors="#f97316")

    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    omni.timeline.get_timeline_interface().play()
    for _ in range(8):
        SimulationManager.step(steps=1)
        app.update()

    robot = Articulation("/World/JAKA/Geometry")
    dof_indices = robot.get_dof_indices(rcfg["joint_names"]).numpy().tolist()

    cam = rep.create.camera(position=(1.48, -2.18, 1.28), look_at=(0.34, -1.06, 0.28))
    rp = rep.create.render_product(cam, (720, 540))
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach(rp)
    for _ in range(5):
        app.update()

    def reset_robot_once(q0: np.ndarray) -> np.ndarray:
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

    manifest = []
    for sc in SCENARIOS:
        sc_dir = OUT_RAW / sc["id"]
        sc_dir.mkdir(parents=True, exist_ok=True)
        print(f"[REC] Recording {sc['id']} ({sc['duration_s']}s) ...", flush=True)

        q = reset_robot_once(init_q)
        ee = ik.fk(q)
        prev_ee, prev_vel, prev_acc = ee.copy(), np.zeros(3), np.zeros(3)
        prev_res = np.zeros(3)
        shield = PredictiveSafetyShield(s_cfg)
        flt = TemporalCommitmentFilter()
        rsas = RuntimeSemanticAuthorityShield(
            delegate_min_confidence=0.72, max_entropy=0.62, min_reliability=0.25,
            max_result_age_s=0.80, delegate_confirm_count=2,
        )
        auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=np.array([0.14, -1.20, 0.19], float), drop_radius_m=0.075,
            offer_expiry_s=2.0, reserved_lease_s=4.5, abort_clear_radius_m=0.14, human_grasp_radius_m=0.10,
        )
        dir_ver = 2 if sc["prohibit"] else 1
        rsas.on_directive_change(dir_ver, prohibit_delegation=sc["prohibit"])
        auto.apply_directive_change(new_directive_version=dir_ver, prohibit_delegation=sc["prohibit"], t=0.0, human_available=sc["human_available"])

        vel_b = np.array([-sc["belt_speed"], 0.0, 0.0], float)
        auto.add_target("red", "red", np.array([0.52, -1.01, 0.153], float), vel_b)
        auto.add_target("blue", "blue", np.array([0.66, -1.03, 0.153], float), vel_b)

        active_tid: str | None = "red"
        carried_tid: str | None = None
        stage_name = "pre_grasp"
        hist_t: deque[float] = deque(maxlen=90)
        hist_hc: deque[np.ndarray] = deque(maxlen=90)
        hist_wp: deque[np.ndarray] = deque(maxlen=90)
        pending_props: list[tuple[float, SemanticProposal]] = []
        latest_prop: SemanticProposal | None = None
        next_slow_t = 0.0
        abort_done = False

        last_probs = [0.85, 0.05, 0.05, 0.05]
        last_conf, last_ent, last_streak = 0.85, 0.25, 0
        last_auth_act, last_auth_reason = "continue_robot_grasp", "init"
        events: deque[dict[str, Any]] = deque(maxlen=8)
        collisions = 0
        robot_done = 0
        human_done = 0
        frames_meta = []
        frame_idx = 0

        total_steps = int(round(sc["duration_s"] / dt))
        for step in range(total_steps):
            t = step * dt
            h_wp, h_vel = eval_wps(sc["wps"], t, dt)
            h_pos = h_wp - wp_off
            hand_prim.set_world_poses(positions=np.array([h_pos], dtype=np.float32))
            t_prop_pos = h_wp + np.array([0.0, 0.04, 0.03]) if not sc["human_available"] else np.array([0.42, -1.36, -5.0])
            tool_prim.set_world_poses(positions=np.array([t_prop_pos], dtype=np.float32))

            obs_h = ObstacleState(h_pos, h_vel, h_radius, h_length, h_axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())
            hist_wp.append(h_wp.copy())

            # Scripted human interactions
            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending" and sc["auto_accept"] and sc["human_available"] and not sc["prohibit"]:
                    if auto.human_accept(tid, t, True):
                        events.appendleft({"t": round(t, 2), "msg": f"操作员接受 {tid} 球委派 → human_reserved", "lv": "good"})
                if rec.phase == "human_reserved":
                    if auto.human_try_attach(tid, t, h_wp, sc["human_available"], allow_unsolicited=False):
                        events.appendleft({"t": round(t, 2), "msg": f"操作员接管抓起 {tid} 球！", "lv": "good"})
                elif sc["unsolicited_grasp"] and rec.phase == "on_table" and tid == "red" and not abort_done:
                    if auto.human_try_attach(tid, t, h_wp, sc["human_available"], allow_unsolicited=True):
                        events.appendleft({"t": round(t, 2), "msg": "操作员主动抓起 red 球", "lv": "good"})
                if sc["abort_at_s"] is not None and not abort_done and t >= sc["abort_at_s"] and rec.phase == "human_attached":
                    if auto.human_cancel(tid, t, reason="post_grasp_abort"):
                        abort_done = True
                        events.appendleft({"t": round(t, 2), "msg": "抓后突发取消！触发 0.14m RSAS 隔离锁死", "lv": "danger"})

            if carried_tid is None:
                avail = auto.available_robot_targets()
                if active_tid is not None:
                    rc = auto.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail_sorted = sorted(avail, key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_tid = avail_sorted[0].target_id
                    auto.bump_epoch_on_rebind(active_tid, t)
                    if stage_name in {"search", "waiting_after_delegation"}:
                        stage_name = "pre_grasp"

            still_p = []
            for arr_t, prop in pending_props:
                if t >= arr_t - 1e-9:
                    latest_prop = prop
                else:
                    still_p.append((arr_t, prop))
            pending_props = still_p

            if sc["mode"] != "fast_only" and t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                red_p = auto.targets["red"].position
                blue_p = auto.targets["blue"].position
                t_pos = cur_rec.position if cur_rec is not None else reset_pos
                o_recs = [r for k, r in auto.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = o_recs[0].position if o_recs else None
                feats = _compute_causal_feats_from_history(list(hist_t), list(hist_wp), t_pos, o_pos, ee, horizon_s=0.8)
                obs_row = _build_obs_row_for_slow_model(
                    list(hist_t), list(hist_hc), red_p, blue_p, active_tid, ee,
                    has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    carrying=(carried_tid is not None), human_available=sc["human_available"],
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                )
                s18 = extract_causal_state_18d(obs_row)[None, :]
                probs = predict_ensemble_proba(slow_bundle, s18, None)[0]
                fout = flt.step(
                    probs, target_id=active_tid, target_owner=(cur_rec.owner if cur_rec else "none"),
                    human_available=sc["human_available"], carrying_confirmed=(carried_tid is not None),
                    has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
                )
                raw_act = fout.filtered_action
                conf = float(fout.belief[LABEL_TO_IDX[raw_act]])
                ent = float(fout.entropy_norm)
                last_probs = [round(float(x), 4) for x in fout.belief]
                last_conf, last_ent = conf, ent
                prop = SemanticProposal(
                    raw_action=raw_act, confidence=conf, entropy=ent, result_time_s=t,
                    target_id=active_tid, epoch_id=cur_ep, reliability=0.92, abstained=False, directive_version=dir_ver,
                )
                pending_props.append((t + 0.16, prop))
                next_slow_t = t + 0.16

            cur_rec = auto.targets.get(active_tid) if active_tid else None
            if sc["mode"] == "fast_only":
                auth_act = "carry_to_place" if carried_tid else ("continue_robot_grasp" if (cur_rec and cur_rec.phase == "on_table") else "wait_for_target")
                last_auth_act, last_auth_reason, last_streak = auth_act, "fast_only (无慢系统)", 0
            else:
                prop_use = latest_prop or SemanticProposal(
                    raw_action="continue_robot_grasp", confidence=0.9, entropy=0.2, result_time_s=t,
                    target_id=active_tid, epoch_id=(cur_rec.epoch_id if cur_rec else 1), directive_version=dir_ver,
                )
                dec = rsas.authorize(
                    proposal=prop_use, now_s=t, current_target_id=active_tid,
                    current_epoch_id=(cur_rec.epoch_id if cur_rec else -1),
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                    target_phase=(cur_rec.phase if cur_rec else "missed"),
                    carrying_confirmed=(carried_tid is not None), human_available=sc["human_available"],
                    current_directive_version=dir_ver, cache_refilling=False,
                )
                auth_act = dec.authorized_action
                last_auth_act, last_auth_reason, last_streak = auth_act, dec.reason, dec.confirm_streak
                if auth_act == "delegate_to_human" and active_tid is not None:
                    if auto.propose_delegation(active_tid, t, sc["human_available"], directive_version=dir_ver):
                        events.appendleft({"t": round(t, 2), "msg": f"RSAS 授权主动委派 {active_tid} 球！", "lv": "good"})
                        stage_name = "waiting_after_delegation"

            desired_delta = np.zeros(3, float)
            goal_pos = reset_pos.copy()
            hold_tid: str | None = None

            if carried_tid is not None:
                stage_name = "place"
                goal_pos = place_pos.copy()
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if float(np.linalg.norm(vec[:2])) <= 0.045 and abs(float(vec[2])) <= 0.040:
                    auto.robot_complete(carried_tid, t, place_pos=place_pos)
                    robot_done += 1
                    events.appendleft({"t": round(t, 2), "msg": f"机械臂投放 {carried_tid} 球入仓！", "lv": "good"})
                    carried_tid, active_tid, stage_name = None, None, "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
            elif auth_act in {"wait_for_target", "delegate_to_human"} or active_tid is None:
                goal_pos = reset_pos.copy()
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist > float(rcfg["wait_pose_tolerance_m"]):
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
            elif stage_name == "reset":
                goal_pos = reset_pos.copy()
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage_name = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
            else:
                rec = auto.targets[active_tid]
                if stage_name not in {"pre_grasp", "descend"}:
                    stage_name = "pre_grasp"
                if stage_name == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + pre_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage_name = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)
                if stage_name == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if (
                        dist <= float(tcfg["grasp_tolerance_m"])
                        and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"])
                        and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"])
                    ):
                        if auto.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage_name = "place"
                            events.appendleft({"t": round(t, 2), "msg": f"机械臂抓起 {carried_tid} 球 → 搬运", "lv": "info"})
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, u_max)

            if stage_name in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = shield.robot_human_clearance(ik, q, obs_h)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obs_h.length, obs_h.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obs_h,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage_name,
                    prev_action=prev_res, pred_horizon_s=s_cfg.prediction_horizon_s,
                )
                act_rl = actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > u_max:
                    u_cand = u_cand * (u_max / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3)

            link_pts = ik.link_positions(q)
            s_dec = shield.filter_cartesian(u_cand, ee, obs_h, dt, robot_probe_points=link_pts[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage_name, 1.0))
            q_ik, _, _ = ik.step_ik(
                q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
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
            q_cmd, jtag, _, _ = shield.verify_joint_step(ik, q, q_ik, obs_h, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))

            # PURE PD PHYSX STEP (ZERO set_dof_positions)
            robot.set_dof_position_targets([float(x) for x in q_cmd], dof_indices=dof_indices)
            SimulationManager.step(steps=2)
            app.update()
            q = robot.get_dof_positions(dof_indices=dof_indices).numpy().reshape(-1).astype(float)
            pd_err_rad = float(np.linalg.norm(q - q_cmd))
            ee = ik.fk(q)
            pd_err_mm = float(np.linalg.norm(ee - ik.fk(q_cmd)) * 1000.0)

            h_clr = float(shield.robot_human_clearance(ik, q, obs_h))
            if h_clr <= 0.0:
                collisions += 1
            vel = (ee - prev_ee) / dt
            acc = (vel - prev_vel) / dt
            jerk = float(np.linalg.norm((acc - prev_acc) / dt)) if step >= 2 else 0.0
            prev_ee, prev_vel, prev_acc = ee.copy(), vel, acc

            prev_p = {k: v.phase for k, v in auto.targets.items()}
            auto.tick(t=t, dt=dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=carry_off, conveyor_exit_x=-0.16, hold_target_id=hold_tid)
            for tid, rec in auto.targets.items():
                if prev_p.get(tid) != rec.phase:
                    if rec.phase == "human_completed":
                        human_done += 1
                        events.appendleft({"t": round(t, 2), "msg": f"操作员将 {tid} 球投入放置区！", "lv": "good"})
                    elif prev_p.get(tid) == "human_abort_recovery" and rec.phase == "on_table":
                        events.appendleft({"t": round(t, 2), "msg": f"人手撤离 ≥0.14m，{tid} 球解除隔离！", "lv": "good"})

            for tid, prim in (("red", red_prim), ("blue", blue_prim)):
                rec = auto.targets.get(tid)
                pos = np.array([0.14, -1.20, -5.0], np.float32) if (rec is None or rec.phase in {"robot_completed", "human_completed", "missed"}) else np.asarray(rec.position, np.float32)
                prim.set_world_poses(positions=np.array([pos], dtype=np.float32))

            # Capture RTX frame at 15 FPS (every 2 steps)
            if step % 2 == 0:
                rep.orchestrator.step(rt_subframes=1)
                app.update()
                rgba = rgb_ann.get_data()
                fname = f"f_{frame_idx:04d}.jpg"
                if rgba is not None and getattr(rgba, "size", 0) > 0:
                    arr = np.asarray(rgba)
                    if arr.ndim == 3 and arr.shape[-1] >= 3:
                        Image.fromarray(arr[:, :, :3].astype(np.uint8)).save(sc_dir / fname, quality=92)
                frames_meta.append({
                    "file": fname,
                    "t": round(t, 2),
                    "mode": sc["mode"],
                    "human_available": sc["human_available"],
                    "prohibit": sc["prohibit"],
                    "dir_ver": dir_ver,
                    "probs": last_probs,
                    "conf": round(last_conf, 2),
                    "ent": round(last_ent, 2),
                    "auth_act": last_auth_act,
                    "auth_reason": last_auth_reason,
                    "streak": last_streak,
                    "h_clr": round(h_clr, 3),
                    "pd_err_rad": round(pd_err_rad, 4),
                    "pd_err_mm": round(pd_err_mm, 1),
                    "retreat": bool(s_dec.retreat_active),
                    "shield_tag": s_dec.intervention if jtag == "none" else f"{s_dec.intervention}+{jtag}",
                    "jerk": round(jerk, 1),
                    "collisions": collisions,
                    "robot_done": robot_done,
                    "human_done": human_done,
                    "red": f"{auto.targets['red'].owner} · {auto.targets['red'].phase} · e{auto.targets['red'].epoch_id}",
                    "blue": f"{auto.targets['blue'].owner} · {auto.targets['blue'].phase} · e{auto.targets['blue'].epoch_id}",
                    "events": list(events)[:5],
                })
                frame_idx += 1

        meta_path = sc_dir / "telemetry.json"
        meta_path.write_text(json.dumps({
            "id": sc["id"], "title": sc["title"], "subtitle": sc["subtitle"],
            "fps": 15, "n_frames": len(frames_meta), "collisions": collisions,
            "robot_done": robot_done, "human_done": human_done, "frames": frames_meta,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest.append({"id": sc["id"], "title": sc["title"], "subtitle": sc["subtitle"], "n_frames": len(frames_meta), "collisions": collisions, "robot_done": robot_done, "human_done": human_done})
        print(f"  -> {sc['id']}: {len(frames_meta)} frames, col={collisions}, R={robot_done}, H={human_done}", flush=True)

    (OUT_RAW / "manifest.json").write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t_wall0, 2), "scenarios": manifest}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REC] ALL 6 SCENARIOS RECORDED IN {time.perf_counter() - t_wall0:.1f}s -> {OUT_RAW}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
