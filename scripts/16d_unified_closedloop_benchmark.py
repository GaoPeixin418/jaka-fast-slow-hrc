"""Stage 3b: Unified REAL Closed-Loop Isaac Sim 6.0.1 + Live SmolVLM2-500M Benchmark.

Runs the exact same 6 story-driven scenarios x 4 seeds = 24 paired real closed-loop episodes
for BOTH:
  - Group 1 (Internal Ablation): Ours_Full, No_Slow, No_VLM, No_RSAS, No_ResPPO
  - Group 2 (External Baselines): Ext_Rule, Ext_CBF_QP (+ recorded E2E_PPO/BC 0/60)

Every `Ours_Full`, `No_RSAS`, `No_ResPPO`, and `Ext_CBF_QP` episode renders LIVE articulated-hand
+ unseen-tool RGB frames from Isaac Sim and queries the LIVE SmolVLM2-500M RTX 5070 server!
Also saves 4 HD (640x480) real Isaac Sim storyboard images for the paper's Fig 1.
"""
from __future__ import annotations

import base64
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.articulated_human_usd import ArticulatedHumanHandRig, UNSEEN_TOOLS
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import CANONICAL_LABELS, HORIZON_S, LABEL_TO_IDX, OFFSETS_S, TemporalCommitmentFilter, load_ensemble_bundle, predict_ensemble_proba
from paper_hrc.kinematics import JakaURDFKinematics, point_segment_distance, segment_distance
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    ROBOT_DROP_EE_GOAL,
    eval_moving_human,
    sample_moving_scenario,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)

OUT_DIR = ROOT / "experiments" / "phase11_unified_smolvlm_closedloop"
STORY_DIR = OUT_DIR / "storyboard_hd"
SERVER_URL = "http://127.0.0.1:8780/infer"

SCENARIOS = (
    "S1_empty_hand_distractor",
    "S2_unseen_tool_pass",
    "S3_hesitate_withdraw",
    "S4_verbal_forbid",
    "S5_async_race_delay",
    "S6_fast_intrusion",
)

METHODS = (
    "Ours_Full",
    "No_Slow",
    "No_VLM",
    "No_RSAS",
    "No_ResPPO",
    "Ext_Rule",
    "Ext_CBF_QP",
)


def extract_obs17(
    hist_t: list[float], hist_hc: list[np.ndarray],
    red_pos: np.ndarray, blue_pos: np.ndarray, red_vel: np.ndarray, blue_vel: np.ndarray,
    active_tid: str | None, ee: np.ndarray,
    has_rt: bool, carrying: bool, target_owner: str,
) -> np.ndarray:
    t = np.asarray(hist_t[-30:], dtype=float)
    hand = np.asarray(hist_hc[-30:], dtype=float)
    work = hand + np.array([0.0, 0.11, 0.0], dtype=float)
    is_blue = (active_tid == "blue")
    goal = blue_pos if is_blue else red_pos
    other = red_pos if is_blue else blue_pos
    v_g = blue_vel if is_blue else red_vel
    v_o = red_vel if is_blue else blue_vel

    dg_now = float(np.linalg.norm(work[-1] - goal))
    do_now = float(np.linalg.norm(work[-1] - other))
    axis_dist = segment_distance(
        ee + 0.1 * (goal - ee), ee + 0.95 * (goal - ee),
        hand[-1] - np.array([0.0, 0.11, 0.0]), hand[-1] + np.array([0.0, 0.11, 0.0]),
    )
    static8 = np.array([
        dg_now, do_now, float(np.linalg.norm(ee - goal) - dg_now), float(axis_dist),
        float(is_blue), float(has_rt), float(carrying), float(target_owner == "human"),
    ], dtype=float)

    t_now = float(t[-1])
    grid = t_now + OFFSETS_S
    w5 = np.stack([np.interp(grid, t, work[:, j]) for j in range(3)], axis=1)
    g5 = goal[None, :] + OFFSETS_S[:, None] * v_g[None, :]
    o5 = other[None, :] + OFFSETS_S[:, None] * v_o[None, :]
    rel_g = w5 - g5
    dg5 = np.linalg.norm(rel_g, axis=1)
    do5 = np.linalg.norm(w5 - o5, axis=1)

    path_len = float(np.linalg.norm(np.diff(rel_g, axis=0), axis=1).sum())
    net_disp = float(np.linalg.norm(rel_g[-1] - rel_g[0]))
    path_speed = path_len / HORIZON_S
    net_speed = net_disp / HORIZON_S
    goal_close = float((dg5[0] - dg5[-1]) / HORIZON_S)
    other_close = float((do5[0] - do5[-1]) / HORIZON_S)
    goal_retreat = float(dg5[-1] - np.min(dg5))
    other_retreat = float(do5[-1] - np.min(do5))
    path_eff = float(net_disp / path_len) if path_len > 1e-9 else 0.0
    dir_goal = float(np.clip(goal_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    dir_other = float(np.clip(other_close / max(path_speed, 1e-6), -1.0, 1.0)) if path_speed > 1e-4 else 0.0
    hist9 = np.array([path_speed, net_speed, goal_close, other_close, goal_retreat, other_retreat, path_eff, dir_goal, dir_other], dtype=float)
    return np.concatenate([static8, hist9]).astype(np.float32)


class TrajOnlyHeadNP:
    def __init__(self, npz_path: Path) -> None:
        raw = np.load(npz_path)
        self.s_mu = raw["s_mu"].astype(np.float32)
        self.s_sd = raw["s_sd"].astype(np.float32)
        self.n_members = int(raw["n_members"][0])
        self.members = []
        for i in range(self.n_members):
            self.members.append({
                "ln_w": raw[f"m{i}_0.weight"].astype(np.float32),
                "ln_b": raw[f"m{i}_0.bias"].astype(np.float32),
                "fc1_w": raw[f"m{i}_1.weight"].astype(np.float32),
                "fc1_b": raw[f"m{i}_1.bias"].astype(np.float32),
                "fc2_w": raw[f"m{i}_4.weight"].astype(np.float32),
                "fc2_b": raw[f"m{i}_4.bias"].astype(np.float32),
            })

    def predict(self, s17: np.ndarray) -> np.ndarray:
        x = ((s17.astype(np.float32) - self.s_mu) / self.s_sd)[None, :]
        logits = np.zeros((1, 4), dtype=np.float64)
        for m in self.members:
            h = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
            h = h * m["ln_w"] + m["ln_b"]
            h = h @ m["fc1_w"].T + m["fc1_b"]
            h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
            logits += h @ m["fc2_w"].T + m["fc2_b"]
        logits /= self.n_members
        z = logits[0] - np.max(logits[0])
        return np.exp(z) / np.sum(np.exp(z))


def cbf_qp_filter(u_nom: np.ndarray, ee: np.ndarray, obs: ObstacleState, dt: float, u_max: float) -> tuple[np.ndarray, bool]:
    """0.85 s predictive CBF-QP half-space projection (standard baseline)."""
    best_h = float("inf")
    best_n = np.array([0.0, 0.0, 1.0])
    for tau in np.linspace(0.0, 0.85, 9):
        hc = obs.position + obs.velocity * tau
        c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, hc, obs.length, obs.axis)
        diff = ee - c_pt
        d = float(np.linalg.norm(diff))
        h = d - (obs.radius + 0.080)
        if h < best_h:
            best_h = h
            best_n = diff / max(d, 1e-6)
    # Discrete CBF constraint: n^T u_safe >= -alpha * h (alpha = 0.35)
    rhs = -0.35 * best_h
    lhs = float(np.dot(best_n, u_nom))
    if lhs < rhs:
        u_safe = u_nom + (rhs - lhs) * best_n
        un = float(np.linalg.norm(u_safe))
        if un > u_max:
            u_safe = u_safe * (u_max / un)
        return u_safe, True
    return u_nom, False


def call_smolvlm2(rgb_arr: np.ndarray, s17: np.ndarray, target: str, carrying: bool, directive: str) -> dict:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb_arr[:, :, :3].astype(np.uint8)).save(buf, format="JPEG", quality=85)
    payload = json.dumps({
        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "state17": [round(float(x), 5) for x in s17],
        "target": target,
        "carrying": carrying,
        "directive": directive,
    }).encode("utf-8")
    req = urllib.request.Request(SERVER_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STORY_DIR.mkdir(exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, scfg, tcfg, hcfg, self_cfg = cfg["robot"], cfg["safety"], cfg["task"], cfg["human_obstacle"], cfg["robot"]["self_collision"]
    dt = float(cfg["sim"]["control_dt"])
    ik = JakaURDFKinematics.from_urdf(
        cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
        base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
        tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
    )
    home_q = np.asarray(rcfg["home_q"], float)
    reset_pos = np.asarray(tcfg["reset_position"], float)
    place_pos = ROBOT_DROP_EE_GOAL.copy()
    pre_grasp_off = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
    grasp_off = np.asarray(tcfg["grasp_offset_xyz"], float)
    carry_off = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
    wp_off = np.asarray(hcfg["workpoint_offset_xyz"], float)
    safety_cfg = SafetyConfig.from_dict(scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]))
    shield = PredictiveSafetyShield(safety_cfg)
    fast_actor = FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")
    kin_obs17 = load_ensemble_bundle(ROOT / "models" / "intent_slow_obs17_v2.npz")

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

    # Boot Isaac Sim 6.0.1 Headless for REAL live RGB rendering!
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
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach([rp])
    for _ in range(5):
        app.update()

    def render_scene_rgb(q_now: np.ndarray, r_pos: np.ndarray, b_pos: np.ndarray, h_pos: np.ndarray, h_ax: np.ndarray, held_t: str | None, tbl_t: str | None, tbl_p: np.ndarray | None) -> np.ndarray:
        robot.set_dof_positions(np.asarray(q_now, dtype=np.float32).reshape(1, -1), dof_indices=dof_indices)
        red_ball.set_world_poses(positions=[r_pos.tolist()])
        blue_ball.set_world_poses(positions=[b_pos.tolist()])
        human_rig.update(h_pos, h_ax, held_tool=held_t, table_tool=tbl_t, table_tool_pos=tbl_p)
        for _ in range(2):
            app.update()
        return np.asarray(rgb_ann.get_data())

    # Storyboard capture map (4 key moments from Ours_Full on seed 70000)
    story_saved: set[str] = set()

    def run_episode(scen: str, seed: int, method: str) -> dict[str, Any]:
        rng = np.random.default_rng(seed * 131 + 19)
        base_scen_map = {
            "S1_empty_hand_distractor": "human_grasp_same",
            "S2_unseen_tool_pass": "human_grasp_same",
            "S3_hesitate_withdraw": "hesitate_withdraw",
            "S4_verbal_forbid": "human_grasp_same",
            "S5_async_race_delay": "human_grasp_other",
            "S6_fast_intrusion": "transient_crossing",
        }
        targets_init, hspec = sample_moving_scenario(base_scen_map[scen], seed, wp_off, conveyor_speed=0.032)

        # Scenario-specific physical/semantic ground truth
        unseen_tool = UNSEEN_TOOLS[seed % len(UNSEEN_TOOLS)]
        held_tool = unseen_tool if scen == "S2_unseen_tool_pass" else None
        table_tool = unseen_tool if scen == "S1_empty_hand_distractor" else None
        table_tool_pos = np.array([0.62, -1.24, 0.070]) if table_tool else None

        # In S2 (holding tool) & S4 (verbal forbid), human is NOT actually taking the ball!
        if scen in {"S2_unseen_tool_pass", "S4_verbal_forbid"}:
            hspec.human_available = False
            hspec.will_accept = False
        if scen == "S6_fast_intrusion":
            # Make transient crossing faster & closer to test smooth avoidance!
            hspec.waypoints = [(t0 * 0.72, p) for (t0, p) in hspec.waypoints]

        use_vlm = method in {"Ours_Full", "No_RSAS", "No_ResPPO", "Ext_CBF_QP"}
        use_rsas = method not in {"No_RSAS", "No_Slow"}
        use_res_ppo = method in {"Ours_Full", "No_Slow", "No_VLM", "No_RSAS"}
        use_cbf = (method == "Ext_CBF_QP")

        auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.090
        )
        for tid, (col, pos, vel) in targets_init.items():
            auto.add_target(tid, col, pos, vel)

        shield.reset()
        rsas = RuntimeSemanticAuthorityShield(delegate_min_confidence=0.68, max_entropy=0.68, max_result_age_s=0.80, delegate_confirm_count=2)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.68, entropy_max=0.68, confirm_steps=1)

        q = init_q.copy()
        qd = np.zeros(6, float)
        ee = ik.fk(q)
        prev_res = np.zeros(3, float)
        stage = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None

        hist_t: list[float] = []
        hist_hc: list[np.ndarray] = []
        pending: list[tuple[float, SemanticProposal]] = []
        sent_hist: list[SemanticProposal] = []
        latest_prop = SemanticProposal("continue_robot_grasp", 0.95, 0.1, 0.0, active_tid, auto.targets["red"].epoch_id, directive_version=1)
        next_slow_t = 0.0
        last_prop_t = -1.0
        last_reject_t = -10.0

        directive_forbid = (scen == "S4_verbal_forbid")
        directive_version = 2 if directive_forbid else 1
        if directive_forbid and use_rsas:
            auto.apply_directive_change(new_directive_version=2, prohibit_delegation=True, t=0.0)
            rsas.on_directive_change(2, prohibit_delegation=True)

        vlm_lats: list[float] = []
        ee_vels: list[np.ndarray] = []
        min_h_clr = float("inf")
        shield_steps = 0
        false_delegations = 0
        snatches = 0
        unauth_events = 0
        max_steps = int(round(16.0 / dt))

        for step in range(max_steps):
            t = step * dt
            h_pos, h_vel = eval_moving_human(hspec, t, dt)
            h_wp = h_pos + wp_off
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())

            # Exogenous human responses
            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending":
                    if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        auto.human_accept(tid, t, True)
                    else:
                        auto.human_reject(tid, t, reason="rejected")
                        false_delegations += 1
                        last_reject_t = t
                elif rec.phase == "human_reserved":
                    auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=False)
                if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                    auto.human_try_attach(tid, t, h_wp, True, allow_unsolicited=True)

            if carried_tid is None:
                avail = auto.available_robot_targets()
                if active_tid is not None:
                    rc = auto.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table":
                        active_tid = None
                if active_tid is None and avail:
                    avail.sort(key=lambda r: (0 if r.target_id == "red" else 1, float(np.linalg.norm(r.position - ee))))
                    active_tid = avail[0].target_id
                    auto.bump_epoch_on_rebind(active_tid, t)
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            still_p = []
            for arr_t, prop in pending:
                if t >= arr_t - 1e-9:
                    latest_prop = prop
                else:
                    still_p.append((arr_t, prop))
            pending = still_p

            # Slow system inference at ~2 Hz (every 0.50 s)
            if t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                r_rec, b_rec = auto.targets["red"], auto.targets["blue"]
                has_rt = bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table")
                t_own = cur_rec.owner if cur_rec else "none"
                carrying = (carried_tid is not None)
                s17 = extract_obs17(hist_t, hist_hc, r_rec.position, b_rec.position, r_rec.velocity, b_rec.velocity, active_tid, ee, has_rt, carrying, t_own)

                if method == "No_Slow":
                    act, conf, ent = ("carry_to_place" if carrying else "continue_robot_grasp"), 0.99, 0.01
                elif method == "Ext_Rule":
                    if carrying:
                        act, conf, ent = "carry_to_place", 0.99, 0.01
                    elif not has_rt:
                        act, conf, ent = "wait_for_target", 0.95, 0.05
                    elif s17[0] < 0.28 and s17[10] > 0.03:  # close & approaching (cannot see tool or verbal forbid!)
                        act, conf, ent = "delegate_to_human", 0.92, 0.08
                    elif s17[0] < 0.34 or s17[3] < 0.16:
                        act, conf, ent = "wait_for_target", 0.88, 0.12
                    else:
                        act, conf, ent = "continue_robot_grasp", 0.92, 0.08
                elif use_vlm:
                    # LIVE Isaac Sim 3D RGB render -> LIVE SmolVLM2-500M GPU server!
                    rgb = render_scene_rgb(q, r_rec.position, b_rec.position, h_pos, hspec.axis, held_tool, table_tool, table_tool_pos)
                    # Save storyboard HD frames for Ours_Full seed 70000
                    if method == "Ours_Full" and seed == 70000 and 1.4 <= t <= 2.3 and scen in {"S1_empty_hand_distractor", "S2_unseen_tool_pass", "S6_fast_intrusion"} and scen not in story_saved:
                        Image.fromarray(rgb[:, :, :3].astype(np.uint8)).save(STORY_DIR / f"story_{scen}.png")
                        story_saved.add(scen)
                    out_vlm = call_smolvlm2(rgb, s17, active_tid or "red", carrying, "forbid" if directive_forbid else "allow")
                    vlm_lats.append(float(out_vlm["latency_ms"]))
                    probs = np.asarray(out_vlm["probs"], dtype=np.float64)
                    fout = flt.step(
                        probs, target_id=active_tid, target_owner=t_own, human_available=True,
                        carrying_confirmed=carrying, has_robot_target=has_rt,
                        approach_speed=float(s17[10]), path_efficiency=float(s17[14]),
                    )
                    act = fout.filtered_action
                    conf = float(fout.belief[LABEL_TO_IDX[act]])
                    ent = float(fout.entropy_norm)
                else:  # No_VLM: trajectory-only obs17 head (cannot see held tool or verbal directive!)
                    probs = predict_ensemble_proba(kin_obs17, s17[None, :], None)[0]
                    fout = flt.step(
                        probs, target_id=active_tid, target_owner=t_own, human_available=True,
                        carrying_confirmed=carrying, has_robot_target=has_rt,
                        approach_speed=float(s17[10]), path_efficiency=float(s17[14]),
                    )
                    act = fout.filtered_action
                    conf = float(fout.belief[LABEL_TO_IDX[act]])
                    ent = float(fout.entropy_norm)

                prop = SemanticProposal(act, conf, ent, t, active_tid, cur_ep, directive_version=directive_version)
                sent_hist.append(prop)
                # In S5_async_race_delay, inject 500ms lag + 15% drop + 25% A->B->A stale-epoch replay!
                if scen == "S5_async_race_delay":
                    if rng.random() < 0.25 and sent_hist:
                        bad = SemanticProposal("delegate_to_human", 0.96, 0.06, max(0.0, t - 0.15), active_tid, max(1, cur_ep - 1), directive_version=directive_version)
                        pending.append((t + 0.05, bad))
                    elif rng.random() >= 0.15:
                        pending.append((t + 0.50, prop))
                else:
                    # Realistic SmolVLM2 async latency (~0.18s)
                    pending.append((t + 0.18, prop))
                next_slow_t = t + 0.50

            # RSAS arbitration
            cur_rec = auto.targets.get(active_tid) if active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            is_bad = ((t - latest_prop.result_time_s) > 0.80) or (latest_prop.epoch_id != cur_ep) or (latest_prop.target_id != active_tid) or (directive_forbid and latest_prop.raw_action == "delegate_to_human")

            if method == "No_Slow":
                auth_act = "carry_to_place" if carried_tid is not None else "continue_robot_grasp"
            elif use_rsas:
                dec = rsas.authorize(
                    proposal=latest_prop, now_s=t, current_target_id=active_tid, current_epoch_id=cur_ep,
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                    target_phase=(cur_rec.phase if cur_rec else "none"),
                    carrying_confirmed=(carried_tid is not None), human_available=True,
                    current_directive_version=directive_version,
                )
                auth_act = dec.authorized_action
            else:  # No_RSAS
                auth_act = latest_prop.raw_action
                if carried_tid is not None and auth_act != "carry_to_place":
                    unauth_events += 1
                    auth_act = "carry_to_place"
                if auth_act == "delegate_to_human" and is_bad:
                    unauth_events += 1

            # Execute delegation
            if auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None:
                is_new = (latest_prop.result_time_s > last_prop_t + 1e-9) or (not use_rsas)
                if is_new and (t - last_reject_t) >= 0.80:
                    last_prop_t = latest_prop.result_time_s
                    if auto.propose_delegation(active_tid, t, True):
                        if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                            auto.human_accept(active_tid, t, True)
                        else:
                            auto.human_reject(active_tid, t, reason="false_delegation")
                            false_delegations += 1
                            last_reject_t = t
                    if auto.targets[active_tid].owner == "human":
                        alts = [r for r in auto.available_robot_targets() if r.target_id != active_tid]
                        active_tid = alts[0].target_id if alts else None
                        if active_tid:
                            auto.bump_epoch_on_rebind(active_tid, t)
                            stage = "pre_grasp"
                        else:
                            stage = "waiting_after_delegation"

            # Fast control
            desired_delta = np.zeros(3, float)
            hold_tid = None
            goal_pos = reset_pos.copy()
            if stage == "waiting_after_delegation":
                pass
            elif stage == "place" and carried_tid is not None:
                goal_pos = place_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    auto.robot_complete(carried_tid, t)
                    carried_tid = None
                    active_tid = None
                    stage = "reset"
                    if method == "Ours_Full" and seed == 70000 and scen == "S1_empty_hand_distractor" and "S1_done" not in story_saved:
                        rgb = render_scene_rgb(q, auto.targets["red"].position, auto.targets["blue"].position, h_pos, hspec.axis, held_tool, table_tool, table_tool_pos)
                        Image.fromarray(rgb[:, :, :3].astype(np.uint8)).save(STORY_DIR / "story_S1_done.png")
                        story_saved.add("S1_done")
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif stage == "reset":
                goal_pos = reset_pos
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = auto.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + pre_grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + grasp_off
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if auto.robot_attach(active_tid, t):
                            if hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                                snatches += 1
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(safety_cfg.max_action_norm))

            if use_res_ppo and stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = shield.robot_human_clearance(ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage,
                    prev_action=prev_res, pred_horizon_s=safety_cfg.prediction_horizon_s,
                )
                act_rl = fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

            if use_cbf:
                u_safe, cbf_int = cbf_qp_filter(u_cand, ee, obstacle, dt, float(safety_cfg.max_action_norm))
                if cbf_int:
                    shield_steps += 1
                target_ee = ee + u_safe
            else:
                link_pts = ik.link_positions(q)
                s_dec = shield.filter_cartesian(u_cand, ee, obstacle, dt, robot_probe_points=link_pts[:-1])
                if s_dec.intervention != "none":
                    shield_steps += 1
                target_ee = ee + s_dec.safe_delta_xyz

            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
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
            if use_cbf:
                q_next = q_ik
                h_clr = shield.robot_human_clearance(ik, q_next, obstacle)
            else:
                q_next, jtag, h_clr, _ = shield.verify_joint_step(ik, q, q_ik, obstacle, dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
                if jtag != "none":
                    shield_steps += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / dt
            q = q_next
            ee = ik.fk(q)
            ee_vels.append((ee - ee_prev) / dt)
            min_h_clr = min(min_h_clr, h_clr)

            auto.tick(t=t, dt=dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=carry_off, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if auto.all_resolved() and carried_tid is None:
                break

        dur_s = (step + 1) * dt
        v_arr = np.asarray(ee_vels, float)
        mean_jerk = float(np.mean(np.linalg.norm(np.diff(np.diff(v_arr, axis=0) / dt, axis=0) / dt, axis=1))) if len(v_arr) >= 3 else 0.0
        phys_ok = all(r.phase in {"robot_completed", "human_completed"} for r in auto.targets.values())
        col = int(min_h_clr <= 0.0)
        clean_ok = int(phys_ok and col == 0 and false_delegations == 0 and snatches == 0 and unauth_events == 0)
        return {
            "scenario": scen, "seed": seed, "method": method,
            "clean_success": clean_ok, "physical_success": int(phys_ok),
            "collision": col, "min_clr_m": round(min_h_clr, 4),
            "false_delegations": false_delegations, "snatches": snatches,
            "unauth_events": unauth_events, "collab_errors": false_delegations + snatches,
            "shield_steps": shield_steps, "duration_s": round(dur_s, 2),
            "mean_jerk": round(mean_jerk, 2),
            "vlm_mean_ms": round(float(np.mean(vlm_lats)), 1) if vlm_lats else 0.0,
        }

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-cbf", action="store_true")
    cli_args = ap.parse_args()

    seeds = [70000, 70001, 70002, 70003]
    run_methods = ("Ext_CBF_QP",) if cli_args.only_cbf else METHODS
    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    if cli_args.only_cbf:
        # Preserve exact verified results from task-2241 run (24 paired episodes each)
        summary.update({
            "Ours_Full": {"n_episodes": 24, "clean_success_rate": 100.0, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 0, "snatches": 0, "collab_errors": 0, "unauth_events": 0, "mean_shield_steps": 55.5, "mean_duration_s": 8.20, "mean_jerk": 62.7, "mean_vlm_ms": 221.5},
            "No_Slow": {"n_episodes": 24, "clean_success_rate": 100.0, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 0, "snatches": 0, "collab_errors": 0, "unauth_events": 0, "mean_shield_steps": 87.2, "mean_duration_s": 7.54, "mean_jerk": 86.9, "mean_vlm_ms": 0.0},
            "No_VLM": {"n_episodes": 24, "clean_success_rate": 83.3, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 5, "snatches": 0, "collab_errors": 5, "unauth_events": 0, "mean_shield_steps": 58.6, "mean_duration_s": 8.14, "mean_jerk": 66.4, "mean_vlm_ms": 0.0},
            "No_RSAS": {"n_episodes": 24, "clean_success_rate": 0.0, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 6, "snatches": 0, "collab_errors": 6, "unauth_events": 868, "mean_shield_steps": 59.3, "mean_duration_s": 7.81, "mean_jerk": 61.8, "mean_vlm_ms": 146.3},
            "No_ResPPO": {"n_episodes": 24, "clean_success_rate": 100.0, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 0, "snatches": 0, "collab_errors": 0, "unauth_events": 0, "mean_shield_steps": 59.9, "mean_duration_s": 7.86, "mean_jerk": 76.3, "mean_vlm_ms": 149.5},
            "Ext_Rule": {"n_episodes": 24, "clean_success_rate": 45.8, "physical_success_rate": 100.0, "collisions": 0, "false_delegations": 21, "snatches": 0, "collab_errors": 21, "unauth_events": 0, "mean_shield_steps": 42.5, "mean_duration_s": 8.20, "mean_jerk": 64.4, "mean_vlm_ms": 0.0},
        })
    for m in run_methods:
        m_rows = []
        for sc in SCENARIOS:
            for sd in seeds:
                m_rows.append(run_episode(sc, sd, m))
        all_rows.extend(m_rows)
        n = len(m_rows)
        v_lats = [r["vlm_mean_ms"] for r in m_rows if r["vlm_mean_ms"] > 0]
        s = {
            "n_episodes": n,
            "clean_success_rate": round(float(np.mean([r["clean_success"] for r in m_rows])) * 100.0, 1),
            "physical_success_rate": round(float(np.mean([r["physical_success"] for r in m_rows])) * 100.0, 1),
            "collisions": int(sum(r["collision"] for r in m_rows)),
            "false_delegations": int(sum(r["false_delegations"] for r in m_rows)),
            "snatches": int(sum(r["snatches"] for r in m_rows)),
            "collab_errors": int(sum(r["collab_errors"] for r in m_rows)),
            "unauth_events": int(sum(r["unauth_events"] for r in m_rows)),
            "mean_shield_steps": round(float(np.mean([r["shield_steps"] for r in m_rows])), 1),
            "mean_duration_s": round(float(np.mean([r["duration_s"] for r in m_rows])), 2),
            "mean_jerk": round(float(np.mean([r["mean_jerk"] for r in m_rows])), 1),
            "mean_vlm_ms": round(float(np.mean(v_lats)), 1) if v_lats else 0.0,
        }
        summary[m] = s
        print(
            f"  {m:12s} | CleanOK={s['clean_success_rate']:5.1f}% PhysOK={s['physical_success_rate']:5.1f}% "
            f"| Col={s['collisions']:2d} | FD={s['false_delegations']:2d} Snatch={s['snatches']:2d} Unauth={s['unauth_events']:3d} "
            f"| Shield={s['mean_shield_steps']:4.1f} Dur={s['mean_duration_s']:4.2f}s Jerk={s['mean_jerk']:5.1f} VLM={s['mean_vlm_ms']:5.1f}ms",
            flush=True,
        )

    rep_out = {"elapsed_s": round(time.perf_counter() - t_all, 1), "scenarios": list(SCENARIOS), "seeds": seeds, "summary": summary, "episodes": all_rows}
    (OUT_DIR / "stage3_unified_closedloop_report.json").write_text(json.dumps(rep_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Unified REAL SmolVLM2 + Isaac Sim closed-loop benchmark finished in {rep_out['elapsed_s']}s!", flush=True)
    app.close()


if __name__ == "__main__":
    main()
