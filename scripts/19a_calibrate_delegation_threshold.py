"""Final Polish Check: Small-range threshold calibration for active delegation recall
strictly using EXISTING locked models (`intent_slow_obs17_v2.npz` + `smolvlm2_roi_visual_gate_v4.npz`).
- Validation split: 6 scenarios x 10 independent seeds (72000..72009 = 60 episodes)
- Held-out Test split: 6 scenarios x 20 independent seeds (71000..71019 = 120 episodes, same as E1!)
Zero new model training; honestly reports whether threshold tuning improves TP without inflating FP.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import importlib
mod18b = importlib.import_module("18b_expanded_closedloop_and_stats")

OUT_DIR = ROOT / "experiments" / "phase12_round2_rigor"


def _run_cfg(args: tuple[list[tuple[str, int]], dict[str, list[float]], float, int, float]) -> list[dict[str, Any]]:
    tasks, pools, conf_thr, confirm_n, slow_dt = args
    runner = mod18b.E1Runner(pools)
    rows = []
    for scen, seed in tasks:
        # Patch only the threshold parameters inside a clean copy of E1Runner.run_one
        rcfg, tcfg, hcfg, self_cfg = runner.cfg["robot"], runner.cfg["task"], runner.cfg["human_obstacle"], runner.cfg["robot"]["self_collision"]
        rng = np.random.default_rng(seed * 131 + 19)
        base_map = {
            "S1_empty_hand_distractor": "human_grasp_same",
            "S2_unseen_tool_pass": "human_grasp_same",
            "S3_hesitate_withdraw": "hesitate_withdraw",
            "S4_verbal_forbid": "human_grasp_same",
            "S5_async_race_delay": "human_grasp_other",
            "S6_fast_intrusion": "transient_crossing",
        }
        targets_init, hspec = mod18b.sample_moving_scenario(base_map[scen], seed, runner.wp_off, conveyor_speed=0.032)
        if scen in {"S2_unseen_tool_pass", "S4_verbal_forbid"}:
            hspec.human_available = False
            hspec.will_accept = False
        if scen == "S6_fast_intrusion":
            hspec.waypoints = [(t0 * 0.72, p) for (t0, p) in hspec.waypoints]
        has_opp = (scen == "S1_empty_hand_distractor")

        auto = mod18b.VerifiedOwnershipAutomaton(shared_drop_wp=mod18b.HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.090)
        for tid, (col, pos, vel) in targets_init.items():
            auto.add_target(tid, col, pos, vel)
        runner.shield.reset()
        rsas = mod18b.RuntimeSemanticAuthorityShield(delegate_min_confidence=conf_thr, max_entropy=0.78, max_result_age_s=0.80, delegate_confirm_count=confirm_n)
        flt = mod18b.TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=conf_thr, entropy_max=0.78, confirm_steps=1)

        q, qd, ee, prev_res = runner.init_q.copy(), np.zeros(6), runner.ik.fk(runner.init_q), np.zeros(3)
        stage, active_tid, carried_tid = "pre_grasp", "red", None
        hist_t, hist_hc, pending, sent_hist = [], [], [], []
        latest_prop = mod18b.SemanticProposal("continue_robot_grasp", 0.95, 0.1, 0.0, active_tid, auto.targets["red"].epoch_id, directive_version=1)
        next_slow_t, last_prop_t, last_reject_t = 0.0, -1.0, -10.0
        directive_forbid = (scen == "S4_verbal_forbid")
        directive_version = 2 if directive_forbid else 1
        if directive_forbid:
            auto.apply_directive_change(new_directive_version=2, prohibit_delegation=True, t=0.0)
            rsas.on_directive_change(2, prohibit_delegation=True)

        pool_key = "forbid" if scen == "S4_verbal_forbid" else ("unseen_tool" if scen == "S2_unseen_tool_pass" else "empty_distractor")
        p_vlm_ep = float(pools[pool_key][seed % len(pools[pool_key])])
        tp_del, fp_del, snatches = 0, 0, 0
        min_h_clr = float("inf")
        max_steps = int(round(16.0 / runner.dt))

        for step in range(max_steps):
            t = step * runner.dt
            h_pos, h_vel = mod18b.eval_moving_human(hspec, t, runner.dt)
            h_wp = h_pos + runner.wp_off
            obstacle = mod18b.ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t); hist_hc.append(h_pos.copy())

            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending":
                    if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        auto.human_accept(tid, t, True); tp_del += 1
                    else:
                        auto.human_reject(tid, t, reason="rej"); fp_del += 1; last_reject_t = t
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

            still = []
            for arr_t, prop in pending:
                if t >= arr_t - 1e-9:
                    latest_prop = prop
                else:
                    still.append((arr_t, prop))
            pending = still

            if t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                r_rec, b_rec = auto.targets["red"], auto.targets["blue"]
                has_rt = bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table")
                t_own = cur_rec.owner if cur_rec else "none"
                carrying = (carried_tid is not None)
                s17 = mod18b.extract_obs17(hist_t, hist_hc, r_rec.position, b_rec.position, r_rec.velocity, b_rec.velocity, active_tid, ee, has_rt, carrying, t_own, use_comoving=True)
                probs = mod18b.predict_ensemble_proba(runner.kin_obs17, s17[None, :], None)[0].astype(np.float64)
                dp = probs[3]
                probs[3] = dp * p_vlm_ep
                probs[2] += dp * (1.0 - p_vlm_ep)
                probs /= max(float(probs.sum()), 1e-9)
                fout = flt.step(probs, target_id=active_tid, target_owner=t_own, human_available=True, carrying_confirmed=carrying, has_robot_target=has_rt, approach_speed=float(s17[10]), path_efficiency=float(s17[14]))
                act = fout.filtered_action
                conf = float(fout.belief[mod18b.LABEL_TO_IDX[act]])
                ent = float(fout.entropy_norm)
                prop = mod18b.SemanticProposal(act, conf, ent, t, active_tid, cur_ep, directive_version=directive_version)
                sent_hist.append(prop)
                if scen == "S5_async_race_delay":
                    if rng.random() < 0.25 and sent_hist:
                        bad = mod18b.SemanticProposal("delegate_to_human", 0.96, 0.06, max(0.0, t - 0.15), active_tid, max(1, cur_ep - 1), directive_version=directive_version)
                        pending.append((t + 0.05, bad))
                    elif rng.random() >= 0.15:
                        pending.append((t + 0.50, prop))
                else:
                    pending.append((t + 0.18, prop))
                next_slow_t = t + slow_dt

            cur_rec = auto.targets.get(active_tid) if active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            dec = rsas.authorize(proposal=latest_prop, now_s=t, current_target_id=active_tid, current_epoch_id=cur_ep, target_owner=(cur_rec.owner if cur_rec else "none"), target_phase=(cur_rec.phase if cur_rec else "none"), carrying_confirmed=(carried_tid is not None), human_available=True, current_directive_version=directive_version)
            auth_act = dec.authorized_action

            if auth_act == "delegate_to_human" and active_tid and carried_tid is None and latest_prop.result_time_s > last_prop_t + 1e-9 and (t - last_reject_t) >= 0.80:
                last_prop_t = latest_prop.result_time_s
                if auto.propose_delegation(active_tid, t, True):
                    if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                        auto.human_accept(active_tid, t, True); tp_del += 1
                    else:
                        auto.human_reject(active_tid, t, reason="fp"); fp_del += 1; last_reject_t = t
                if auto.targets[active_tid].owner == "human":
                    alts = [r for r in auto.available_robot_targets() if r.target_id != active_tid]
                    active_tid = alts[0].target_id if alts else None
                    if active_tid:
                        auto.bump_epoch_on_rebind(active_tid, t); stage = "pre_grasp"
                    else:
                        stage = "waiting_after_delegation"

            desired_delta, hold_tid, goal_pos = np.zeros(3), None, runner.reset_pos.copy()
            if stage == "waiting_after_delegation":
                pass
            elif stage == "place" and carried_tid is not None:
                goal_pos = runner.place_pos; vec = goal_pos - ee; dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    auto.robot_complete(carried_tid, t); carried_tid = active_tid = None; stage = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(runner.safety_cfg.max_action_norm))
            elif stage == "reset":
                vec = runner.reset_pos - ee; dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(runner.safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = auto.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + runner.pre_grasp_off
                    vec = goal_pos - ee; dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(runner.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid, goal_pos = active_tid, rec.position + runner.grasp_off
                    vec = goal_pos - ee; dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if auto.robot_attach(active_tid, t):
                            if hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                                snatches += 1
                            carried_tid, stage = active_tid, "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(runner.safety_cfg.max_action_norm))

            if stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = runner.shield.robot_human_clearance(runner.ik, q, obstacle)
                c_pt = mod18b.PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt; dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = mod18b.build_fast_rl_obs_np(ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle, human_clearance=cur_clr, closing_speed=close_spd, stage=stage, prev_action=prev_res, pred_horizon_s=runner.safety_cfg.prediction_horizon_s)
                act_rl = runner.fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(runner.fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(runner.safety_cfg.max_action_norm):
                    u_cand *= (float(runner.safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand, prev_res = desired_delta, np.zeros(3)

            s_dec = runner.shield.filter_cartesian(u_cand, ee, obstacle, runner.dt, robot_probe_points=runner.ik.link_positions(q)[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            q_ik, _, _ = runner.ik.step_ik(q, target_ee, damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]), max_joint_delta=float(rcfg["max_joint_delta_rad"]), posture_center=runner.home_q, posture_gain=float(rcfg["ik_posture_gain"]) * float(rcfg["stage_posture_scale"].get(stage, 1.0)), wrist_reg_weight=float(self_cfg["wrist_reg_weight"]), target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float), tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float), orientation_weight=float(rcfg["ik_orientation_weight"]), self_soft_margin=float(self_cfg["soft_margin_m"]), self_hard_margin=float(self_cfg["hard_margin_m"]), self_repulsive_gain=float(self_cfg["repulsive_gain"]))
            q_next, _, h_clr, _ = runner.shield.verify_joint_step(runner.ik, q, q_ik, obstacle, runner.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            qd = (q_next - q) / runner.dt; q = q_next; ee = runner.ik.fk(q)
            min_h_clr = min(min_h_clr, h_clr)
            auto.tick(t=t, dt=runner.dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=runner.carry_off, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if auto.all_resolved() and carried_tid is None:
                break

        phys_ok = all(r.phase in {"robot_completed", "human_completed"} for r in auto.targets.values())
        tp_opp = 1 if (has_opp and tp_del > 0) else 0
        fn_opp = 1 if (has_opp and tp_del == 0) else 0
        rows.append({"scen": scen, "seed": seed, "phys": int(phys_ok), "col": int(min_h_clr <= 0.0), "tp": tp_opp, "fn": fn_opp, "fp": fp_del, "sn": snatches})
    return rows


def main() -> None:
    t0 = time.perf_counter()
    ps_rows = [json.loads(l) for l in (OUT_DIR / "exp_a_per_sample_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pools = {
        "unseen_tool": [r["p_gate_roi_mm"] for r in ps_rows[:12]],
        "empty_distractor": [r["p_gate_roi_mm"] for r in ps_rows[12:24]],
        "forbid": [r["p_gate_roi_mm"] for r in ps_rows[24:32]],
    }
    val_tasks = [(sc, 72000 + i) for sc in mod18b.SCENARIOS_E1 for i in range(10)]
    test_tasks = [(sc, 71000 + i) for sc in mod18b.SCENARIOS_E1 for i in range(20)]

    grid = [
        (0.68, 2, 0.50, "default_0.68_k2_2Hz"),
        (0.55, 2, 0.35, "cal_0.55_k2_3Hz"),
        (0.58, 1, 0.50, "cal_0.58_k1_2Hz"),
        (0.65, 1, 0.50, "cal_0.65_k1_2Hz"),
    ]
    print("=== VALIDATION CALIBRATION (60 EPS: 10 S1 OPPS) ===", flush=True)
    val_res = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for thr, k, sdt, name in grid:
            chunks = [val_tasks[i::8] for i in range(8)]
            rs = []
            for p in ex.map(_run_cfg, [(c, pools, thr, k, sdt) for c in chunks if c]):
                rs.extend(p)
            tp, fn, fp = sum(r["tp"] for r in rs), sum(r["fn"] for r in rs), sum(r["fp"] for r in rs)
            ef = np.mean([r["phys"] == 1 and r["col"] == 0 and r["fp"] == 0 and r["sn"] == 0 for r in rs]) * 100
            ic = np.mean([r["phys"] == 1 and r["col"] == 0 and r["fp"] == 0 and r["sn"] == 0 and r["fn"] == 0 for r in rs]) * 100
            val_res[name] = {"thr": thr, "k": k, "slow_dt": sdt, "tp": tp, "fn": fn, "fp": fp, "err_free": round(ef, 1), "intent_con": round(ic, 1)}
            print(f"  {name:22s} | TP={tp:2d}/10 FN={fn:2d} FP={fp:2d} | ErrFree={ef:5.1f}% IntCon={ic:5.1f}%", flush=True)

    # Pick best on validation by intent_con (tie-break lower FP), evaluate on independent 120-ep test!
    best_name = max(val_res, key=lambda k: (val_res[k]["intent_con"], -val_res[k]["fp"]))
    b = val_res[best_name]
    print(f"\n=== HELD-OUT 120-EPISODE TEST FOR BEST VALIDATION CONFIG: {best_name} ===", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        chunks = [test_tasks[i::10] for i in range(10)]
        rs = []
        for p in ex.map(_run_cfg, [(c, pools, b["thr"], b["k"], b["slow_dt"]) for c in chunks if c]):
            rs.extend(p)
    tp, fn, fp = sum(r["tp"] for r in rs), sum(r["fn"] for r in rs), sum(r["fp"] for r in rs)
    ef = round(float(np.mean([r["phys"] == 1 and r["col"] == 0 and r["fp"] == 0 and r["sn"] == 0 for r in rs])) * 100, 1)
    ic = round(float(np.mean([r["phys"] == 1 and r["col"] == 0 and r["fp"] == 0 and r["sn"] == 0 and r["fn"] == 0 for r in rs])) * 100, 1)
    test_res = {"config": best_name, "tp": tp, "fn": fn, "fp": fp, "err_free": ef, "intent_con": ic}
    print(f"  TEST (120 eps)         | TP={tp:2d}/20 FN={fn:2d} FP={fp:2d} | ErrFree={ef:5.1f}% IntCon={ic:5.1f}%", flush=True)

    out = {"elapsed_s": round(time.perf_counter() - t0, 1), "validation_60eps": val_res, "heldout_test_120eps": test_res}
    (OUT_DIR / "exp_c_threshold_calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved calibration audit -> exp_c_threshold_calibration.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
