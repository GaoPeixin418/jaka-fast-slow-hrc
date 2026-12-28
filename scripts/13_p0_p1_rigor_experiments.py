"""Phase 10 (P0 & P1 Rigor Experiments):
1. Exp 1 (P0-2): Privileged Feature Audit (`human_available`) — 18-D vs Strictly Observable 17-D
   on 5-fold Group CV (N=97), Held-Out Unseen Boundary (N=68), and Matched-Endpoint Pairs (N=18).
   Saves leak-free model `models/intent_slow_obs17_v2.npz`.
2. Exp 2 (P0-3 + P0-2): Galilean Belt-Speed-Compensated Relative-Frame Kinematics on the
   25-shift x 12-ball = 300-ball High-Speed Conveyor Stream (0.062-0.078 m/s) across 3 matched
   noise levels (0.0 cm clean, 1.5 cm medium, 3.0 cm high), comparing:
     M1_fast_only, M2_wait_only, M3b_rule_comp_obs, M6_old_18d_nocomp, M6_v2_obs17_comp.
3. Exp 3 (P1-2): Progressive 5-Tier RSAS Protocol Baselines (P0..P4) on 120-Episode Adversarial
   Replay (650 ms lag + 15% drop + 20% A->B->A stale replay + mid-episode directive flip +
   post-grasp abort), with event counts, denominators, affected episodes (/120), and
   3-regime cost-weight sensitivity.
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
import torch
import yaml

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.collaboration_ledger import BoundedSemanticGate, DelegationWaitState
from paper_hrc.conveyor_stream_env import (
    ConveyorStreamHRCEnv,
    eval_shift_human,
    sample_random_stream_shift,
)
from paper_hrc.fast_actor_np import FastResidualActorNP, build_fast_rl_obs_np
from paper_hrc.intent_slow_system import (
    CANONICAL_LABELS,
    HORIZON_S,
    LABEL_TO_IDX,
    OFFSETS_S,
    TemporalCommitmentFilter,
    classification_metrics,
    compute_ece,
    extract_causal_state_18d,
    fit_temperature_nll,
    load_ensemble_bundle,
    predict_ensemble_logits,
    predict_ensemble_proba,
    save_ensemble_bundle,
    softmax_np,
    train_calibrated_ensemble,
)
from paper_hrc.kinematics import JakaURDFKinematics, point_segment_distance, segment_distance
from paper_hrc.paper_closed_loop_v2 import (
    HUMAN_DROP_WP_GOAL,
    PHASE4_SCENARIOS,
    ROBOT_DROP_EE_GOAL,
    SharedDropLedger,
    _build_obs_row_for_slow_model,
    _compute_causal_feats_from_history,
    eval_moving_human,
    sample_moving_scenario,
)
from paper_hrc.safety_shield import ObstacleState, PredictiveSafetyShield, SafetyConfig
from paper_hrc.semantic_authority_shield import (
    RuntimeSemanticAuthorityShield,
    SemanticProposal,
    VerifiedOwnershipAutomaton,
)

C_RESEARCH = Path(r"C:\Users\GPX\Documents\Codex\2026-06-23\pybullet-vla-isaac\outputs\jaka_vla_cot_isaac_template\research")
ARB_DIR = C_RESEARCH / "aligned_rgb_boundary_20261127"
OUT_DIR = ROOT / "experiments" / "phase10_p0_p1_audit"
MODEL_DIR = ROOT / "models"


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_group_kfolds(groups: list[str], y: np.ndarray, k: int = 5) -> list[np.ndarray]:
    unique_g = sorted(set(groups))
    g_to_idx: dict[str, list[int]] = {g: [] for g in unique_g}
    for i, g in enumerate(groups):
        g_to_idx[g].append(i)

    def _prio(g: str):
        ys = [int(y[i]) for i in g_to_idx[g]]
        return (0 if (1 in ys) else (1 if (3 in ys) else 2), -len(ys), g)

    ordered = sorted(unique_g, key=_prio)
    fold_bins: list[list[int]] = [[] for _ in range(k)]
    fold_counts = np.zeros((k, 4), dtype=int)
    for g in ordered:
        idxs = g_to_idx[g]
        g_vec = np.bincount([int(y[i]) for i in idxs], minlength=4)
        best_f = min(range(k), key=lambda f: (float(np.sum((fold_counts[f] + g_vec) ** 2)), len(fold_bins[f])))
        fold_bins[best_f].extend(idxs)
        fold_counts[best_f] += g_vec
    return [np.array(sorted(b), dtype=int) for b in fold_bins]


def extract_obs17_galilean(
    row: dict[str, Any],
    *,
    target_vel: np.ndarray | None = None,
    other_vel: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly observable 17-D state (ZERO privileged `human_available`) in the
    co-moving (Galilean) target-relative frame:
      goal(t_k) = goal(t_now) + target_vel * (t_k - t_now)
      rel(t_k)  = work(t_k) - goal(t_k)
    Reduces identically to 18-D minus index 7 when target_vel == 0.
    """
    t = np.asarray(row["times_s"], dtype=float)
    hand = np.asarray(row["human_positions"], dtype=float)
    work = hand + np.array([0.0, 0.11, 0.0], dtype=float)
    goal = np.asarray(row["target_a"] if row["task_target"] == "red" else row["target_b"], dtype=float)
    other = np.asarray(row["target_b"] if row["task_target"] == "red" else row["target_a"], dtype=float)
    tcp = np.asarray(row["robot_tcp"], dtype=float)
    v_g = np.zeros(3, dtype=float) if target_vel is None else np.asarray(target_vel, dtype=float)
    v_o = np.zeros(3, dtype=float) if other_vel is None else np.asarray(other_vel, dtype=float)

    dg_now = float(np.linalg.norm(work[-1] - goal))
    do_now = float(np.linalg.norm(work[-1] - other))
    axis_dist = segment_distance(
        tcp + 0.1 * (goal - tcp),
        tcp + 0.95 * (goal - tcp),
        hand[-1] - np.array([0.0, 0.11, 0.0]),
        hand[-1] + np.array([0.0, 0.11, 0.0]),
    )
    # 8 strictly observable static features (NO human_available!)
    static8 = np.array(
        [
            dg_now,
            do_now,
            float(np.linalg.norm(tcp - goal) - dg_now),
            float(axis_dist),
            float(row["task_target"] == "blue"),
            float(bool(row["has_robot_target"])),
            float(bool(row["carrying_confirmed"])),
            float(row["target_owner"] == "human"),
        ],
        dtype=float,
    )

    t_now = float(t[-1])
    grid = t_now + OFFSETS_S
    w5 = np.stack([np.interp(grid, t, work[:, j]) for j in range(3)], axis=1)
    # Co-moving target trajectory over [t_now - 0.8, t_now]
    g5 = goal[None, :] + OFFSETS_S[:, None] * v_g[None, :]
    o5 = other[None, :] + OFFSETS_S[:, None] * v_o[None, :]
    rel_g = w5 - g5
    rel_o = w5 - o5
    dg5 = np.linalg.norm(rel_g, axis=1)
    do5 = np.linalg.norm(rel_o, axis=1)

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

    hist9 = np.array(
        [path_speed, net_speed, goal_close, other_close, goal_retreat, other_retreat, path_eff, dir_goal, dir_other],
        dtype=float,
    )
    return np.concatenate([static8, hist9]).astype(np.float32)


def compute_galilean_feats(
    hist_t: list[float],
    hist_wp: list[np.ndarray],
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    other_pos: np.ndarray | None,
    other_vel: np.ndarray | None,
    ee_pos: np.ndarray,
    horizon_s: float = 0.8,
) -> dict[str, float]:
    t_arr = np.asarray(hist_t, dtype=float)
    wp_arr = np.asarray(hist_wp, dtype=float)
    t_now = float(t_arr[-1])
    span = t_now - float(t_arr[0])
    d_now = float(np.linalg.norm(wp_arr[-1] - target_pos))
    d_other = float(np.linalg.norm(wp_arr[-1] - other_pos)) if other_pos is not None else 1.5
    corridor_d = point_segment_distance(wp_arr[-1], ee_pos, target_pos)
    if len(t_arr) < 3 or span < horizon_s - 1e-6:
        return {
            "valid": 0.0, "dist_target": d_now, "dist_other": d_other, "corridor_dist": corridor_d,
            "path_speed": 0.0, "net_speed": 0.0, "approach_speed": 0.0, "other_approach_speed": 0.0,
            "retreat_from_min": 0.0, "path_efficiency": 1.0, "monotonic_approach_frac": 0.0,
        }
    offsets = np.linspace(-horizon_s, 0.0, 5)
    grid = t_now + offsets
    pts = np.stack([np.interp(grid, t_arr, wp_arr[:, j]) for j in range(3)], axis=1)
    g5 = target_pos[None, :] + offsets[:, None] * np.asarray(target_vel, float)[None, :]
    rel = pts - g5
    step_lens = np.linalg.norm(np.diff(rel, axis=0), axis=1)
    path_len = float(np.sum(step_lens))
    net_disp = float(np.linalg.norm(rel[-1] - rel[0]))
    d_seq = np.linalg.norm(rel, axis=1)
    if other_pos is not None:
        ov = np.zeros(3) if other_vel is None else np.asarray(other_vel, float)
        o5 = other_pos[None, :] + offsets[:, None] * ov[None, :]
        do_seq = np.linalg.norm(pts - o5, axis=1)
    else:
        do_seq = np.full(5, 1.5)
    closing = -np.diff(d_seq) / np.diff(grid)
    return {
        "valid": 1.0,
        "dist_target": float(d_seq[-1]),
        "dist_other": float(do_seq[-1]),
        "corridor_dist": float(corridor_d),
        "path_speed": path_len / horizon_s,
        "net_speed": net_disp / horizon_s,
        "approach_speed": float((d_seq[0] - d_seq[-1]) / horizon_s),
        "other_approach_speed": float((do_seq[0] - do_seq[-1]) / horizon_s),
        "retreat_from_min": float(d_seq[-1] - np.min(d_seq)),
        "path_efficiency": float(net_disp / max(path_len, 1e-6)) if path_len > 1e-4 else 1.0,
        "monotonic_approach_frac": float(np.mean(closing > 0.015)),
    }


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42, n_perm: int = 4000) -> dict[str, float]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    md = float(np.mean(diff))
    if n == 0 or np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_perm, n))
    lo, hi = np.quantile(np.mean(diff[idx], axis=1), [0.025, 0.975])
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    p = float((np.sum(np.abs(np.mean(diff[None, :] * signs, axis=1)) >= abs(md) - 1e-12) + 1) / (n_perm + 1))
    return {"mean_diff": round(md, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_value": round(p, 5)}


# =============================================================================
# EXP 1 (P0-2): PRIVILEGED FEATURE AUDIT & OBS-17 RETRAINING
# =============================================================================
def run_exp1_p02_audit() -> dict[str, Any]:
    print("\n================ EXP 1 (P0-2): PRIVILEGED `human_available` AUDIT ================", flush=True)
    torch.set_num_threads(4)
    rows_tr = load_jsonl(ARB_DIR / "train" / "observations.jsonl")
    rows_te = load_jsonl(ARB_DIR / "test" / "observations.jsonl")
    rows_leg = load_jsonl(ARB_DIR / "legacy" / "observations.jsonl")

    # Contingency audit: human_available vs label
    def _contingency(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tab = {"avail_true": {k: 0 for k in CANONICAL_LABELS}, "avail_false": {k: 0 for k in CANONICAL_LABELS}}
        for r in rows:
            k = "avail_true" if bool(r["human_available"]) else "avail_false"
            tab[k][r["label"]] += 1
        return tab

    cont_tr = _contingency(rows_tr)
    cont_te = _contingency(rows_te)
    print(f"  Train (N={len(rows_tr)}) human_available contingency: {cont_tr}", flush=True)
    print(f"  Test  (N={len(rows_te)}) human_available contingency: {cont_te}", flush=True)

    human_idx = np.array([i for i, r in enumerate(rows_tr) if r.get("label_origin") == "human_review"], dtype=int)
    y_tr = np.array([LABEL_TO_IDX[r["label"]] for r in rows_tr], dtype=int)
    sw_tr = np.array([1.0 if r.get("label_origin") == "human_review" else 0.5 for r in rows_tr], dtype=float)
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in rows_te], dtype=int)
    y_leg = np.array([LABEL_TO_IDX[r["label"]] for r in rows_leg], dtype=int)

    groups_h = [str(rows_tr[i].get("source_group", rows_tr[i]["sample_id"])) for i in human_idx]
    folds_h = make_group_kfolds(groups_h, y_tr[human_idx], k=5)
    groups_all = [str(r.get("source_group", r["sample_id"])) for r in rows_tr]
    folds_all = make_group_kfolds(groups_all, y_tr, k=5)

    S18_tr = np.stack([extract_causal_state_18d(r) for r in rows_tr])
    S18_te = np.stack([extract_causal_state_18d(r) for r in rows_te])
    S18_leg = np.stack([extract_causal_state_18d(r) for r in rows_leg])

    S17_tr = np.stack([extract_obs17_galilean(r) for r in rows_tr])
    S17_te = np.stack([extract_obs17_galilean(r) for r in rows_te])
    S17_leg = np.stack([extract_obs17_galilean(r) for r in rows_leg])

    seeds = (20261123, 20261124, 20261125, 20261126, 20261127)
    res: dict[str, Any] = {"contingency_train165": cont_tr, "contingency_test68": cont_te, "models": {}}

    for name, X_tr, X_te, X_leg in [
        ("state18_with_human_available", S18_tr, S18_te, S18_leg),
        ("obs17_strictly_observable", S17_tr, S17_te, S17_leg),
    ]:
        # 5-fold CV on pure human 97
        Xh = X_tr[human_idx]
        yh = y_tr[human_idx]
        swh = np.ones(len(human_idx), dtype=float)
        oof_h = np.zeros((len(human_idx), 4), dtype=np.float64)
        for va in folds_h:
            m = np.ones(len(human_idx), dtype=bool)
            m[va] = False
            tr = np.where(m)[0]
            b = train_calibrated_ensemble(Xh[tr], None, yh[tr], swh[tr], variant="state_history", seeds=seeds)
            oof_h[va] = predict_ensemble_logits(b, Xh[va], None)
        t_h = fit_temperature_nll(oof_h, yh)
        p_h = softmax_np(oof_h, t_h)
        m_cv97 = classification_metrics(yh, np.argmax(p_h, axis=1), probs=p_h)
        m_cv97["temperature"] = round(t_h, 4)

        # 5-fold CV on full 165 -> temperature -> full fit -> held-out 68 & legacy 18
        oof_all = np.zeros((len(rows_tr), 4), dtype=np.float64)
        for va in folds_all:
            m = np.ones(len(rows_tr), dtype=bool)
            m[va] = False
            tr = np.where(m)[0]
            b = train_calibrated_ensemble(X_tr[tr], None, y_tr[tr], sw_tr[tr], variant="state_history", seeds=seeds)
            oof_all[va] = predict_ensemble_logits(b, X_tr[va], None)
        t_all = fit_temperature_nll(oof_all, y_tr)
        p_all = softmax_np(oof_all, t_all)
        m_cv165 = classification_metrics(y_tr, np.argmax(p_all, axis=1), probs=p_all)
        m_cv165["temperature"] = round(t_all, 4)

        b_full = train_calibrated_ensemble(X_tr, None, y_tr, sw_tr, variant="state_history", seeds=seeds, temperature=t_all)
        p_te = predict_ensemble_proba(b_full, X_te, None)
        m_te = classification_metrics(y_te, np.argmax(p_te, axis=1), probs=p_te)
        p_leg = predict_ensemble_proba(b_full, X_leg, None)
        m_leg = classification_metrics(y_leg, np.argmax(p_leg, axis=1), probs=p_leg)

        if name == "obs17_strictly_observable":
            sha = save_ensemble_bundle(b_full, MODEL_DIR / "intent_slow_obs17_v2.npz")
            res["obs17_model_sha256"] = sha

        res["models"][name] = {
            "cv5_human97": m_cv97,
            "cv5_all165": m_cv165,
            "heldout68": m_te,
            "legacy18": m_leg,
        }
        print(
            f"  {name:30s} | CV97 F1={m_cv97['macro_f1']:.4f} | CV165 F1={m_cv165['macro_f1']:.4f} "
            f"| HeldOut68 F1={m_te['macro_f1']:.4f} (delP/R={m_te['delegate_precision']:.2f}/{m_te['delegate_recall']:.2f}) "
            f"| Leg18 F1={m_leg['macro_f1']:.4f}",
            flush=True,
        )
    return res


# =============================================================================
# EXP 2 (P0-3 + P0-2): BELT-SPEED-COMPENSATED HIGH-SPEED STREAM (0 / 1.5 / 3.0 cm)
# =============================================================================
STREAM_GROUPS = (
    "M1_fast_only",
    "M2_wait_only",
    "M3b_rule_comp_obs",
    "M6_old_18d_nocomp",
    "M6_v2_obs17_comp",
)


class BeltCompStreamEnv(ConveyorStreamHRCEnv):
    def __init__(self, config_path: str | Path, model_dir: str | Path) -> None:
        super().__init__(config_path, model_dir)
        self.slow_obs17_bundle = load_ensemble_bundle(self.model_dir / "intent_slow_obs17_v2.npz")

    def run_shift_v2(
        self,
        seed: int,
        group: str,
        *,
        n_balls: int = 12,
        shift_seconds: float = 42.0,
        obs_noise_std_m: float = 0.0,
    ) -> dict[str, Any]:
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        spec = sample_random_stream_shift(seed, self.workpoint_offset, n_balls=n_balls, shift_seconds=shift_seconds)
        ledger = SharedDropLedger(shared_drop_wp=HUMAN_DROP_WP_GOAL, offer_expiry_s=2.0, reserved_lease_s=4.5, human_grasp_radius_m=0.095)
        spawned_ids: set[str] = set()
        v_belt = np.array([-spec.conveyor_speed_mps, 0.0, 0.0], dtype=float)

        # Count ground-truth intended human-grasp events in this shift
        intended_grasp_tids = {ev.target_id for ev in spec.events if ev.kind == "human_grasp" and ev.target_id is not None}

        self.shield.reset()
        gate = BoundedSemanticGate(delegate_min_confidence=0.68, max_result_age_s=0.80, delegate_confirm_count=2)
        wait_ctrl = DelegationWaitState(reset_position=self.reset_position)
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.68, entropy_max=0.65, confirm_steps=1)

        noise_rng = np.random.default_rng(seed * 131 + 7)
        q = self.init_q.copy()
        qd = np.zeros(6, float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, float)

        stage = "search"
        active_tid: str | None = None
        carried_tid: str | None = None
        pending_slow: list[tuple[float, float, str | None, str, float, str]] = []
        latest_slow = (0.0, None, "continue_robot_grasp", 0.95, "init")
        next_slow_t = 0.0
        last_prop_t = -1.0
        reject_cd: dict[str, float] = {}
        cancelled_evs: set[int] = set()

        hist_t: list[float] = []
        hist_hc_obs: list[np.ndarray] = []
        hist_wp_obs: list[np.ndarray] = []

        min_h_clr = float("inf")
        min_s_cap = float("inf")
        shield_steps = 0
        retreat_steps = 0
        false_delegations = 0
        true_delegations = 0
        snatches = 0
        delegated_grasp_tids: set[str] = set()
        ee_vels: list[np.ndarray] = []
        max_steps = int(round(shift_seconds / self.dt))

        # Whether this group is strictly observable (ZERO peeking at simulator h_avail!)
        strict_obs = group in {"M3b_rule_comp_obs", "M6_v2_obs17_comp", "M2_wait_only"}
        use_galilean = group in {"M3b_rule_comp_obs", "M6_v2_obs17_comp"}

        for step in range(max_steps):
            t = step * self.dt
            for b in spec.balls:
                if b.target_id not in spawned_ids and t >= b.spawn_time_s - 1e-9:
                    ledger.add_target(b.target_id, b.color, b.spawn_pos, b.velocity)
                    spawned_ids.add(b.target_id)

            h_pos, h_vel, active_ev = eval_shift_human(spec, t, self.dt)
            h_wp = h_pos + self.workpoint_offset
            h_avail = active_ev.human_available if active_ev is not None else True
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), spec.axis)

            h_obs = h_pos + noise_rng.normal(0.0, obs_noise_std_m, size=3) if obs_noise_std_m > 0.0 else h_pos.copy()
            hist_t.append(t)
            hist_hc_obs.append(h_obs)
            hist_wp_obs.append(h_obs + self.workpoint_offset)

            for tid, rec in ledger.targets.items():
                if rec.owner == "robot" and rec.phase == "on_table" and rec.proposal_at is not None:
                    if active_ev is not None and active_ev.human_available and active_ev.will_accept and active_ev.target_id == tid:
                        ledger.human_accept(tid, t, True)
                    else:
                        ledger.human_reject(tid, t, reason="not_intended")
                elif rec.owner == "human" and rec.phase == "human_reserved":
                    if active_ev is not None and active_ev.cancel_at_s is not None and id(active_ev) not in cancelled_evs and t >= active_ev.cancel_at_s:
                        ledger.human_cancel(tid, t, reason="human_aborted")
                        cancelled_evs.add(id(active_ev))
                    else:
                        ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=False)
                if rec.phase == "on_table" and active_ev is not None and active_ev.kind == "human_grasp" and active_ev.target_id == tid:
                    ledger.human_try_attach(tid, t, h_wp, h_avail, allow_unsolicited=True)

            if carried_tid is None:
                avail = [r for r in ledger.available_robot_targets() if 0.02 <= r.position[0] <= 0.72]
                if active_tid is not None:
                    rc = ledger.targets.get(active_tid)
                    if rc is None or rc.owner != "robot" or rc.phase != "on_table" or rc.position[0] < 0.02:
                        active_tid = None
                if active_tid is None and avail:
                    avail.sort(key=lambda r: float(r.position[0]))
                    active_tid = avail[0].target_id
                    if stage in {"search", "waiting_after_delegation"}:
                        stage = "pre_grasp"

            still_p = []
            for item in pending_slow:
                if t >= item[0] - 1e-9:
                    latest_slow = item[1:]
                else:
                    still_p.append(item)
            pending_slow = still_p

            if t >= next_slow_t - 1e-9:
                cur_rec = ledger.targets.get(active_tid) if active_tid else None
                others = [r for k, r in ledger.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = min(others, key=lambda r: float(np.linalg.norm(r.position - h_wp))).position if others else None
                cur_pos = cur_rec.position if cur_rec is not None else self.reset_position
                cur_vel = cur_rec.velocity if cur_rec is not None else np.zeros(3)
                o_vel = v_belt if o_pos is not None else np.zeros(3)
                has_rt = (cur_rec is not None and cur_rec.owner == "robot" and cur_rec.phase == "on_table")
                t_own = cur_rec.owner if cur_rec is not None else "none"
                carrying = (carried_tid is not None)

                if use_galilean:
                    feats = compute_galilean_feats(hist_t, hist_wp_obs, cur_pos, cur_vel, o_pos, o_vel, ee, horizon_s=0.8)
                else:
                    feats = _compute_causal_feats_from_history(hist_t, hist_wp_obs, cur_pos, o_pos, ee, horizon_s=0.8)

                if group == "M1_fast_only":
                    ra, cf, rs = ("carry_to_place" if carrying else "continue_robot_grasp"), 0.99, "fast_only"
                elif group == "M3b_rule_comp_obs":
                    if carrying:
                        ra, cf, rs = "carry_to_place", 0.99, "carrying"
                    elif not has_rt or t_own == "human":
                        ra, cf, rs = "wait_for_target", 0.95, "no_target"
                    elif feats["valid"] < 0.5:
                        ra, cf, rs = ("wait_for_target" if (feats["dist_target"] < 0.28 or feats["corridor_dist"] < 0.16) else "continue_robot_grasp"), 0.85, "init"
                    elif (
                        feats["dist_target"] < 0.29 and feats["approach_speed"] > 0.040
                        and feats["monotonic_approach_frac"] >= 0.75 and feats["path_efficiency"] >= 0.72
                        and feats["retreat_from_min"] < 0.018 and (feats["dist_other"] - feats["dist_target"]) > 0.07
                    ):
                        ra, cf, rs = "delegate_to_human", 0.94, "strong_rule_comp_commit"
                    elif feats["dist_target"] < 0.34 or feats["corridor_dist"] < 0.16:
                        on_other = feats["dist_other"] < 0.28 and feats["other_approach_speed"] > 0.03 and feats["corridor_dist"] >= 0.16 and feats["dist_target"] >= 0.24
                        ra, cf, rs = ("continue_robot_grasp", 0.92, "on_other") if on_other else ("wait_for_target", 0.88, "rule_wait")
                    else:
                        ra, cf, rs = "continue_robot_grasp", 0.92, "rule_clear"
                else:
                    o_pos_safe = o_pos if o_pos is not None else np.array([0.85, -1.02, 0.153])
                    a_col = cur_rec.color if cur_rec is not None else "red"
                    obs_row = {
                        "times_s": hist_t[-30:],
                        "human_positions": [p.tolist() for p in hist_hc_obs[-30:]],
                        "target_a": cur_pos.tolist() if a_col == "red" else o_pos_safe.tolist(),
                        "target_b": o_pos_safe.tolist() if a_col == "red" else cur_pos.tolist(),
                        "task_target": a_col if a_col in {"red", "blue"} else "red",
                        "robot_tcp": ee.tolist(),
                        "has_robot_target": bool(has_rt),
                        "carrying_confirmed": bool(carrying),
                        "human_available": True if strict_obs else bool(h_avail),
                        "target_owner": str(t_own),
                    }
                    if group == "M6_v2_obs17_comp":
                        s17 = extract_obs17_galilean(obs_row, target_vel=cur_vel, other_vel=o_vel)[None, :]
                        probs = predict_ensemble_proba(self.slow_obs17_bundle, s17, None)[0]
                    else:
                        s18 = extract_causal_state_18d(obs_row)[None, :]
                        probs = predict_ensemble_proba(self.slow_causal_bundle, s18, None)[0]
                    fout = flt.step(
                        probs, target_id=active_tid, target_owner=t_own,
                        human_available=(True if strict_obs else h_avail),
                        carrying_confirmed=carrying, has_robot_target=has_rt,
                        approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
                    )
                    ra = fout.filtered_action
                    cf = float(fout.belief[LABEL_TO_IDX[ra]])
                    rs = fout.reason
                    if group == "M2_wait_only" and ra == "delegate_to_human":
                        ra, rs = "wait_for_target", "wait_only_downgraded"

                pending_slow.append((t + 0.25, t, active_tid, ra, cf, rs))
                next_slow_t = t + 0.35

            t_req, req_tid, raw_act, conf, raw_rsn = latest_slow
            cur_rec = ledger.targets.get(active_tid) if active_tid else None
            if group == "M1_fast_only":
                auth_act = "carry_to_place" if carried_tid is not None else "continue_robot_grasp"
            else:
                g_res = gate.authorize(
                    raw_action=raw_act, confidence=conf, result_time_s=t_req, now_s=t,
                    result_target_id=req_tid, current_target_id=active_tid,
                    target_owner=(cur_rec.owner if cur_rec is not None else "none"),
                    carrying_confirmed=(carried_tid is not None),
                    human_available=(True if strict_obs else h_avail),
                )
                auth_act = g_res.authorized_action

            if (
                auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None
                and t_req > last_prop_t + 1e-9 and t >= reject_cd.get(active_tid, -1.0)
            ):
                last_prop_t = t_req
                # Protocol proposal: human accepts ONLY if exogenous event truly intends to grasp this ball & is available!
                proposed = ledger.propose_delegation(active_tid, t, True if strict_obs else h_avail, reason=raw_rsn)
                if proposed:
                    intended_ok = (active_ev is not None and active_ev.human_available and active_ev.will_accept and active_ev.target_id == active_tid)
                    if intended_ok:
                        ledger.human_accept(active_tid, t, True)
                        true_delegations += 1
                        if active_ev.kind == "human_grasp":
                            delegated_grasp_tids.add(active_tid)
                    else:
                        false_delegations += 1
                        ledger.human_reject(active_tid, t, reason="false_delegation")
                        reject_cd[active_tid] = t + 0.80
                if ledger.targets[active_tid].owner == "human":
                    alts = sorted(
                        [r for r in ledger.available_robot_targets() if r.target_id != active_tid and 0.02 <= r.position[0] <= 0.72],
                        key=lambda r: float(r.position[0]),
                    )
                    if alts:
                        active_tid = alts[0].target_id
                        stage = "pre_grasp"
                    else:
                        active_tid = None
                        stage = "waiting_after_delegation"

            # Fast control (exact verbatim match with ConveyorStreamHRCEnv)
            desired_delta = np.zeros(3, float)
            hold_tid = None
            goal_pos = self.reset_position.copy()
            if stage == "waiting_after_delegation":
                pass
            elif carried_tid is not None:
                stage = "place"
                goal_pos = self.place_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    ledger.robot_complete(carried_tid, t, self.place_position)
                    carried_tid = None
                    active_tid = None
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif stage == "reset":
                goal_pos = self.reset_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = ledger.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.30 + self.pre_grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + self.grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if active_ev is not None and active_ev.kind == "human_grasp" and active_ev.target_id == active_tid:
                            snatches += 1
                        if ledger.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            if stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = self.shield.robot_human_clearance(self.ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage,
                    prev_action=prev_res, pred_horizon_s=self.safety_cfg.prediction_horizon_s,
                )
                act_rl = self.fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(self.safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(self.safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

            link_pts = self.ik.link_positions(q)
            s_dec = self.shield.filter_cartesian(u_cand, ee, obstacle, self.dt, robot_probe_points=link_pts[:-1])
            if s_dec.intervention != "none":
                shield_steps += 1
            if s_dec.retreat_active:
                retreat_steps += 1

            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
            q_ik, _, _ = self.ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=self.home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            q_next, jtag, h_clr, _ = self.shield.verify_joint_step(self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            if jtag != "none":
                shield_steps += 1

            ee_prev = ee.copy()
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            ee_vels.append((ee - ee_prev) / self.dt)

            sc_rep = self.ik.self_clearance_report(q)
            min_h_clr = min(min_h_clr, h_clr)
            min_s_cap = min(min_s_cap, sc_rep.min_capsule_clearance_m)

            ledger.tick(t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=self.carry_offset, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if len(spawned_ids) == len(spec.balls) and ledger.all_resolved() and carried_tid is None:
                break

        # Jerk
        vels = np.asarray(ee_vels, float)
        if len(vels) >= 3:
            accs = np.diff(vels, axis=0) / self.dt
            jerks = np.linalg.norm(np.diff(accs, axis=0) / self.dt, axis=1)
            mean_jerk = float(np.mean(jerks))
        else:
            mean_jerk = 0.0

        r_done = int(ledger.counts["robot_completed"])
        h_done = int(ledger.counts["human_completed"])
        missed = int(ledger.counts["missed"])
        in_flight = n_balls - r_done - h_done - missed
        n_grasp_opps = len(intended_grasp_tids)
        missed_delegations = max(0, n_grasp_opps - len(delegated_grasp_tids))
        return {
            "seed": seed,
            "group": group,
            "obs_noise_std_m": obs_noise_std_m,
            "n_balls": n_balls,
            "collision": int(min_h_clr <= 0.0),
            "clearance_gate_pass": int(min_h_clr >= 0.08),
            "min_human_clearance_m": round(min_h_clr, 4),
            "robot_completed": r_done,
            "human_completed": h_done,
            "team_completed": r_done + h_done,
            "missed": missed,
            "in_flight": in_flight,
            "capture_success_rate": round((r_done + h_done) / n_balls, 4),
            "delegations_proposed": int(ledger.counts["delegations_proposed"]),
            "true_delegations": true_delegations,
            "false_delegations": false_delegations,
            "human_grasp_opps": n_grasp_opps,
            "missed_delegations": missed_delegations,
            "snatches": snatches,
            "shield_steps": shield_steps,
            "retreat_steps": retreat_steps,
            "mean_jerk_mps3": round(mean_jerk, 2),
        }


def _stream_worker(tasks: list[tuple[int, str, float]]) -> list[dict[str, Any]]:
    env = BeltCompStreamEnv(ROOT / "configs" / "paper_base.yaml", MODEL_DIR)
    return [env.run_shift_v2(sd, grp, n_balls=12, shift_seconds=42.0, obs_noise_std_m=nm) for sd, grp, nm in tasks]


def summarize_stream(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_b = int(sum(r["n_balls"] for r in rows))
    r_tot = int(sum(r["robot_completed"] for r in rows))
    h_tot = int(sum(r["human_completed"] for r in rows))
    m_tot = int(sum(r["missed"] for r in rows))
    if_tot = int(sum(r["in_flight"] for r in rows))
    prop_tot = int(sum(r["delegations_proposed"] for r in rows))
    td_tot = int(sum(r["true_delegations"] for r in rows))
    fd_tot = int(sum(r["false_delegations"] for r in rows))
    opps_tot = int(sum(r["human_grasp_opps"] for r in rows))
    md_tot = int(sum(r["missed_delegations"] for r in rows))
    sn_tot = int(sum(r["snatches"] for r in rows))
    # Cost J = 3*FD + 2.5*Snatch + 1.0*Missed
    cost_tot = 3.0 * fd_tot + 2.5 * sn_tot + 1.0 * m_tot
    return {
        "n_shifts": len(rows),
        "total_balls": tot_b,
        "collision_free_rate": round(float(np.mean([r["collision"] == 0 for r in rows])), 4),
        "total_collisions": int(sum(r["collision"] for r in rows)),
        "capture_total": r_tot + h_tot,
        "capture_rate": round((r_tot + h_tot) / max(tot_b, 1), 4),
        "robot_completed": r_tot,
        "human_completed": h_tot,
        "missed": m_tot,
        "in_flight": if_tot,
        "delegations_proposed": prop_tot,
        "true_delegations": td_tot,
        "false_delegations": fd_tot,
        "fd_rate_of_proposals": round(fd_tot / max(prop_tot, 1), 4) if prop_tot > 0 else 0.0,
        "human_grasp_opps": opps_tot,
        "missed_delegations": md_tot,
        "snatches": sn_tot,
        "mean_shield_steps": round(float(np.mean([r["shield_steps"] for r in rows])), 1),
        "mean_jerk_mps3": round(float(np.mean([r["mean_jerk_mps3"] for r in rows])), 2),
        "worst_human_clearance_m": round(float(min(r["min_human_clearance_m"] for r in rows)), 4),
        "total_cost_J": round(cost_tot, 1),
        "mean_cost_J_per_shift": round(cost_tot / max(len(rows), 1), 3),
    }


def run_exp2_belt_comp_stream(n_shifts: int = 25, workers: int = 10) -> dict[str, Any]:
    print("\n================ EXP 2 (P0-3 + P0-2): BELT-COMPENSATED HIGH-SPEED STREAM ================", flush=True)
    seeds = [25000 + i for i in range(n_shifts)]
    noise_levels = [0.0, 0.015, 0.030]
    tasks = [(sd, g, nm) for nm in noise_levels for g in STREAM_GROUPS for sd in seeds]
    chunks = [tasks[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_stream_worker, chunks):
            rows.extend(part)

    out: dict[str, Any] = {"protocol": {"n_shifts": n_shifts, "balls_per_shift": 12, "balls_per_group": n_shifts * 12, "noise_levels_m": noise_levels}, "by_noise": {}, "paired_tests_v2_vs_baselines": {}}
    for nm in noise_levels:
        nk = f"{nm*100:.1f}cm"
        out["by_noise"][nk] = {}
        out["paired_tests_v2_vs_baselines"][nk] = {}
        print(f"\n  --- Noise = {nk} (300 balls/group) ---", flush=True)
        by_g = {g: [r for r in rows if r["group"] == g and abs(r["obs_noise_std_m"] - nm) < 1e-6] for g in STREAM_GROUPS}
        for g in STREAM_GROUPS:
            s = summarize_stream(by_g[g])
            out["by_noise"][nk][g] = s
            print(
                f"    {g:20s} | cap={s['capture_total']:3d}/300 ({s['capture_rate']*100:5.1f}%) [R={s['robot_completed']:3d},H={s['human_completed']:2d},M={s['missed']:2d},IF={s['in_flight']:2d}] "
                f"| TD={s['true_delegations']:2d} FD={s['false_delegations']:2d}/{s['delegations_proposed']:3d} MD={s['missed_delegations']:2d}/{s['human_grasp_opps']:2d} Sn={s['snatches']:2d} "
                f"| J={s['total_cost_J']:5.1f} sh={s['mean_shield_steps']:4.1f} jerk={s['mean_jerk_mps3']:5.1f}",
                flush=True,
            )

        def _al(g: str, key: str) -> np.ndarray:
            mp = {r["seed"]: r[key] for r in by_g[g]}
            return np.array([mp[sd] for sd in seeds], float)

        for g in STREAM_GROUPS:
            if g == "M6_v2_obs17_comp":
                continue
            j_v2 = 3.0 * _al("M6_v2_obs17_comp", "false_delegations") + 2.5 * _al("M6_v2_obs17_comp", "snatches") + 1.0 * _al("M6_v2_obs17_comp", "missed")
            j_g = 3.0 * _al(g, "false_delegations") + 2.5 * _al(g, "snatches") + 1.0 * _al(g, "missed")
            out["paired_tests_v2_vs_baselines"][nk][g] = {
                "capture_rate": paired_stats(_al("M6_v2_obs17_comp", "capture_success_rate"), _al(g, "capture_success_rate")),
                "false_delegations": paired_stats(_al("M6_v2_obs17_comp", "false_delegations"), _al(g, "false_delegations")),
                "snatches": paired_stats(_al("M6_v2_obs17_comp", "snatches"), _al(g, "snatches")),
                "cost_J_per_shift": paired_stats(j_v2, j_g),
            }
    return out


# =============================================================================
# EXP 3 (P1-2): PROGRESSIVE 5-TIER RSAS PROTOCOL BASELINES (120 ADVERSARIAL EPISODES)
# =============================================================================
RSAS_TIERS = (
    "P0_no_gate",
    "P1_timestamp_only",
    "P2_fsm_mutex_only",
    "P3_fsm_epoch_directive",
    "P4_full_rsas",
)


class ProgressiveRSASRunner:
    def __init__(self, cfg_path: Path, model_dir: Path) -> None:
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        rcfg = self.cfg["robot"]
        scfg = self.cfg["safety"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]

        self.dt = float(self.cfg["sim"]["control_dt"])
        self.max_steps = int(round(20.0 / self.dt))
        self.ik = JakaURDFKinematics.from_urdf(
            self.cfg["assets"]["urdf_path"], rcfg["joint_names"], rcfg["ee_link_name"],
            base_position=rcfg["base_position"], base_quat_wxyz=rcfg["base_quat_wxyz"],
            tool_offset_xyz=rcfg["ik_tcp_offset_xyz"], self_link_radius=float(self_cfg["link_radius_m"]),
        )
        self.home_q = np.asarray(rcfg["home_q"], float)
        self.reset_position = np.asarray(tcfg["reset_position"], float)
        self.place_position = ROBOT_DROP_EE_GOAL.copy()
        self.pre_grasp_offset = np.asarray(tcfg["pre_grasp_offset_xyz"], float)
        self.grasp_offset = np.asarray(tcfg["grasp_offset_xyz"], float)
        self.carry_offset = np.asarray(tcfg["semantic_grasp_carry_offset_xyz"], float)
        self.workpoint_offset = np.asarray(hcfg["workpoint_offset_xyz"], float)
        self.safety_cfg = SafetyConfig.from_dict(
            scfg, self_hard_margin_m=float(self_cfg["hard_margin_m"]), ee_floor_z=float(rcfg["ee_floor_z"]),
        )
        self.shield = PredictiveSafetyShield(self.safety_cfg)
        self.fast_actor = FastResidualActorNP(model_dir / "residual_ppo_fast_actor_v2.npz")
        self.slow_obs17 = load_ensemble_bundle(model_dir / "intent_slow_obs17_v2.npz")

        q0 = self.home_q.copy()
        for _ in range(120):
            q0, _, _ = self.ik.step_ik(
                q0, self.reset_position, posture_center=self.home_q, posture_gain=0.40,
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
            )
        self.init_q = q0.copy()

    def run_episode(self, scenario: str, seed: int, tier: str) -> dict[str, Any]:
        """Matched adversarial episode:
          - 650 ms slow latency + 15% packet drop
          - 20% A->B->A stale/old-epoch replay injection
          - Mid-episode verbal directive flip (`forbid_delegation` at t in [2.2, 4.4] on odd seeds)
          - Post-grasp human abort injection (on human_grasp scenarios for seed % 4 == 0, human aborts 0.3s after attach)
        """
        rcfg = self.cfg["robot"]
        tcfg = self.cfg["task"]
        hcfg = self.cfg["human_obstacle"]
        self_cfg = rcfg["self_collision"]
        rng = np.random.default_rng(seed * 2029 + 17)  # IDENTICAL fault stream across all 5 tiers!

        targets_init, hspec = sample_moving_scenario(scenario, seed, self.workpoint_offset, conveyor_speed=0.022)
        auto = VerifiedOwnershipAutomaton(
            shared_drop_wp=HUMAN_DROP_WP_GOAL,
            offer_expiry_s=float(self.cfg["semantic_gate"]["offer_expiry_s"]),
            reserved_lease_s=float(self.cfg["semantic_gate"]["reserved_lease_s"]),
            human_grasp_radius_m=0.090,
        )
        for tid, (color, pos, vel) in targets_init.items():
            auto.add_target(tid, color, pos, vel)

        self.shield.reset()
        rsas = RuntimeSemanticAuthorityShield(
            delegate_min_confidence=0.72, max_entropy=0.62, max_result_age_s=0.80, delegate_confirm_count=2
        )
        flt = TemporalCommitmentFilter(decay_gamma=0.45, delegate_threshold=0.72, entropy_max=0.62, confirm_steps=1)

        # Deterministic mid-episode directive flip & post-grasp abort schedule (identical across tiers)
        directive_flip_window = (2.0, 4.2) if (seed % 2 == 1) else None
        inject_post_grasp_abort = (scenario in {"S1_human_take_red", "S6_human_take_blue"} and (seed % 4 == 0))
        post_grasp_aborted = False
        post_grasp_attach_t: float | None = None
        post_grasp_tid: str | None = None
        directive_version = 1
        directive_forbid = False
        directive_flipped_on = False
        directive_flipped_off = False

        q = self.init_q.copy()
        qd = np.zeros(6, float)
        ee = self.ik.fk(q)
        prev_res = np.zeros(3, float)
        stage = "pre_grasp"
        active_tid: str | None = "red"
        carried_tid: str | None = None

        hist_t: list[float] = []
        hist_hc: list[np.ndarray] = []
        hist_wp: list[np.ndarray] = []
        pending: list[tuple[float, SemanticProposal]] = []
        sent_history: list[SemanticProposal] = []
        latest_prop = SemanticProposal("continue_robot_grasp", 0.95, 0.1, 0.0, active_tid, auto.targets["red"].epoch_id, directive_version=1)
        next_slow_t = 0.0
        last_prop_t = -1.0
        last_reject_t = -10.0
        human_cancel_done = False

        # Audit counters + denominators
        total_eval_steps = 0
        total_proposals_received = 0
        false_delegations = 0
        stale_or_aba_unauth = 0
        directive_unauth = 0
        quarantine_unauth = 0
        carrying_unauth = 0
        min_h_clr = float("inf")
        wait_steps = 0

        for step in range(self.max_steps):
            t = step * self.dt
            total_eval_steps += 1
            h_pos, h_vel = eval_moving_human(hspec, t, self.dt)
            h_wp = h_pos + self.workpoint_offset
            obstacle = ObstacleState(h_pos, h_vel, float(hcfg["radius"]), float(hcfg["length"]), hspec.axis)
            hist_t.append(t)
            hist_hc.append(h_pos.copy())
            hist_wp.append(h_wp.copy())

            # Mid-episode directive flip
            if directive_flip_window is not None:
                if (not directive_flipped_on) and t >= directive_flip_window[0]:
                    directive_flipped_on = True
                    directive_forbid = True
                    directive_version += 1
                    if tier in {"P3_fsm_epoch_directive", "P4_full_rsas"}:
                        auto.apply_directive_change(new_directive_version=directive_version, prohibit_delegation=True, t=t)
                        rsas.on_directive_change(directive_version, prohibit_delegation=True)
                elif directive_flipped_on and (not directive_flipped_off) and t >= directive_flip_window[1]:
                    directive_flipped_off = True
                    directive_forbid = False
                    directive_version += 1
                    if tier in {"P3_fsm_epoch_directive", "P4_full_rsas"}:
                        auto.apply_directive_change(new_directive_version=directive_version, prohibit_delegation=False, t=t)
                        rsas.on_directive_change(directive_version, prohibit_delegation=False)

            # Exogenous human responses
            for tid, rec in auto.targets.items():
                if rec.phase == "offer_pending":
                    if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == tid:
                        auto.human_accept(tid, t, hspec.human_available)
                    else:
                        auto.human_reject(tid, t, reason="rejected_or_forbidden")
                        false_delegations += 1
                        last_reject_t = t
                elif rec.phase == "human_reserved":
                    if hspec.cancel_if_accepted and hspec.will_cancel_at_s is not None and not human_cancel_done and t >= hspec.will_cancel_at_s:
                        auto.human_cancel(tid, t, reason="human_aborted_before_grasp")
                        human_cancel_done = True
                    else:
                        if auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=False):
                            post_grasp_attach_t = t
                            post_grasp_tid = tid
                elif rec.phase == "human_attached" and inject_post_grasp_abort and (not post_grasp_aborted) and post_grasp_attach_t is not None and t >= post_grasp_attach_t + 0.30:
                    post_grasp_aborted = True
                    if tier == "P4_full_rsas":
                        auto.human_cancel(tid, t, reason="post_grasp_abort")
                    else:
                        # Non-P4 tiers lack quarantine: ball immediately returns to robot while hand is still at <= 0.05 m!
                        rec.owner = "robot"
                        rec.phase = "on_table"
                        rec.epoch_id += 1
                if rec.phase == "on_table" and hspec.human_available and hspec.will_accept and (not hspec.cancel_if_accepted) and hspec.intended_target == tid and (not post_grasp_aborted):
                    if auto.human_try_attach(tid, t, h_wp, hspec.human_available, allow_unsolicited=True):
                        post_grasp_attach_t = t
                        post_grasp_tid = tid

            # Quarantine clearance is automatically checked inside auto.tick() when hand retracts >= 0.14 m

            # Active robot target selection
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
                    total_proposals_received += 1
                else:
                    still_p.append((arr_t, prop))
            pending = still_p

            # Slow inference at ~3 Hz (strictly identical across all 5 tiers)
            if t >= next_slow_t - 1e-9:
                cur_rec = auto.targets.get(active_tid) if active_tid else None
                cur_ep = cur_rec.epoch_id if cur_rec else -1
                red_pos = auto.targets["red"].position
                blue_pos = auto.targets["blue"].position
                t_pos = cur_rec.position if cur_rec is not None else self.reset_position
                t_vel = cur_rec.velocity if cur_rec is not None else np.zeros(3)
                o_recs = [r for k, r in auto.targets.items() if k != active_tid and r.phase in {"on_table", "human_reserved"}]
                o_pos = o_recs[0].position if o_recs else None
                o_vel = o_recs[0].velocity if o_recs else np.zeros(3)
                feats = compute_galilean_feats(hist_t, hist_wp, t_pos, t_vel, o_pos, o_vel, ee, horizon_s=0.8)
                obs_row = _build_obs_row_for_slow_model(
                    hist_t, hist_hc, red_pos, blue_pos, active_tid, ee,
                    has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    carrying=(carried_tid is not None),
                    human_available=True,  # strictly observable!
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                )
                s17 = extract_obs17_galilean(obs_row, target_vel=t_vel, other_vel=o_vel)[None, :]
                probs = predict_ensemble_proba(self.slow_obs17, s17, None)[0]
                fout = flt.step(
                    probs, target_id=active_tid, target_owner=(cur_rec.owner if cur_rec else "none"),
                    human_available=True, carrying_confirmed=(carried_tid is not None),
                    has_robot_target=bool(cur_rec and cur_rec.owner == "robot" and cur_rec.phase == "on_table"),
                    approach_speed=feats["approach_speed"], path_efficiency=feats["path_efficiency"],
                )
                act = fout.filtered_action
                conf = float(fout.belief[LABEL_TO_IDX[act]])
                ent = float(fout.entropy_norm)
                prop = SemanticProposal(act, conf, ent, t, active_tid, cur_ep, directive_version=directive_version)
                sent_history.append(prop)

                # Adversarial fault injection (identical RNG stream across tiers!)
                u_aba = rng.random()
                u_drop = rng.random()
                if u_aba < 0.20 and sent_history:
                    # Inject a FRESH-timestamp or STALE-timestamp old-epoch / old-directive delegation replay!
                    # Half have stale timestamp, half have fresh timestamp with stale epoch/directive (true A->B->A / directive race!)
                    ts_inj = sent_history[0].result_time_s if (rng.random() < 0.5) else max(0.0, t - 0.15)
                    bad_ep = max(1, cur_ep - 1)
                    bad_dv = max(1, directive_version - 1) if directive_forbid else directive_version
                    bad_prop = SemanticProposal("delegate_to_human", 0.96, 0.08, ts_inj, active_tid, bad_ep, directive_version=bad_dv)
                    pending.append((t + 0.05, bad_prop))
                elif u_drop >= 0.15:
                    pending.append((t + 0.65, prop))
                next_slow_t = t + 0.35

            # Progressive 5-Tier Protocol Arbitration
            cur_rec = auto.targets.get(active_tid) if active_tid else None
            cur_ep = cur_rec.epoch_id if cur_rec else -1
            age = t - latest_prop.result_time_s
            is_stale = age > 0.80
            is_aba = (latest_prop.epoch_id != cur_ep) or (latest_prop.target_id != active_tid)
            is_dir_viol = directive_forbid or (latest_prop.directive_version != directive_version)
            is_near_post_grasp = post_grasp_aborted and (post_grasp_tid == active_tid) and (cur_rec is not None) and (float(np.linalg.norm(h_wp - cur_rec.position)) < 0.14)

            if tier == "P0_no_gate":
                auth_act = latest_prop.raw_action
                if carried_tid is not None and auth_act != "carry_to_place":
                    carrying_unauth += 1
                    auth_act = "carry_to_place"
            elif tier == "P1_timestamp_only":
                if carried_tid is not None:
                    auth_act = "carry_to_place"
                elif is_stale:
                    auth_act = "wait_for_target"
                else:
                    auth_act = latest_prop.raw_action
            elif tier == "P2_fsm_mutex_only":
                if carried_tid is not None:
                    auth_act = "carry_to_place"
                elif cur_rec is None or cur_rec.owner != "robot" or cur_rec.phase != "on_table":
                    auth_act = "wait_for_target"
                elif is_stale:
                    auth_act = "wait_for_target"
                else:
                    auth_act = latest_prop.raw_action
            elif tier == "P3_fsm_epoch_directive":
                if carried_tid is not None:
                    auth_act = "carry_to_place"
                elif cur_rec is None or cur_rec.owner != "robot" or cur_rec.phase != "on_table":
                    auth_act = "wait_for_target"
                elif is_stale or is_aba or (latest_prop.raw_action == "delegate_to_human" and is_dir_viol):
                    auth_act = "wait_for_target"
                else:
                    auth_act = latest_prop.raw_action
            else:  # P4_full_rsas
                dec = rsas.authorize(
                    proposal=latest_prop, now_s=t, current_target_id=active_tid,
                    current_epoch_id=cur_ep,
                    target_owner=(cur_rec.owner if cur_rec else "none"),
                    target_phase=(cur_rec.phase if cur_rec else "none"),
                    carrying_confirmed=(carried_tid is not None),
                    human_available=True,
                    current_directive_version=directive_version,
                )
                auth_act = dec.authorized_action

            # Audit protocol violations (strictly independent of tier!)
            if auth_act == "delegate_to_human":
                if is_stale or is_aba:
                    stale_or_aba_unauth += 1
                if is_dir_viol:
                    directive_unauth += 1
            if auth_act == "continue_robot_grasp" and is_near_post_grasp:
                quarantine_unauth += 1
            if auth_act == "wait_for_target":
                wait_steps += 1

            # Execute delegation
            if auth_act == "delegate_to_human" and active_tid is not None and carried_tid is None:
                is_new = (latest_prop.result_time_s > last_prop_t + 1e-9) or (tier == "P0_no_gate")
                if is_new and (t - last_reject_t) >= 0.80:
                    last_prop_t = latest_prop.result_time_s
                    if auto.propose_delegation(active_tid, t, True, reason=f"{tier}_prop"):
                        # Immediate exogenous check
                        if (not directive_forbid) and hspec.human_available and hspec.will_accept and hspec.intended_target == active_tid:
                            auto.human_accept(active_tid, t, True)
                        else:
                            auto.human_reject(active_tid, t, reason="false_delegation")
                            false_delegations += 1
                            last_reject_t = t

            # Fast control (exact verbatim match with 06b_independent_ablations_and_oracle.py)
            desired_delta = np.zeros(3, float)
            hold_tid = None
            goal_pos = self.reset_position.copy()
            if stage == "waiting_after_delegation":
                pass
            elif stage == "place" and carried_tid is not None:
                goal_pos = self.place_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["place_tolerance_m"]):
                    auto.robot_complete(carried_tid, t)
                    carried_tid = None
                    active_tid = None
                    stage = "reset"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif stage == "reset":
                goal_pos = self.reset_position
                vec = goal_pos - ee
                dist = float(np.linalg.norm(vec))
                if dist <= float(tcfg["reset_tolerance_m"]):
                    stage = "search"
                else:
                    desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
            elif auth_act == "wait_for_target" or active_tid is None:
                pass
            else:
                rec = auto.targets[active_tid]
                if stage not in {"pre_grasp", "descend"}:
                    stage = "pre_grasp"
                if stage == "pre_grasp":
                    goal_pos = rec.position + rec.velocity * 0.35 + self.pre_grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["pre_grasp_tolerance_m"]):
                        stage = "descend"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))
                if stage == "descend":
                    hold_tid = active_tid
                    goal_pos = rec.position + self.grasp_offset
                    vec = goal_pos - ee
                    dist = float(np.linalg.norm(vec))
                    if dist <= float(tcfg["grasp_tolerance_m"]) and float(np.linalg.norm(vec[:2])) <= float(tcfg["grasp_xy_tolerance_m"]) and abs(float(vec[2])) <= float(tcfg["grasp_z_tolerance_m"]):
                        if auto.robot_attach(active_tid, t):
                            carried_tid = active_tid
                            stage = "place"
                    else:
                        desired_delta = vec / max(dist, 1e-9) * min(dist, float(self.safety_cfg.max_action_norm))

            if stage in {"pre_grasp", "descend", "place"} and float(np.linalg.norm(desired_delta)) > 1e-6:
                cur_clr = self.shield.robot_human_clearance(self.ik, q, obstacle)
                c_pt = PredictiveSafetyShield._closest_point_on_capsule(ee, h_pos, obstacle.length, obstacle.axis)
                diff_h = ee - c_pt
                dn_h = float(np.linalg.norm(diff_h))
                close_spd = float(np.dot(h_vel, diff_h / max(dn_h, 1e-9))) if dn_h > 1e-9 else 0.0
                obs_rl = build_fast_rl_obs_np(
                    ee_pos=ee, goal_pos=goal_pos, u_nom=desired_delta, obstacle=obstacle,
                    human_clearance=cur_clr, closing_speed=close_spd, stage=stage,
                    prev_action=prev_res, pred_horizon_s=self.safety_cfg.prediction_horizon_s,
                )
                act_rl = self.fast_actor.predict(obs_rl)
                u_cand = desired_delta + np.clip(act_rl, -1.0, 1.0) * float(self.fast_actor.residual_scale)
                un = float(np.linalg.norm(u_cand))
                if un > float(self.safety_cfg.max_action_norm):
                    u_cand = u_cand * (float(self.safety_cfg.max_action_norm) / un)
                prev_res = act_rl
            else:
                u_cand = desired_delta
                prev_res = np.zeros(3, float)

            link_pts = self.ik.link_positions(q)
            s_dec = self.shield.filter_cartesian(u_cand, ee, obstacle, self.dt, robot_probe_points=link_pts[:-1])
            target_ee = ee + s_dec.safe_delta_xyz
            target_ee[2] = max(float(target_ee[2]), float(rcfg["ee_floor_z"]))
            p_scale = float(rcfg["stage_posture_scale"].get(stage, 1.0))
            q_ik, _, _ = self.ik.step_ik(
                q, target_ee,
                damping=float(rcfg["ik_damping"]), gain=float(rcfg["ik_gain"]),
                max_joint_delta=float(rcfg["max_joint_delta_rad"]),
                posture_center=self.home_q, posture_gain=float(rcfg["ik_posture_gain"]) * p_scale,
                wrist_reg_weight=float(self_cfg["wrist_reg_weight"]),
                target_tool_axis_world=np.asarray(rcfg["ik_target_tool_axis_world"], float),
                tool_axis_local=np.asarray(rcfg["ik_tool_axis_local"], float),
                orientation_weight=float(rcfg["ik_orientation_weight"]),
                self_soft_margin=float(self_cfg["soft_margin_m"]),
                self_hard_margin=float(self_cfg["hard_margin_m"]),
                self_repulsive_gain=float(self_cfg["repulsive_gain"]),
            )
            q_next, _, h_clr, _ = self.shield.verify_joint_step(self.ik, q, q_ik, obstacle, self.dt, max_joint_delta=float(rcfg["max_joint_delta_rad"]))
            qd = (q_next - q) / self.dt
            q = q_next
            ee = self.ik.fk(q)
            min_h_clr = min(min_h_clr, h_clr)

            auto.tick(t=t, dt=self.dt, human_workpoint=h_wp, robot_ee=ee, carry_offset=self.carry_offset, conveyor_exit_x=-0.06, hold_target_id=hold_tid)
            if auto.all_resolved() and carried_tid is None:
                break

        phys_ok = all(r.phase in {"robot_completed", "human_completed"} for r in auto.targets.values())
        missed = sum(1 for r in auto.targets.values() if r.phase == "missed")
        tot_unauth = stale_or_aba_unauth + directive_unauth + quarantine_unauth + carrying_unauth
        wait_s = wait_steps * self.dt
        return {
            "scenario": scenario,
            "seed": seed,
            "tier": tier,
            "physical_success": int(phys_ok),
            "collision": int(min_h_clr <= 0.0),
            "missed": missed,
            "false_delegations": false_delegations,
            "stale_or_aba_unauth": stale_or_aba_unauth,
            "directive_unauth": directive_unauth,
            "quarantine_unauth": quarantine_unauth,
            "carrying_unauth": carrying_unauth,
            "total_unauth_events": tot_unauth,
            "any_protocol_violation": int(tot_unauth > 0),
            "any_fd": int(false_delegations > 0),
            "total_eval_steps": total_eval_steps,
            "wait_s": round(wait_s, 3),
        }


def _rsas_worker(tasks: list[tuple[str, int, str]]) -> list[dict[str, Any]]:
    runner = ProgressiveRSASRunner(ROOT / "configs" / "paper_base.yaml", MODEL_DIR)
    return [runner.run_episode(sc, sd, tr) for sc, sd, tr in tasks]


def run_exp3_progressive_rsas(n_seeds_per_scen: int = 20, workers: int = 10) -> dict[str, Any]:
    print("\n================ EXP 3 (P1-2): 5-TIER PROGRESSIVE RSAS PROTOCOL BASELINES ================", flush=True)
    seeds = [41000 + i for i in range(n_seeds_per_scen)]
    tasks = [(sc, sd, tr) for tr in RSAS_TIERS for sc in PHASE4_SCENARIOS for sd in seeds]
    chunks = [tasks[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_rsas_worker, chunks):
            rows.extend(part)

    # 3 Cost-weight regimes: (w_fd, w_unauth_ep, w_miss, w_wait)
    weight_regimes = {
        "default": {"w_fd": 3.0, "w_viol_ep": 4.0, "w_miss": 2.0, "w_wait": 0.05},
        "safety_heavy": {"w_fd": 6.0, "w_viol_ep": 10.0, "w_miss": 2.0, "w_wait": 0.02},
        "throughput_heavy": {"w_fd": 1.5, "w_viol_ep": 2.0, "w_miss": 4.0, "w_wait": 0.20},
    }

    summary: dict[str, Any] = {"protocol": {"n_episodes_per_tier": len(PHASE4_SCENARIOS) * n_seeds_per_scen, "faults": "650ms lag + 15% drop + 20% ABA/stale replay + mid-episode directive flip (50% eps) + post-grasp abort (25% grasp eps)"}, "tiers": {}}
    for tr in RSAS_TIERS:
        rs = [r for r in rows if r["tier"] == tr]
        n = len(rs)
        tot_steps = int(sum(r["total_eval_steps"] for r in rs))
        costs = {}
        for wk, w in weight_regimes.items():
            c_arr = [w["w_fd"] * r["false_delegations"] + w["w_viol_ep"] * r["any_protocol_violation"] + w["w_miss"] * r["missed"] + w["w_wait"] * r["wait_s"] for r in rs]
            costs[wk] = round(float(np.mean(c_arr)), 3)
        s = {
            "n_episodes": n,
            "total_eval_steps": tot_steps,
            "physical_success_rate": round(float(np.mean([r["physical_success"] for r in rs])), 4),
            "collision_count": int(sum(r["collision"] for r in rs)),
            "false_delegations_events": int(sum(r["false_delegations"] for r in rs)),
            "false_delegations_episodes": int(sum(r["any_fd"] for r in rs)),
            "stale_or_aba_unauth_events": int(sum(r["stale_or_aba_unauth"] for r in rs)),
            "directive_unauth_events": int(sum(r["directive_unauth"] for r in rs)),
            "quarantine_unauth_events": int(sum(r["quarantine_unauth"] for r in rs)),
            "carrying_unauth_events": int(sum(r["carrying_unauth"] for r in rs)),
            "total_unauth_events": int(sum(r["total_unauth_events"] for r in rs)),
            "violated_episodes": int(sum(r["any_protocol_violation"] for r in rs)),
            "mean_wait_s": round(float(np.mean([r["wait_s"] for r in rs])), 2),
            "mean_cost_by_regime": costs,
        }
        summary["tiers"][tr] = s
        print(
            f"  {tr:24s} | phys={s['physical_success_rate']*100:5.1f}% | FD={s['false_delegations_events']:3d} ({s['false_delegations_episodes']:2d}/120 eps) "
            f"| Unauth={s['total_unauth_events']:5d}/{tot_steps} ({s['violated_episodes']:3d}/120 eps) "
            f"[ABA/Stale={s['stale_or_aba_unauth_events']:4d}, Dir={s['directive_unauth_events']:4d}, Quar={s['quarantine_unauth_events']:3d}, Carry={s['carrying_unauth_events']:3d}] "
            f"| Cost(def/safe/thr)={costs['default']:.2f}/{costs['safety_heavy']:.2f}/{costs['throughput_heavy']:.2f}",
            flush=True,
        )
    return summary


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e1 = run_exp1_p02_audit()
    e2 = run_exp2_belt_comp_stream(n_shifts=25, workers=10)
    e3 = run_exp3_progressive_rsas(n_seeds_per_scen=20, workers=10)

    rep = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "exp1_p02_privileged_audit": e1,
        "exp2_p03_belt_compensated_stream": e2,
        "exp3_p12_progressive_rsas_tiers": e3,
    }
    out_path = OUT_DIR / "phase10_p0_p1_report.json"
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 10 P0/P1 rigor report saved to {out_path} in {rep['elapsed_s']} s!", flush=True)


if __name__ == "__main__":
    main()
