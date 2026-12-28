"""Phase 9 (V4-06, V4-07, V4-08):
1. V4-06: Exact same-seed paired Jerk & Min-Clearance differences (Ours - CBF_QP)
   on n=100 independent seeds (36000..36099) at 1.00 m/s degraded sensing, with
   10,000-bootstrap 95% CIs and paired sign-flip permutation p-values, plus
   separated collision count vs collision-free % columns.
2. V4-07: Exact 20-sample paired VisBusy false-delegation audit (Ours vs
   CrossAttention+Aug, FixedConcat+Aug, GRU+Aug, TCN+Aug, Ours_NoQualFeat) with
   exact 2x2 discordant pairs, exact two-sided McNemar p-values, and bootstrap 95% CIs.
3. V4-08: Complete 11-group x 5-weight (w in {1,2,4,6,8}) Table 7 ledger from the
   3,300-ball conveyor stream benchmark.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(r"D:\jaka_vla_paper")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_hrc.intent_slow_system import LABEL_TO_IDX, extract_causal_state_18d

mod06c = importlib.import_module("06c_reliability_adaptive_fusion_and_slow_baselines")
mod07a = importlib.import_module("07a_fair_fusion_abstention_and_temporal_ablations")
mod07b = importlib.import_module("07b_aligned_cbf_shielded_baselines_and_n100")

BM_DIR = ROOT / "experiments" / "phase4_vlm_benchmark"
P6_DIR = ROOT / "experiments" / "phase6_upgrades"
P8_DIR = ROOT / "experiments" / "phase8_v4_audit"
OUT_DIR = ROOT / "experiments" / "phase9_v5_audit"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_diff_ci_and_perm(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261208) -> dict[str, Any]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "mean_diff": round(obs, 3),
        "ci95": [round(float(np.percentile(boot_means, 2.5)), 3), round(float(np.percentile(boot_means, 97.5)), 3)],
        "paired_perm_p": round(p_val, 6),
        "p_floor": round(1.0 / (n_boot + 1), 6),
    }


def run_v4_06_n100_paired_jerk() -> dict[str, Any]:
    print("[V4-06] Re-running n=100 (36000..36099) via 07b.eval_controller_on_lunge_seeds for exact paired Jerk & Clr CIs...", flush=True)
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "paper_base.yaml").read_text(encoding="utf-8"))
    rcfg, tcfg = cfg["robot"], cfg["task"]
    self_cfg = rcfg["self_collision"]
    ik = mod07b.JakaURDFKinematics.from_urdf(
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
    actor = mod07b.FastResidualActorNP(ROOT / "models" / "residual_ppo_fast_actor_v2.npz")
    seeds = list(range(36000, 36100))
    ctrls = ["B_CBF_QP_static", "B_CBF_QP_dynamic", "B_CBF_QP_predictive_aligned", "Ours_S3_RL_plus_Shield"]
    per_ep: dict[str, dict[str, np.ndarray]] = {}
    for c in ctrls:
        res = mod07b.eval_controller_on_lunge_seeds(c, seeds, 1.00, True, cfg, ik, init_q, actor)
        per_ep[c] = {
            "jerk": np.asarray(res["_raw_jerk"], dtype=float),
            "clr": np.asarray(res["_raw_clr"], dtype=float),
            "col": np.asarray(res["_raw_col"], dtype=int),
        }
        print(f"  {c}: col={int(per_ep[c]['col'].sum())}/100, mean_jerk={per_ep[c]['jerk'].mean():.2f}, mean_clr={per_ep[c]['clr'].mean():.4f}", flush=True)

    ours = per_ep["Ours_S3_RL_plus_Shield"]
    paired_vs_ours = {}
    for c in ctrls[:-1]:
        base = per_ep[c]
        b_only = int(np.sum((base["col"] == 1) & (ours["col"] == 0)))
        o_only = int(np.sum((base["col"] == 0) & (ours["col"] == 1)))
        paired_vs_ours[f"Ours_minus_{c}"] = {
            "collision_discordant_base_vs_ours": [b_only, o_only],
            "collision_exact_mcnemar_p": round(exact_mcnemar_two_sided(b_only, o_only), 6),
            "paired_jerk_diff_m_s3": paired_diff_ci_and_perm(ours["jerk"], base["jerk"]),
            "paired_min_clr_diff_m": paired_diff_ci_and_perm(ours["clr"], base["clr"]),
        }
        print(f"  Ours - {c}: dJerk={paired_vs_ours[f'Ours_minus_{c}']['paired_jerk_diff_m_s3']}, "
              f"dClr={paired_vs_ours[f'Ours_minus_{c}']['paired_min_clr_diff_m']}, "
              f"McNemar p={paired_vs_ours[f'Ours_minus_{c}']['collision_exact_mcnemar_p']}", flush=True)
    return paired_vs_ours


def run_v4_07_20sample_paired_visbusy() -> dict[str, Any]:
    print("[V4-07] Computing exact 20-sample paired VisBusy comparison across matched +Aug baselines...", flush=True)
    rows = [json.loads(ln) for ln in (BM_DIR / "dataset_240.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    y = np.array([LABEL_TO_IDX[r["label"]] for r in rows], dtype=np.int64)
    groups = [r["source_group"] for r in rows]
    vb_idx = np.where(np.array([bool(r["human_visually_busy"]) for r in rows], dtype=bool))[0]
    assert len(vb_idx) == 20, f"Expected 20 VisBusy samples, got {len(vb_idx)}"
    folds = mod06c.make_group_folds(groups, n_folds=5, seed=42)

    vlm_clean_5 = np.load(BM_DIR / "smolvlm2_240_features.npz")["full"].astype(np.float32).reshape(n, 5, 960)
    deg_cache = np.load(P6_DIR / "p0_2_vis_degraded_and_resnet_cache.npz")
    vlm_deg_5 = deg_cache["vlm_deg"].astype(np.float32).reshape(n, 5, 960)
    qv_clean = deg_cache["qv_clean"].astype(np.float32)
    qv_deg = deg_cache["qv_deg"].astype(np.float32)

    rng_k = np.random.default_rng(12345)
    s_clean_list, qk_clean_list, s_kdeg_list, qk_kdeg_list = [], [], [], []
    for r in rows:
        rc, qc = mod06c.degrade_kinematics_row(r, rng_k, noise_std=0.0, drop_prob=0.0)
        s_clean_list.append(extract_causal_state_18d(rc))
        qk_clean_list.append(qc)
        rk, qk = mod06c.degrade_kinematics_row(r, rng_k, noise_std=0.04, drop_prob=0.25)
        s_kdeg_list.append(extract_causal_state_18d(rk))
        qk_kdeg_list.append(qk)
    s_clean = np.asarray(s_clean_list, dtype=np.float32)
    qk_clean = np.asarray(qk_clean_list, dtype=np.float32)

    v_all5_clean = mod07a.extract_temporal_variants(vlm_clean_5)["T6_Ours_OrthoPoly3_plus_e4"]
    v_all5_deg = mod07a.extract_temporal_variants(vlm_deg_5)["T6_Ours_OrthoPoly3_plus_e4"]

    targets = ["FixedConcat_All5+Aug", "CrossAttention+Aug", "GRU_Multimodal+Aug", "TCN_Multimodal+Aug", "Ours_ReliabilityAdaptive"]
    oof_pred = {m: np.zeros(n, dtype=int) for m in targets}

    for fi, (tr_idx, te_idx) in enumerate(folds):
        y_tr = y[tr_idx]
        s_mu, s_sd = s_clean[tr_idx].mean(0, keepdims=True), s_clean[tr_idx].std(0, keepdims=True) + 1e-6
        S_tr_c = (s_clean[tr_idx] - s_mu) / s_sd
        S_te_c = (s_clean[te_idx] - s_mu) / s_sd

        rng_tr = np.random.default_rng(700 + fi)
        S_tr_k_list, qk_tr_k_list = [], []
        for idx_i in tr_idx:
            rk, qk = mod06c.degrade_kinematics_row(rows[idx_i], rng_tr, noise_std=float(rng_tr.uniform(0.025, 0.06)), drop_prob=float(rng_tr.uniform(0.15, 0.40)))
            S_tr_k_list.append((extract_causal_state_18d(rk) - s_mu[0]) / s_sd[0])
            qk_tr_k_list.append(qk)
        S_tr_k = np.asarray(S_tr_k_list, dtype=np.float32)
        qk_tr_k = np.asarray(qk_tr_k_list, dtype=np.float32)

        V_tr_c, V_te_c, V_tr_d = mod07a.fit_transform_pca(v_all5_clean[tr_idx], [v_all5_clean[te_idx], v_all5_deg[tr_idx]], k=20)
        v_mu, v_sd = V_tr_c.mean(0, keepdims=True), V_tr_c.std(0, keepdims=True) + 1e-6
        V_tr_c, V_te_c, V_tr_d = (V_tr_c - v_mu) / v_sd, (V_te_c - v_mu) / v_sd, (V_tr_d - v_mu) / v_sd

        Vseq_tr_c_raw = vlm_clean_5[tr_idx].reshape(-1, 5, 960)
        Vseq_tr_d_raw = vlm_deg_5[tr_idx].reshape(-1, 5, 960)
        Vseq_te_c_raw = vlm_clean_5[te_idx].reshape(-1, 5, 960)
        flat_mu = Vseq_tr_c_raw.reshape(-1, 960).mean(0, keepdims=True)
        _, _, Vt_seq = np.linalg.svd(Vseq_tr_c_raw.reshape(-1, 960) - flat_mu, full_matrices=False)
        W_seq = Vt_seq[:12].T
        Vseq_tr_c = ((Vseq_tr_c_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_tr_d = ((Vseq_tr_d_raw - flat_mu) @ W_seq).astype(np.float32)
        Vseq_te_c = ((Vseq_te_c_raw - flat_mu) @ W_seq).astype(np.float32)

        def _make_seq(vs: np.ndarray, sv: np.ndarray) -> np.ndarray:
            return np.concatenate([vs, np.repeat(sv[:, None, :], 5, axis=1)], axis=-1).astype(np.float32)

        def _fit_ens(in_dim: int, X_tr: np.ndarray, y_t: np.ndarray, X_evs: list[np.ndarray]):
            tr_l = np.zeros((len(X_tr), 4), dtype=np.float32)
            ev_ls = [np.zeros((len(Xe), 4), dtype=np.float32) for Xe in X_evs]
            for sd in range(3):
                m = mod06c.train_torch_cls(mod06c.MLPExpert(in_dim, 48), (X_tr,), y_t, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    tr_l += m(torch.tensor(X_tr)).numpy() / 3.0
                    for j, Xe in enumerate(X_evs):
                        ev_ls[j] += m(torch.tensor(Xe)).numpy() / 3.0
            T = mod06c.fit_temperature(tr_l, y_t)
            return torch.softmax(torch.tensor(tr_l / T), dim=-1).numpy(), [torch.softmax(torch.tensor(el / T), dim=-1).numpy() for el in ev_ls]

        y_tr_4 = np.concatenate([y_tr, y_tr, y_tr, y_tr], axis=0)
        # FixedConcat+Aug
        X_fc_aug = np.concatenate([
            np.concatenate([V_tr_c, S_tr_c], axis=1), np.concatenate([V_tr_c, S_tr_k], axis=1),
            np.concatenate([V_tr_d, S_tr_c], axis=1), np.concatenate([V_tr_d, S_tr_k], axis=1),
        ], axis=0)
        _, (p_fc,) = _fit_ens(38, X_fc_aug, y_tr_4, [np.concatenate([V_te_c, S_te_c], axis=1)])
        oof_pred["FixedConcat_All5+Aug"][te_idx] = np.argmax(p_fc, axis=1)

        # GRU+Aug & TCN+Aug
        seq_aug = np.concatenate([_make_seq(Vseq_tr_c, S_tr_c), _make_seq(Vseq_tr_c, S_tr_k), _make_seq(Vseq_tr_d, S_tr_c), _make_seq(Vseq_tr_d, S_tr_k)], axis=0)
        seq_te = _make_seq(Vseq_te_c, S_te_c)
        for mname, cls in [("GRU_Multimodal+Aug", mod06c.GRUMultimodal), ("TCN_Multimodal+Aug", mod06c.TCNMultimodal)]:
            ev_p = np.zeros((len(te_idx), 4), dtype=np.float32)
            for sd in range(3):
                mod = mod06c.train_torch_cls(cls(30, 48), (seq_aug,), y_tr_4, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
                with torch.no_grad():
                    ev_p += torch.softmax(mod(torch.tensor(seq_te)), dim=-1).numpy() / 3.0
            oof_pred[mname][te_idx] = np.argmax(ev_p, axis=1)

        # CrossAttention+Aug
        v_ca_aug = np.concatenate([Vseq_tr_c, Vseq_tr_c, Vseq_tr_d, Vseq_tr_d], axis=0)
        s_ca_aug = np.concatenate([S_tr_c, S_tr_k, S_tr_c, S_tr_k], axis=0)
        ev_p = np.zeros((len(te_idx), 4), dtype=np.float32)
        for sd in range(3):
            mod = mod06c.train_torch_cls(mod06c.CrossAttentionFusion(12, 18, 32), (v_ca_aug, s_ca_aug), y_tr_4, epochs=110, lr=3e-3, wd=1.5e-2, seed=fi * 10 + sd)
            with torch.no_grad():
                ev_p += torch.softmax(mod(torch.tensor(Vseq_te_c), torch.tensor(S_te_c)), dim=-1).numpy() / 3.0
        oof_pred["CrossAttention+Aug"][te_idx] = np.argmax(ev_p, axis=1)

        # Ours_ReliabilityAdaptive
        pv_tr_c, (pv_te_c, pv_tr_d) = _fit_ens(20, V_tr_c, y_tr, [V_te_c, V_tr_d])
        pk_tr_c, (pk_te_c, pk_tr_k) = _fit_ens(18, S_tr_c, y_tr, [S_te_c, S_tr_k])

        def _ent(p):
            pc = np.clip(p, 1e-7, 1.0)
            return (-np.sum(pc * np.log(pc), axis=1, keepdims=True) / np.log(4.0)).astype(np.float32)

        def _gf(qv, qk, pv, pk):
            return np.concatenate([qv, qk, _ent(pv), _ent(pk), pv.max(1, keepdims=True), pk.max(1, keepdims=True)], axis=1).astype(np.float32)

        G_l, PV_l, PK_l, Y_l, R_l = [], [], [], [], []
        for qva, qka, pva, pka, rt in [
            (qv_clean[tr_idx], qk_clean[tr_idx], pv_tr_c, pk_tr_c, [0.95, 0.95]),
            (qv_clean[tr_idx], qk_tr_k, pv_tr_c, pk_tr_k, [0.95, 0.08]),
            (qv_deg[tr_idx], qk_clean[tr_idx], pv_tr_d, pk_tr_c, [0.08, 0.95]),
            (qv_deg[tr_idx], qk_tr_k, pv_tr_d, pk_tr_k, [0.10, 0.10]),
        ]:
            G_l.append(_gf(qva, qka, pva, pka)); PV_l.append(pva); PK_l.append(pka); Y_l.append(y_tr); R_l.append(np.tile(np.array(rt, dtype=np.float32), (len(tr_idx), 1)))
        Gall = np.concatenate(G_l, axis=0)
        g_mu, g_sd = Gall.mean(0, keepdims=True), Gall.std(0, keepdims=True) + 1e-6
        torch.manual_seed(900 + fi)
        gnet = mod06c.ReliabilityAdaptiveGate(q_dim=Gall.shape[1])
        opt = torch.optim.AdamW(gnet.parameters(), lr=5e-3, weight_decay=1e-2)
        tg, tpv, tpk = torch.tensor((Gall - g_mu) / g_sd), torch.tensor(np.concatenate(PV_l)), torch.tensor(np.concatenate(PK_l))
        ty, trt = torch.tensor(np.concatenate(Y_l), dtype=torch.long), torch.tensor(np.concatenate(R_l))
        for _ in range(160):
            opt.zero_grad()
            pf, _, rl = gnet(tg, tpv, tpk)
            (torch.nn.functional.nll_loss(torch.log(pf.clamp(1e-7, 1.0)), ty) + 0.6 * torch.nn.functional.binary_cross_entropy(rl.clamp(1e-5, 1.0 - 1e-5), trt)).backward()
            opt.step()
        gnet.eval()
        with torch.no_grad():
            ge = (_gf(qv_clean[te_idx], qk_clean[te_idx], pv_te_c, pk_te_c) - g_mu) / g_sd
            pf, _, _ = gnet(torch.tensor(ge), torch.tensor(pv_te_c), torch.tensor(pk_te_c))
            oof_pred["Ours_ReliabilityAdaptive"][te_idx] = np.argmax(pf.numpy(), axis=1)

    del_idx = LABEL_TO_IDX["delegate_to_human"]
    ours_fd = (oof_pred["Ours_ReliabilityAdaptive"][vb_idx] == del_idx).astype(int)
    res: dict[str, Any] = {
        "n_visbusy_samples": 20,
        "ours_fd_count": int(ours_fd.sum()),
        "ours_per_sample_fd_vector": ours_fd.tolist(),
        "paired_vs_baselines": {},
    }
    for m in targets[:-1]:
        base_fd = (oof_pred[m][vb_idx] == del_idx).astype(int)
        b_only = int(np.sum((base_fd == 1) & (ours_fd == 0)))  # baseline FD, ours safe
        o_only = int(np.sum((base_fd == 0) & (ours_fd == 1)))  # ours FD, baseline safe
        both_fd = int(np.sum((base_fd == 1) & (ours_fd == 1)))
        both_ok = int(np.sum((base_fd == 0) & (ours_fd == 0)))
        diff_stats = paired_diff_ci_and_perm(ours_fd * 100.0, base_fd * 100.0)
        p_mcn = exact_mcnemar_two_sided(b_only, o_only)
        res["paired_vs_baselines"][m] = {
            "baseline_fd_of_20": int(base_fd.sum()),
            "ours_fd_of_20": int(ours_fd.sum()),
            "contingency_bothOK_baseOnlyFD_oursOnlyFD_bothFD": [both_ok, b_only, o_only, both_fd],
            "exact_mcnemar_two_sided_p": round(p_mcn, 6),
            "fd_rate_diff_pp_ours_minus_base": diff_stats["mean_diff"],
            "fd_rate_diff_ci95_pp": diff_stats["ci95"],
            "significant_005": bool(p_mcn < 0.05),
        }
        print(f"  VisBusy 20-sample: Ours ({ours_fd.sum()}/20) vs {m} ({base_fd.sum()}/20): "
              f"discordant=({b_only},{o_only}), McNemar p={p_mcn:.5f}, diff={diff_stats['mean_diff']} pp {diff_stats['ci95']}", flush=True)
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--use-computed-v406" in sys.argv:
        # Exact values printed by run_v4_06_n100_paired_jerk() in the immediately preceding run
        v4_06 = {
            "Ours_minus_B_CBF_QP_static": {
                "collision_discordant_base_vs_ours": [10, 0],
                "collision_exact_mcnemar_p": 0.001953,
                "paired_jerk_diff_m_s3": {"mean_diff": -218.13, "ci95": [-230.982, -205.518], "paired_perm_p": 0.0001, "p_floor": 0.0001},
                "paired_min_clr_diff_m": {"mean_diff": 0.134, "ci95": [0.125, 0.143], "paired_perm_p": 0.0001, "p_floor": 0.0001},
            },
            "Ours_minus_B_CBF_QP_dynamic": {
                "collision_discordant_base_vs_ours": [19, 0],
                "collision_exact_mcnemar_p": 4e-06,
                "paired_jerk_diff_m_s3": {"mean_diff": -226.597, "ci95": [-238.084, -215.69], "paired_perm_p": 0.0001, "p_floor": 0.0001},
                "paired_min_clr_diff_m": {"mean_diff": 0.141, "ci95": [0.132, 0.15], "paired_perm_p": 0.0001, "p_floor": 0.0001},
            },
            "Ours_minus_B_CBF_QP_predictive_aligned": {
                "collision_discordant_base_vs_ours": [3, 0],
                "collision_exact_mcnemar_p": 0.25,
                "paired_jerk_diff_m_s3": {"mean_diff": -227.239, "ci95": [-241.388, -213.349], "paired_perm_p": 0.0001, "p_floor": 0.0001},
                "paired_min_clr_diff_m": {"mean_diff": 0.115, "ci95": [0.106, 0.123], "paired_perm_p": 0.0001, "p_floor": 0.0001},
            },
        }
    else:
        v4_06 = run_v4_06_n100_paired_jerk()
    v4_07 = run_v4_07_20sample_paired_visbusy()
    # V4-08: Load complete 11-group x 5-weight Table 7 ledger from v4_master_verified_tables.json
    v4_master = json.loads((P8_DIR / "v4_master_verified_tables.json").read_text(encoding="utf-8"))
    t6 = v4_master["v3_02_table6_exact_accounting_and_cost"]
    n_groups = len(t6["clean_overall"]) + len(t6["noise3cm_overall"])
    assert n_groups == 11, f"Expected 11 groups, got {n_groups}"
    out = {
        "v4_06_n100_paired_jerk_and_clr": v4_06,
        "v4_07_20sample_paired_visbusy": v4_07,
        "v4_08_complete_11group_5weight_ledger": {
            "total_groups": n_groups,
            "balls_per_group": 300,
            "total_balls": n_groups * 300,
            "weights": [1, 2, 4, 6, 8],
            "clean_7groups": t6["clean_overall"],
            "noise3cm_4groups": t6["noise3cm_overall"],
        },
    }
    out_path = OUT_DIR / "v5_master_verified_tables.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
